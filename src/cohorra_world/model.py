"""Cohorra-World-15M-Open: Factored Spatio-Temporal Conditional Flow-Matching World Model.

Standalone 17-channel inference implementation (c_total=17, c_target=3, use_cond_shock=False)
for joint 58-asset 2-hour (24 x 5-minute) trajectory generation via 2nd-order Heun ODE.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbed(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float()[:, None] * freqs[None, :] * 100.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb.to(t.dtype))


class RoPEAttention(nn.Module):
    """Multi-head self-attention with cached 1D RoPE and optional key validity mask."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05, use_rope: bool = True):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self._rope_cache: dict[tuple[int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_rope(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (seq_len, str(device), dtype)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        half = self.head_dim // 2
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half, 1)
        )
        ang = pos[:, None] * freqs[None, :]
        cos = torch.cos(ang)[None, None, :, :].to(dtype)
        sin = torch.sin(ang)[None, None, :, :].to(dtype)
        self._rope_cache[key] = (cos, sin)
        return cos, sin

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[2]
        half = self.head_dim // 2
        cos, sin = self._get_rope(seq_len, x.device, x.dtype)
        x1, x2 = x[..., :half], x[..., half : 2 * half]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        n_batch, seq_len, dim = x.shape
        qkv = self.qkv(x).view(n_batch, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.use_rope:
            q = self._apply_rope(q)
            k = self._apply_rope(k)

        attn_mask = None
        if key_valid_mask is not None:
            km = key_valid_mask[:, None, None, :]
            diag = torch.eye(seq_len, device=x.device, dtype=torch.bool)[None, None, :, :]
            attn_mask = km | diag

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(n_batch, seq_len, dim)
        return self.proj(out)


class SpatioTemporalEncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 3.5, dropout: float = 0.14):
        super().__init__()
        self.norm_t = nn.LayerNorm(d_model)
        self.attn_t = RoPEAttention(d_model, n_heads, dropout=dropout, use_rope=True)
        self.norm_a = nn.LayerNorm(d_model)
        self.attn_a = RoPEAttention(d_model, n_heads, dropout=dropout, use_rope=False)
        self.norm_m = nn.LayerNorm(d_model)
        hid = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, d_model),
        )

    def forward(self, x: torch.Tensor, asset_valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        b_sz, seq_len, n_assets, dim = x.shape
        xt = x.permute(0, 2, 1, 3).reshape(b_sz * n_assets, seq_len, dim)
        xt = xt + self.attn_t(self.norm_t(xt))
        x = xt.view(b_sz, n_assets, seq_len, dim).permute(0, 2, 1, 3)

        xa = x.reshape(b_sz * seq_len, n_assets, dim)
        km = asset_valid_mask.reshape(b_sz * seq_len, n_assets) if asset_valid_mask is not None else None
        xa = xa + self.attn_a(self.norm_a(xa), key_valid_mask=km)
        x = xa.view(b_sz, seq_len, n_assets, dim)

        x = x + self.mlp(self.norm_m(x))
        return x


class AdaLNZeroDiTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 3.5, dropout: float = 0.14):
        super().__init__()
        self.norm_t = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn_t = RoPEAttention(d_model, n_heads, dropout=dropout, use_rope=True)
        self.norm_a = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn_a = RoPEAttention(d_model, n_heads, dropout=dropout, use_rope=False)
        self.norm_m = nn.LayerNorm(d_model, elementwise_affine=False)
        hid = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, d_model),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 9 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    @staticmethod
    def _mod(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale) + shift

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        asset_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b_sz, seq_len, n_assets, dim = x.shape
        st, sct, gt, sa, sca, ga, sm, scm, gm = self.ada(cond).chunk(9, dim=-1)

        h = self._mod(self.norm_t(x), st, sct)
        ht = h.permute(0, 2, 1, 3).reshape(b_sz * n_assets, seq_len, dim)
        ht = self.attn_t(ht).view(b_sz, n_assets, seq_len, dim).permute(0, 2, 1, 3)
        x = x + gt * ht

        h = self._mod(self.norm_a(x), sa, sca)
        ha = h.reshape(b_sz * seq_len, n_assets, dim)
        km = asset_valid_mask.reshape(b_sz * seq_len, n_assets) if asset_valid_mask is not None else None
        ha = self.attn_a(ha, key_valid_mask=km).view(b_sz, seq_len, n_assets, dim)
        x = x + ga * ha

        h = self._mod(self.norm_m(x), sm, scm)
        x = x + gm * self.mlp(h)
        return x


class MarketWorldModel(nn.Module):
    """Multi-asset Optimal-Transport Conditional Flow-Matching World Model (17 public channels)."""

    def __init__(
        self,
        n_assets: int = 58,
        n_groups: int = 5,
        c_total: int = 17,
        c_target: int = 3,
        horizon_steps: int = 24,
        asset_group_ids: list[int] | None = None,
        d_model: int = 256,
        n_heads: int = 8,
        enc_layers: int = 4,
        dec_layers: int = 5,
        mlp_ratio: float = 3.5,
        dropout: float = 0.14,
        corr_chol: torch.Tensor | None = None,
        prior_df: float = 0.0,
        use_fut_clock: bool = True,
        fut_clock_dim: int = 6,
    ):
        super().__init__()
        self.n_assets = int(n_assets)
        self.n_groups = int(n_groups)
        self.c_total = int(c_total)
        self.c_target = int(c_target)
        self.horizon_steps = int(horizon_steps)
        self.d_model = int(d_model)
        self.prior_df = float(prior_df)
        self.use_fut_clock = bool(use_fut_clock)
        self.fut_clock_dim = int(fut_clock_dim)
        self.use_cond_shock = False

        gids = asset_group_ids if asset_group_ids is not None else [0] * self.n_assets
        self.register_buffer("asset_group_ids", torch.tensor(gids, dtype=torch.long), persistent=True)

        eye_a = torch.eye(self.n_assets, dtype=torch.float32)
        self.register_buffer(
            "corr_chol",
            corr_chol.clone().float() if corr_chol is not None else eye_a,
            persistent=True,
        )
        self.use_corr_prior = True

        self.asset_emb = nn.Embedding(self.n_assets, d_model)
        self.group_emb = nn.Embedding(self.n_groups, d_model)

        self.ctx_in = nn.Linear(2 * self.c_total, d_model)
        self.enc_blocks = nn.ModuleList([
            SpatioTemporalEncoderBlock(d_model, n_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(enc_layers)
        ])
        self.enc_norm = nn.LayerNorm(d_model)

        self.ctx_fuse = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.time_emb = SinusoidalTimeEmbed(d_model)
        self.fut_in = nn.Linear(self.c_target, d_model)
        self.fut_pos = nn.Parameter(torch.randn(1, self.horizon_steps, 1, d_model) * 0.02)
        if self.use_fut_clock:
            self.clock_in = nn.Linear(self.fut_clock_dim, d_model)

        self.dec_blocks = nn.ModuleList([
            AdaLNZeroDiTBlock(d_model, n_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(dec_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.out_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.out_ada[-1].weight)
        nn.init.zeros_(self.out_ada[-1].bias)
        self.out_proj = nn.Linear(d_model, self.c_target)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _draw_base_noise(
        self,
        shape: tuple[int, int, int, int],
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
        corr_chol: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Draw base prior noise in full float32 with correlated return channel 0."""
        n_batch, lf, _, _ = shape
        # Always draw noise & apply Cholesky matmul in float32 for numerical stability across CPU/CUDA/MPS
        amp_device = device.type if device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=amp_device, enabled=False):
            if generator is not None:
                z = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
            else:
                z = torch.randn(shape, device=device, dtype=torch.float32)

            chol = corr_chol if corr_chol is not None else (self.corr_chol if self.use_corr_prior else None)
            z0 = z[:, :, :, 0]
            if chol is not None:
                chol_f = chol.to(device=device, dtype=torch.float32)
                z0 = torch.matmul(z0, chol_f.transpose(-1, -2))

            if self.prior_df > 2.0:
                df_int = max(3, int(round(self.prior_df)))
                if generator is not None:
                    g_chi = torch.randn((n_batch, lf, df_int), device=device, dtype=torch.float32, generator=generator)
                else:
                    g_chi = torch.randn((n_batch, lf, df_int), device=device, dtype=torch.float32)
                chi_over_df = g_chi.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-4)
                t_unit_scale = math.sqrt((float(df_int) - 2.0) / float(df_int))
                z0 = (z0 / torch.sqrt(chi_over_df) * t_unit_scale).clamp(-18.0, 18.0)

            if chol is not None or self.prior_df > 2.0:
                z = z.clone()
                z[:, :, :, 0] = z0
        return z.to(dtype)

    def encode_context(self, ctx_val: torch.Tensor, ctx_mask: torch.Tensor) -> torch.Tensor:
        """Encode causal history [B, L_ctx, A, 17] -> per-asset summary [B, A, D]."""
        _, seq_len, n_assets, _ = ctx_val.shape
        x = torch.cat([ctx_val * ctx_mask, ctx_mask], dim=-1)
        h = self.ctx_in(x)
        asset_ids = torch.arange(n_assets, device=x.device)
        id_emb = self.asset_emb(asset_ids) + self.group_emb(self.asset_group_ids)
        h = h + id_emb[None, None, :, :]

        asset_valid = ctx_mask[:, :, :, 0] > 0.5
        for blk in self.enc_blocks:
            h = blk(h, asset_valid)
        h = self.enc_norm(h)

        last_step = h[:, -1, :, :]
        pool_1h = h[:, -min(12, seq_len) :, :, :].mean(dim=1)
        pool_6h = h[:, -min(72, seq_len) :, :, :].mean(dim=1)
        pool_all = h.mean(dim=1)
        return self.ctx_fuse(torch.cat([last_step, pool_1h, pool_6h, pool_all], dim=-1))

    def predict_velocity(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        ctx_summary: torch.Tensor,
        fut_asset_valid: torch.Tensor | None = None,
        fut_clock: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict OT-CFM velocity v_theta(x_tau, tau | ctx, fut_clock)."""
        b_sz, lf, n_assets, _ = x_tau.shape
        asset_ids = torch.arange(n_assets, device=x_tau.device)
        id_emb = self.asset_emb(asset_ids) + self.group_emb(self.asset_group_ids)
        t_emb = self.time_emb(tau)
        cond = (ctx_summary + t_emb[:, None, :])[:, None, :, :]

        h = self.fut_in(x_tau) + self.fut_pos[:, :lf, :, :] + id_emb[None, None, :, :]
        if self.use_fut_clock:
            fc_in = fut_clock.to(h.dtype) if fut_clock is not None else x_tau.new_zeros((b_sz, lf, self.fut_clock_dim))
            h = h + self.clock_in(fc_in)[:, :lf, None, :]

        for blk in self.dec_blocks:
            h = blk(h, cond, fut_asset_valid)
        shift, scale = self.out_ada(cond).chunk(2, dim=-1)
        h = self.out_norm(h) * (1.0 + scale) + shift
        return self.out_proj(h)

    @torch.no_grad()
    def sample_trajectories(
        self,
        ctx_val: torch.Tensor,
        ctx_mask: torch.Tensor,
        n_samples: int = 48,
        n_steps: int = 32,
        seed: int | None = None,
        cfg_scale: float = 1.0,
        noise_scale: float = 1.0,
        corr_chol: torch.Tensor | None = None,
        fut_clock: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate coherent joint 58-asset trajectories via 2nd-order Heun ODE.

        Returns tensor of shape [n_samples, horizon_steps, n_assets, c_target]
        (or [B, horizon_steps, n_assets, c_target] when B > 1 and n_samples == 1).
        """
        was_training = self.training
        self.eval()
        device = ctx_val.device
        b_sz = ctx_val.shape[0]
        if not (b_sz == 1 or n_samples == 1):
            raise ValueError("Pass B=1 for multi-sample fan or n_samples=1 for batch mode")

        ctx_summary = self.encode_context(ctx_val, ctx_mask)
        uncond_summary = None
        if abs(cfg_scale - 1.0) > 1e-4:
            uncond_summary = self.encode_context(torch.zeros_like(ctx_val), torch.zeros_like(ctx_mask))

        win_1h = min(12, ctx_mask.shape[1])
        fut_asset_valid = (ctx_mask[:, -win_1h:, :, 0].amax(dim=1, keepdim=True) > 0.5).expand(
            b_sz, self.horizon_steps, self.n_assets
        )

        if b_sz == 1 and n_samples > 1:
            ctx_summary = ctx_summary.expand(n_samples, -1, -1)
            if uncond_summary is not None:
                uncond_summary = uncond_summary.expand(n_samples, -1, -1)
            fut_asset_valid = fut_asset_valid.expand(n_samples, -1, -1)
            if fut_clock is not None:
                if fut_clock.ndim == 2:
                    fut_clock = fut_clock.unsqueeze(0)
                fut_clock = fut_clock.expand(n_samples, -1, -1)
            n_out = n_samples
        else:
            if fut_clock is not None and fut_clock.ndim == 2:
                fut_clock = fut_clock.unsqueeze(0).expand(b_sz, -1, -1)
            n_out = b_sz

        gen = None
        if seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)

        active_chol = corr_chol if corr_chol is not None else (self.corr_chol if self.use_corr_prior else None)
        x = self._draw_base_noise(
            (n_out, self.horizon_steps, self.n_assets, self.c_target),
            device=device,
            dtype=ctx_val.dtype,
            generator=gen,
            corr_chol=active_chol,
        ) * float(noise_scale)
        taus = torch.linspace(0.0, 1.0, n_steps + 1, device=device, dtype=ctx_val.dtype)

        def vel_fn(x_cur: torch.Tensor, tau_vec: torch.Tensor) -> torch.Tensor:
            vc = self.predict_velocity(
                x_cur,
                tau_vec,
                ctx_summary,
                fut_asset_valid=fut_asset_valid,
                fut_clock=fut_clock,
            )
            if uncond_summary is not None:
                vu = self.predict_velocity(
                    x_cur,
                    tau_vec,
                    uncond_summary,
                    fut_asset_valid=fut_asset_valid,
                    fut_clock=fut_clock,
                )
                return vu + cfg_scale * (vc - vu)
            return vc

        for i in range(n_steps):
            t0 = float(taus[i])
            t1 = float(taus[i + 1])
            dt = t1 - t0
            tau0 = torch.full((n_out,), t0, device=device, dtype=ctx_val.dtype)
            v0 = vel_fn(x, tau0)
            x_euler = x + dt * v0
            tau1 = torch.full((n_out,), t1, device=device, dtype=ctx_val.dtype)
            v1 = vel_fn(x_euler, tau1)
            x = x + 0.5 * dt * (v0 + v1)

        if was_training:
            self.train()
        return x

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
