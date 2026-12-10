"""Cohorra Market World Model v6: Factored Spatio-Temporal Conditional Flow-Matching Transformer.

Implements all v4 + v6 architectural & physics upgrades (audits 2026-12-01):
- M1: Multi-scale Encoder -> Decoder temporal cross-attention (last 12 5m bars + 8x 3h pooled tokens)
      alongside AdaLN-Zero summary modulation.
- M2: Masks unobserved/unlaunched assets (`fut_asset_valid`) in decoder cross-asset attention during
      BOTH training and inference.
- M3: Clean conditioning (CFG disabled by default via `cfg_drop_prob=0.0` unless explicitly requested).
- M4: Heavy-tailed Correlated Student-t (df=5, unit-variance) base prior on channel 0 returns via
      deterministic chi-square mixing (`prior_df=5.0`; `prior_df=0.0` retains Gaussian for v4/v5 ckpts).
- M6/M7: Native in-distribution Conditional-Shock Training (`use_cond_shock=True`) with explicit
         `(cond_ret, cond_mask)` decoder inputs and on-manifold base noise (zero tau=0 Block Schur
         clobbering; untrained model produces 0.000% contagion).
- D3: Coverage-scaled sparse channel loss weighting (`min(1.0, active_frac / 0.25)`) preventing
      24x gradient spikes on sparse `log_liq_net_5m` batches.
- D5: Deterministic future session clock (`fut_clock`: US cash / NYSE holiday / weekend / ToD / DoW)
      injected directly into every future decoder step.
- M8: Exact single-stage Optimal-Transport Conditional Flow Matching (OT-CFM) with 2nd-order Heun ODE.
"""
from __future__ import annotations

import math
import warnings
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .factored_head import FactoredTotalAndProfileHead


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
    """Multi-head self-attention with cached 1D RoPE and optional key padding mask."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05, use_rope: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self._rope_cache: dict[tuple[int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self._diag_cache: dict[tuple[int, str], torch.Tensor] = {}

    def _get_rope(self, L: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (L, str(device), dtype)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        half = self.head_dim // 2
        pos = torch.arange(L, device=device, dtype=torch.float32)
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half, 1)
        )
        ang = pos[:, None] * freqs[None, :]
        cos = torch.cos(ang)[None, None, :, :].to(dtype)
        sin = torch.sin(ang)[None, None, :, :].to(dtype)
        self._rope_cache[key] = (cos, sin)
        return cos, sin

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[2]
        half = self.head_dim // 2
        cos, sin = self._get_rope(L, x.device, x.dtype)
        x1, x2 = x[..., :half], x[..., half:2 * half]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [N, L, D]; optional key_valid_mask: [N, L] bool (True = valid token to attend to)
        N, L, D = x.shape
        qkv = self.qkv(x).view(N, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.use_rope:
            q = self._apply_rope(q)
            k = self._apply_rope(k)

        attn_mask = None
        if key_valid_mask is not None:
            # Ensure every row attends to at least itself (diagonal True) so softmax is never all -inf!
            km = key_valid_mask[:, None, None, :]  # [N, 1, 1, L]
            d_key = (L, str(x.device))
            diag = self._diag_cache.get(d_key)
            if diag is None:
                diag = torch.eye(L, device=x.device, dtype=torch.bool)[None, None, :, :]
                self._diag_cache[d_key] = diag
            attn_mask = km | diag  # [N, 1, L, L] bool (True = allowed)

        drop_p = self.dropout if self.training else 0.0
        pad = (-self.head_dim) % 8
        if pad and attn_mask is not None:
            # Pad head_dim to a multiple of 8 (e.g., 44 -> 48) so cuDNN/MemEfficientAttention
            # runs in fused BF16 instead of falling back to unfused FP32 math attention;
            # zero-padding with explicit scale = head_dim**-0.5 is mathematically identical.
            q_in = F.pad(q, (0, pad))
            k_in = F.pad(k, (0, pad))
            v_in = F.pad(v, (0, pad))
            out = F.scaled_dot_product_attention(
                q_in, k_in, v_in, attn_mask=attn_mask, dropout_p=drop_p, scale=self.head_dim ** -0.5
            )[..., :self.head_dim]
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=drop_p
            )
        out = out.transpose(1, 2).contiguous().view(N, L, D)
        return self.proj(out)


class CrossAttention(nn.Module):
    """Multi-head cross-attention from future horizon steps [N, L_q, D] into multi-scale context [N, L_k, D]."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x_q: torch.Tensor, mem_kv: torch.Tensor) -> torch.Tensor:
        N, Lq, D = x_q.shape
        Lk = mem_kv.shape[1]
        q = self.q_proj(x_q).view(N, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(mem_kv).view(N, Lk, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(N, Lq, D)
        return self.proj(out)


class SpatioTemporalEncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.05):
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
        # x: [B, L, A, D]; asset_valid_mask: [B, L, A] bool
        B, L, A, D = x.shape
        xt = x.permute(0, 2, 1, 3).reshape(B * A, L, D)
        xt = xt + self.attn_t(self.norm_t(xt))
        x = xt.view(B, A, L, D).permute(0, 2, 1, 3)

        xa = x.reshape(B * L, A, D)
        km = asset_valid_mask.reshape(B * L, A) if asset_valid_mask is not None else None
        xa = xa + self.attn_a(self.norm_a(xa), key_valid_mask=km)
        x = xa.view(B, L, A, D)

        x = x + self.mlp(self.norm_m(x))
        return x


class AdaLNZeroDiTBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.05,
        use_cross_attn: bool = False,
    ):
        super().__init__()
        self.use_cross_attn = use_cross_attn
        self.norm_t = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn_t = RoPEAttention(d_model, n_heads, dropout=dropout, use_rope=True)
        if use_cross_attn:
            self.norm_x = nn.LayerNorm(d_model, elementwise_affine=False)
            self.cross_attn = CrossAttention(d_model, n_heads, dropout=dropout)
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
        n_chunks = 12 if use_cross_attn else 9
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, n_chunks * d_model))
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
        ctx_mem: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, A, D = x.shape
        if self.use_cross_attn:
            st, sct, gt, sx, scx, gx, sa, sca, ga, sm, scm, gm = self.ada(cond).chunk(12, dim=-1)
        else:
            st, sct, gt, sa, sca, ga, sm, scm, gm = self.ada(cond).chunk(9, dim=-1)

        h = self._mod(self.norm_t(x), st, sct)
        ht = h.permute(0, 2, 1, 3).reshape(B * A, L, D)
        ht = self.attn_t(ht).view(B, A, L, D).permute(0, 2, 1, 3)
        x = x + gt * ht

        if self.use_cross_attn and ctx_mem is not None:
            # M1 FIX: Attend per-asset from future steps [B*A, Lf, D] into multi-scale context memory [B*A, K_mem, D]
            K_mem = ctx_mem.shape[1]
            hx = self._mod(self.norm_x(x), sx, scx)
            q_in = hx.permute(0, 2, 1, 3).reshape(B * A, L, D)
            kv_in = ctx_mem.permute(0, 2, 1, 3).reshape(B * A, K_mem, D)
            hx_out = self.cross_attn(q_in, kv_in).view(B, A, L, D).permute(0, 2, 1, 3)
            x = x + gx * hx_out

        h = self._mod(self.norm_a(x), sa, sca)
        ha = h.reshape(B * L, A, D)
        km = asset_valid_mask.reshape(B * L, A) if asset_valid_mask is not None else None
        ha = self.attn_a(ha, key_valid_mask=km).view(B, L, A, D)
        x = x + ga * ha

        h = self._mod(self.norm_m(x), sm, scm)
        x = x + gm * self.mlp(h)
        return x


class MarketWorldModel(nn.Module):
    """Multi-asset Optimal-Transport Conditional Flow-Matching World Model for Hyperliquid Crypto + HIP-3."""

    def __init__(
        self,
        n_assets: int,
        n_groups: int,
        c_total: int,
        c_target: int,
        horizon_steps: int,
        asset_group_ids: list[int],
        d_model: int = 384,
        n_heads: int = 8,
        enc_layers: int = 4,
        dec_layers: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.05,
        grad_ckpt: bool = False,
        corr_chol: torch.Tensor | None = None,
        prior_df: float = 0.0,
        use_cross_attn: bool = False,
        use_fut_clock: bool = False,
        fut_clock_dim: int = 6,
        use_cond_shock: bool = False,
        cond_shock_prob: float = 0.25,
        ctx_bottleneck_dim: int = 0,
        use_scale_head: bool = False,
        scale_df: float = 5.0,
        martingale_sym: bool = False,
        use_scale_skip: bool = False,
        use_dyn_corr: bool = False,
        dyn_corr_rank: int = 6,
        use_whitened_flow: bool = False,
        use_factored_r2: bool = False,
        use_session_profile_r3: bool = False,
        use_asym_tails_r4: bool = False,
        min_group_df: float = 2.8,
        use_mkt_disp_skip: bool = False,
        use_multi_horizon_4h_24h: bool = False,
        ctx_summary_norm: bool = False,
    ):
        super().__init__()
        self.n_assets = n_assets
        self.n_groups = n_groups
        self.c_total = c_total
        self.c_target = c_target
        self.horizon_steps = horizon_steps
        self.d_model = d_model
        self.grad_ckpt = grad_ckpt
        self.prior_df = float(prior_df)
        self.use_cross_attn = bool(use_cross_attn)
        self.use_fut_clock = bool(use_fut_clock)
        self.fut_clock_dim = int(fut_clock_dim)
        self.use_cond_shock = bool(use_cond_shock)
        self.cond_shock_prob = float(cond_shock_prob)
        self.ctx_bottleneck_dim = int(ctx_bottleneck_dim)
        self.use_scale_head = bool(use_scale_head)
        self.scale_df = float(scale_df)
        self.martingale_sym = bool(martingale_sym)
        self.use_scale_skip = bool(use_scale_skip)
        self.use_dyn_corr = bool(use_dyn_corr)
        self.dyn_corr_rank = int(dyn_corr_rank)
        self.use_whitened_flow = bool(use_whitened_flow)
        self.use_factored_r2 = bool(use_factored_r2)
        self.use_session_profile_r3 = bool(use_session_profile_r3)
        self.use_asym_tails_r4 = bool(use_asym_tails_r4)
        self.min_group_df = float(min_group_df)
        self.use_mkt_disp_skip = bool(use_mkt_disp_skip)
        self.use_multi_horizon_4h_24h = bool(use_multi_horizon_4h_24h)
        self.ctx_summary_norm = bool(ctx_summary_norm)

        self.register_buffer("asset_group_ids", torch.tensor(asset_group_ids, dtype=torch.long), persistent=True)
        self.register_buffer("_asset_ids", torch.arange(n_assets, dtype=torch.long), persistent=False)
        # Shrinkage correlation Cholesky factor [A, A] for correlated base noise on channel 0 returns
        eye_a = torch.eye(n_assets, dtype=torch.float32)
        self.register_buffer(
            "corr_chol",
            corr_chol.clone().float() if corr_chol is not None else eye_a,
            persistent=True,
        )
        self.use_corr_prior = corr_chol is not None

        self.asset_emb = nn.Embedding(n_assets, d_model)
        self.group_emb = nn.Embedding(n_groups, d_model)

        self.ctx_in = nn.Linear(2 * c_total, d_model)
        self.enc_blocks = nn.ModuleList([
            SpatioTemporalEncoderBlock(d_model, n_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(enc_layers)
        ])
        self.enc_norm = nn.LayerNorm(d_model)

        # Multi-scale causal context summary (last step + 1h + 6h + 24h pooled)
        # Optional low-rank bottleneck preserves volatility/correlation regime cleanly.
        fuse_mid = self.ctx_bottleneck_dim if self.ctx_bottleneck_dim > 0 else d_model
        fuse_layers: list[nn.Module] = [
            nn.Linear(4 * d_model, fuse_mid),
            nn.SiLU(),
            nn.Linear(fuse_mid, d_model),
        ]
        if self.ctx_summary_norm:
            fuse_layers.append(nn.LayerNorm(d_model))
        self.ctx_fuse = nn.Sequential(*fuse_layers)
        if self.use_cross_attn:
            # Learned positional embeddings for the 20 multi-scale memory tokens (12 recent 5m + 8x 3h blocks)
            self.mem_pos = nn.Parameter(torch.randn(1, 20, 1, d_model) * 0.02)

        # Conditional Flow-Matching velocity network
        self.time_emb = SinusoidalTimeEmbed(d_model)
        fut_in_dim = c_target + 2 if self.use_cond_shock else c_target
        self.fut_in = nn.Linear(fut_in_dim, d_model)
        self.fut_pos = nn.Parameter(torch.randn(1, horizon_steps, 1, d_model) * 0.02)
        if self.use_fut_clock:
            self.clock_in = nn.Linear(self.fut_clock_dim, d_model)

        self.dec_blocks = nn.ModuleList([
            AdaLNZeroDiTBlock(
                d_model, n_heads, mlp_ratio=mlp_ratio, dropout=dropout, use_cross_attn=self.use_cross_attn
            )
            for _ in range(dec_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.out_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.out_ada[-1].weight)
        nn.init.zeros_(self.out_ada[-1].bias)
        self.out_proj = nn.Linear(d_model, c_target)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        if self.use_scale_head:
            # S2/S2c Conditional 2h Log-Scale Head: predicts bounded per-asset log-scale adjustment
            # from (ctx_summary, optional direct causal ctx stats, future_clock_mean), zero-initialized.
            s_in = d_model + (self.fut_clock_dim if self.use_fut_clock else 0) + (3 * c_total if self.use_scale_skip else 0)
            self.scale_head = nn.Sequential(
                nn.LayerNorm(s_in),
                nn.Linear(s_in, d_model // 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 1),
            )
            nn.init.zeros_(self.scale_head[-1].weight)
            nn.init.zeros_(self.scale_head[-1].bias)

        if self.use_dyn_corr:
            # S2d Dynamic Cross-Asset Correlation Head: predicts rank-K residual factors F [B, A, K]
            # + per-asset positive decoupling ridge d_extra [B, A], zero-initialized so step 0 ~= R_ewma.
            c_in = d_model + (self.fut_clock_dim if self.use_fut_clock else 0) + (3 * c_total if self.use_scale_skip else 0)
            self.dyn_corr_head = nn.Sequential(
                nn.LayerNorm(c_in),
                nn.Linear(c_in, d_model // 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, self.dyn_corr_rank + 1),
            )
            nn.init.zeros_(self.dyn_corr_head[-1].weight)
            nn.init.zeros_(self.dyn_corr_head[-1].bias)

        if self.use_factored_r2:
            self.factored_head = FactoredTotalAndProfileHead(
                d_model=d_model,
                n_assets=n_assets,
                n_groups=n_groups,
                horizon_steps=horizon_steps,
                fut_clock_dim=self.fut_clock_dim,
                ctx_skip_dim=3 * c_total,
                asset_group_ids=asset_group_ids,
                dyn_corr_rank=self.dyn_corr_rank,
                use_session_profile_r3=self.use_session_profile_r3,
                use_asym_tails_r4=self.use_asym_tails_r4,
                min_group_df=self.min_group_df,
                use_mkt_disp_skip=self.use_mkt_disp_skip,
                use_multi_horizon_4h_24h=self.use_multi_horizon_4h_24h,
                ctx_summary_norm=self.ctx_summary_norm,
            )

    def _extract_scale_skip_feats(
        self,
        ctx_val: torch.Tensor,
        ctx_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Causal last-1h mean, last-1h RMS, and last-6h mean of all context channels [B, A, 3*C]."""
        Lc = ctx_val.shape[1]
        w1 = min(12, Lc)
        w6 = min(72, Lc)
        v1 = (ctx_val[:, -w1:] * ctx_mask[:, -w1:]).float()
        m1 = ctx_mask[:, -w1:].float()
        c1 = m1.sum(dim=1).clamp_min(1.0)
        mean_1h = (v1.sum(dim=1) / c1).clamp(-8.0, 8.0)
        rms_1h = torch.sqrt(((v1 * v1).sum(dim=1) / c1).clamp_min(0.0)).clamp(0.0, 8.0)
        v6 = (ctx_val[:, -w6:] * ctx_mask[:, -w6:]).float()
        m6 = ctx_mask[:, -w6:].float()
        mean_6h = (v6.sum(dim=1) / m6.sum(dim=1).clamp_min(1.0)).clamp(-8.0, 8.0)
        return torch.cat([mean_1h, rms_1h, mean_6h], dim=-1).to(ctx_val.dtype)

    def predict_log_scale(
        self,
        ctx_summary: torch.Tensor,
        fut_clock: torch.Tensor | None = None,
        ctx_skip: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict bounded per-asset 2h conditional log-scale adjustment [B, A] in [-0.85, +0.85]."""
        B, A, _ = ctx_summary.shape
        parts = [ctx_summary]
        if self.use_scale_skip:
            if ctx_skip is not None:
                if ctx_skip.shape[0] == 1 and B > 1:
                    ctx_skip = ctx_skip.expand(B, -1, -1)
                parts.append(ctx_skip.to(ctx_summary.dtype))
            else:
                parts.append(ctx_summary.new_zeros((B, A, 3 * self.c_total)))
        if self.use_fut_clock:
            if fut_clock is not None:
                if fut_clock.ndim == 2:
                    fc_m = fut_clock.mean(dim=0, keepdim=True).expand(B, -1)
                else:
                    fc_m = fut_clock.mean(dim=1)
                fc_feat = fc_m[:, None, :].expand(B, A, self.fut_clock_dim).to(ctx_summary.dtype)
            else:
                fc_feat = ctx_summary.new_zeros((B, A, self.fut_clock_dim))
            parts.append(fc_feat)
        h_in = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        raw = self.scale_head(h_in).squeeze(-1)
        return 0.85 * torch.tanh(raw / 0.85)

    def predict_dyn_corr(
        self,
        ctx_summary: torch.Tensor,
        base_chol: torch.Tensor | None = None,
        fut_clock: torch.Tensor | None = None,
        ctx_skip: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict guaranteed-SPD unit-diagonal dynamic correlation (L_dyn, R_dyn) [B, A, A] in float32."""
        B, A, _ = ctx_summary.shape
        device = ctx_summary.device
        parts = [ctx_summary]
        if self.use_scale_skip:
            if ctx_skip is not None:
                if ctx_skip.shape[0] == 1 and B > 1:
                    ctx_skip = ctx_skip.expand(B, -1, -1)
                parts.append(ctx_skip.to(ctx_summary.dtype))
            else:
                parts.append(ctx_summary.new_zeros((B, A, 3 * self.c_total)))
        if self.use_fut_clock:
            if fut_clock is not None:
                if fut_clock.ndim == 2:
                    fc_m = fut_clock.mean(dim=0, keepdim=True).expand(B, -1)
                else:
                    fc_m = fut_clock.mean(dim=1)
                fc_feat = fc_m[:, None, :].expand(B, A, self.fut_clock_dim).to(ctx_summary.dtype)
            else:
                fc_feat = ctx_summary.new_zeros((B, A, self.fut_clock_dim))
            parts.append(fc_feat)
        h_in = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        raw = self.dyn_corr_head(h_in)  # [B, A, K+1]

        with torch.amp.autocast(device_type=device.type, enabled=False):
            raw_f = raw.float()
            F = 0.65 * torch.tanh(raw_f[:, :, :self.dyn_corr_rank])  # [B, A, K], 0 at step 0
            # Positive diagonal decoupling ridge: softplus(0 - 4.0) ~= 0.018 at step 0, can grow smoothly for decoupling
            d_extra = torch.nn.functional.softplus(raw_f[:, :, self.dyn_corr_rank] - 4.0).clamp(1e-4, 3.0)  # [B, A]
            L0 = (base_chol if base_chol is not None else self.corr_chol).to(device=device, dtype=torch.float32)
            if L0.ndim == 2:
                L0 = L0.unsqueeze(0).expand(B, -1, -1)
            elif L0.shape[0] == 1 and B > 1:
                L0 = L0.expand(B, -1, -1)
            R0 = torch.matmul(L0, L0.transpose(-1, -2))
            eye = torch.eye(A, device=device, dtype=torch.float32).unsqueeze(0)
            C = R0 + torch.matmul(F, F.transpose(-1, -2)) + torch.diag_embed(d_extra)
            inv_std = torch.rsqrt(torch.diagonal(C, dim1=-2, dim2=-1).clamp_min(1e-5))
            R_dyn = C * inv_std.unsqueeze(-1) * inv_std.unsqueeze(-2)
            R_dyn = 0.9999 * (0.5 * (R_dyn + R_dyn.transpose(-1, -2))) + 1e-4 * eye
            L_dyn = torch.linalg.cholesky(R_dyn)
        return L_dyn, R_dyn

    @staticmethod
    def _schur_impute_and_whiten(
        x_obs: torch.Tensor,
        mask: torch.Tensor,
        L_wf: torch.Tensor,
        z_white: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Schur-complement conditional imputation for unobserved assets before L_wf^{-1} whitening.

        Guarantees Cov(u_1) == I_A for ALL assets regardless of asset ordering or missingness pattern,
        eliminating variance explosion & noise injection into observed later-indexed assets (P0-1 fix).
        Inputs are float32: x_obs [B, Lf, A], mask [B, Lf, A], L_wf [B, A, A], z_white [B, Lf, A].
        """
        B, Lf, A = x_obs.shape
        device = x_obs.device
        u_out = torch.empty_like(x_obs)
        for bi in range(B):
            L = L_wf[bi]  # [A, A]
            m_b = mask[bi] > 0.5  # [Lf, A]
            if bool(m_b.all().item()):
                u_out[bi] = torch.linalg.solve_triangular(L, x_obs[bi].T, upper=False).T
                continue
            if not bool(m_b.any().item()):
                u_out[bi] = z_white[bi]
                continue
            R = torch.matmul(L, L.T)
            R = 0.5 * (R + R.T)
            x_imp = x_obs[bi].clone()
            # Group steps by identical boolean observation mask (typically 1-2 unique patterns per 2h window)
            uniq_masks, inv_idx = torch.unique(m_b, dim=0, return_inverse=True)
            for pi in range(uniq_masks.shape[0]):
                step_idx = torch.nonzero(inv_idx == pi, as_tuple=False).squeeze(-1)
                obs_idx = torch.nonzero(uniq_masks[pi], as_tuple=False).squeeze(-1)
                unobs_idx = torch.nonzero(~uniq_masks[pi], as_tuple=False).squeeze(-1)
                if unobs_idx.numel() == 0:
                    continue
                if obs_idx.numel() == 0:
                    z_corr = torch.matmul(z_white[bi, step_idx], L.T)
                    x_imp[step_idx] = z_corr
                    continue
                R_oo = R.index_select(0, obs_idx).index_select(1, obs_idx)
                R_oo = R_oo + 1e-5 * torch.eye(obs_idx.numel(), device=device, dtype=torch.float32)
                R_uo = R.index_select(0, unobs_idx).index_select(1, obs_idx)
                R_uu = R.index_select(0, unobs_idx).index_select(1, unobs_idx)
                L_oo = torch.linalg.cholesky(R_oo)
                # M = R_uo L_oo^{-T}  ->  M M^T = R_uo R_oo^{-1} R_ou
                M = torch.linalg.solve_triangular(L_oo, R_uo.T, upper=False).T  # [|U|, |O|]
                sig_cond = R_uu - torch.matmul(M, M.T)
                sig_cond = 0.5 * (sig_cond + sig_cond.T) + 1e-4 * torch.eye(
                    unobs_idx.numel(), device=device, dtype=torch.float32
                )
                L_cond = torch.linalg.cholesky(sig_cond)
                x_o = x_obs[bi].index_select(0, step_idx).index_select(1, obs_idx)  # [S_p, |O|]
                w_o = torch.linalg.solve_triangular(L_oo, x_o.T, upper=False)  # [|O|, S_p]
                mu_u = torch.matmul(M, w_o).T  # [S_p, |U|]
                eps_u = z_white[bi].index_select(0, step_idx).index_select(1, unobs_idx)  # [S_p, |U|]
                x_u = mu_u + torch.matmul(eps_u, L_cond.T)
                x_imp[step_idx[:, None], unobs_idx[None, :]] = x_u
            u_out[bi] = torch.linalg.solve_triangular(L, x_imp.T, upper=False).T
        return u_out.clamp(-14.0, 14.0)

    def _draw_base_noise(
        self,
        shape: tuple[int, int, int, int],
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
        corr_chol: torch.Tensor | None = None,
        isotropic: bool = False,
    ) -> torch.Tensor:
        """Draw base noise z; ch 0 uses correlated Gaussian or unit-variance Student-t(df=prior_df) copula."""
        N, Lf, A, C = shape
        # Draw base noise & Cholesky matmul in full float32 outside bf16 autocast!
        with torch.amp.autocast(device_type=device.type, enabled=False):
            if generator is not None:
                z = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
            else:
                z = torch.randn(shape, device=device, dtype=torch.float32)

            chol = None if isotropic else (corr_chol if corr_chol is not None else (self.corr_chol if self.use_corr_prior else None))
            z0 = z[:, :, :, 0]
            if chol is not None:
                chol_f = chol.to(device=device, dtype=torch.float32)
                # z0 is [N, Lf, A]; chol_f.transpose(-1, -2) is [A, A] or [N, A, A] -> [N, Lf, A]
                z0 = torch.matmul(z0, chol_f.transpose(-1, -2))

            if self.prior_df > 2.0:
                # M4 FIX: Exact unit-variance Multivariate Student-t(df) via deterministic chi-square mixing!
                # Shared per-step scale across all A assets matches empirical cross-sectional tail dependence.
                df_int = max(3, int(round(self.prior_df)))
                if generator is not None:
                    g_chi = torch.randn((N, Lf, df_int), device=device, dtype=torch.float32, generator=generator)
                else:
                    g_chi = torch.randn((N, Lf, df_int), device=device, dtype=torch.float32)
                chi_over_df = g_chi.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-4)  # [N, Lf, 1]
                t_unit_scale = math.sqrt((float(df_int) - 2.0) / float(df_int))
                z0 = (z0 / torch.sqrt(chi_over_df) * t_unit_scale).clamp(-18.0, 18.0)

            if chol is not None or self.prior_df > 2.0:
                z = z.clone()
                z[:, :, :, 0] = z0
        return z.to(dtype)

    def _build_ctx_memory(self, h: torch.Tensor) -> torch.Tensor:
        """Extract 20 multi-scale causal memory tokens [B, 20, A, D] from encoder hidden states [B, L, A, D]."""
        B, L, A, D = h.shape
        # 1. Last 12 raw 5m bars (immediate 1-hour high-resolution microstructure)
        if L >= 12:
            recent = h[:, -12:, :, :]
        else:
            pad = h[:, :1, :, :].expand(B, 12 - L, A, D)
            recent = torch.cat([pad, h], dim=1)
        # 2. 8 equal-width coarse segments covering the full context window (3h each when L=288)
        edges = torch.linspace(0, L, 9, device=h.device)
        coarse_list = []
        for i in range(8):
            s = int(edges[i].item())
            e = max(s + 1, int(edges[i + 1].item()))
            coarse_list.append(h[:, s:e, :, :].mean(dim=1, keepdim=True))
        mem = torch.cat(coarse_list + [recent], dim=1)  # [B, 20, A, D]
        return mem + self.mem_pos

    def _id_embedding(self) -> torch.Tensor:
        """Per-asset + per-group embeddings."""
        return self.asset_emb(self._asset_ids) + self.group_emb(self.asset_group_ids)

    def encode_context(
        self,
        ctx_val: torch.Tensor,
        ctx_mask: torch.Tensor,
        return_memory: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode causal history [B, L_ctx, A, C] -> summary [B, A, D] (and optional memory [B, 20, A, D])."""
        B, L, A, _ = ctx_val.shape
        x = torch.cat([ctx_val * ctx_mask, ctx_mask], dim=-1)
        h = self.ctx_in(x)
        id_emb = self._id_embedding()
        h = h + id_emb[None, None, :, :]

        asset_valid = ctx_mask[:, :, :, 0] > 0.5
        for blk in self.enc_blocks:
            if self.grad_ckpt and self.training:
                h = grad_checkpoint(blk, h, asset_valid, use_reentrant=False)
            else:
                h = blk(h, asset_valid)
        h = self.enc_norm(h)

        last_step = h[:, -1, :, :]
        pool_1h = h[:, -min(12, L):, :, :].mean(dim=1)
        pool_6h = h[:, -min(72, L):, :, :].mean(dim=1)
        pool_all = h.mean(dim=1)
        summary = self.ctx_fuse(torch.cat([last_step, pool_1h, pool_6h, pool_all], dim=-1))
        if return_memory and self.use_cross_attn:
            return summary, self._build_ctx_memory(h)
        if return_memory:
            return summary, None
        return summary

    def predict_velocity(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        ctx_summary: torch.Tensor,
        fut_asset_valid: torch.Tensor | None = None,
        ctx_mem: torch.Tensor | None = None,
        fut_clock: torch.Tensor | None = None,
        cond_ret: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict OT-CFM velocity v_theta(x_tau, tau | ctx, fut_clock, cond_shock)."""
        B, Lf, A, _ = x_tau.shape
        id_emb = self._id_embedding()
        t_emb = self.time_emb(tau)
        cond = (ctx_summary + t_emb[:, None, :])[:, None, :, :]

        if self.use_cond_shock:
            if cond_ret is None:
                cond_ret = x_tau.new_zeros((B, Lf, A, 1))
            elif cond_ret.ndim == 3:
                cond_ret = cond_ret.unsqueeze(-1)
            if cond_mask is None:
                cond_mask = x_tau.new_zeros((B, Lf, A, 1))
            elif cond_mask.ndim == 3:
                cond_mask = cond_mask.unsqueeze(-1)
            fut_feat = torch.cat([x_tau, cond_ret.to(x_tau.dtype), cond_mask.to(x_tau.dtype)], dim=-1)
        else:
            fut_feat = x_tau

        h = self.fut_in(fut_feat) + self.fut_pos[:, :Lf, :, :] + id_emb[None, None, :, :]
        if self.use_fut_clock:
            # D5 FIX: Future deterministic session/holiday/ToD/DoW covariates [B, Lf, 6] -> [B, Lf, 1, D]
            # Default to zeros if omitted so clock_in always receives grads under DDP!
            fc_in = fut_clock.to(h.dtype) if fut_clock is not None else x_tau.new_zeros((B, Lf, self.fut_clock_dim))
            h = h + self.clock_in(fc_in)[:, :Lf, None, :]

        for blk in self.dec_blocks:
            if self.grad_ckpt and self.training:
                h = grad_checkpoint(blk, h, cond, fut_asset_valid, ctx_mem, use_reentrant=False)
            else:
                h = blk(h, cond, fut_asset_valid, ctx_mem)
        shift, scale = self.out_ada(cond).chunk(2, dim=-1)
        h = self.out_norm(h) * (1.0 + scale) + shift
        return self.out_proj(h)

    def predict_velocity_equivariant(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        ctx_summary: torch.Tensor,
        fut_asset_valid: torch.Tensor | None = None,
        ctx_mem: torch.Tensor | None = None,
        fut_clock: torch.Tensor | None = None,
        cond_ret: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact sign-equivariant velocity when martingale_sym=True and unshocked.

        Let S(x) negate channel 0 (returns) while preserving auxiliary channels 1..C-1.
        Defining v_sym(x) = 0.5 * (v(x) + S(v(S(x)))) enforces:
          - ch 0 (returns): strictly odd in x_0 -> E[r_t | ctx] == 0 identically for any S >= 1
          - ch 1..C-1 (vol/volume): strictly even in x_0 -> preserves coupled S-equivariance
        while retaining full conditional volatility, fat tails, clustering, and dynamic correlation.
        """
        v_pos = self.predict_velocity(
            x_tau, tau, ctx_summary,
            fut_asset_valid=fut_asset_valid, ctx_mem=ctx_mem, fut_clock=fut_clock,
            cond_ret=cond_ret, cond_mask=cond_mask,
        )
        if not self.martingale_sym:
            return v_pos
        is_shocked = None
        if cond_mask is not None:
            is_shocked = (cond_mask > 0.5).any(dim=(1, 2, 3))  # [B]
            if bool(is_shocked.all().item()):
                return v_pos
        x_neg = x_tau.clone()
        x_neg[:, :, :, 0] = -x_neg[:, :, :, 0]
        v_neg = self.predict_velocity(
            x_neg, tau, ctx_summary,
            fut_asset_valid=fut_asset_valid, ctx_mem=ctx_mem, fut_clock=fut_clock,
            cond_ret=cond_ret, cond_mask=cond_mask,
        )
        v_sym = 0.5 * (v_pos + v_neg)
        v_sym[:, :, :, 0] = 0.5 * (v_pos[:, :, :, 0] - v_neg[:, :, :, 0])
        if is_shocked is not None and bool(is_shocked.any().item()):
            return torch.where(is_shocked[:, None, None, None], v_pos, v_sym)
        return v_sym

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Inference-only package; use `sample_trajectories()` or `OpenModelBundle.simulate()`."""
        raise NotImplementedError("Inference-only package; use sample_trajectories() or OpenModelBundle.simulate().")

    @torch.no_grad()
    def sample_trajectories(
        self,
        ctx_val: torch.Tensor,
        ctx_mask: torch.Tensor,
        n_samples: int = 64,
        n_steps: int = 24,
        shock_spec: dict[str, Any] | None = None,
        multi_shock_specs: list[dict[str, Any]] | None = None,
        seed: int | None = None,
        cfg_scale: float = 1.0,
        noise_scale: float = 1.0,
        corr_chol: torch.Tensor | None = None,
        fut_clock: torch.Tensor | None = None,
        return_meta: bool = False,
        ch0_only: bool = False,
        sampling_mode: str = "mc",
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Generate N coherent joint multi-asset future trajectories."""
        was_training = self.training
        self.eval()
        device = ctx_val.device
        B = ctx_val.shape[0]
        assert B == 1 or n_samples == 1, "Pass B=1 for multi-sample fan or n_samples=1 for batch"

        if self.use_factored_r2 and (abs(float(noise_scale) - 1.0) > 1e-6 or abs(float(cfg_scale) - 1.0) > 1e-6):
            warnings.warn(
                f"use_factored_r2=True generates channel-0 returns analytically via FactoredTotalAndProfileHead "
                f"(ignoring ODE noise_scale={noise_scale} and cfg_scale={cfg_scale} on ch-0"
                f"{'; ch0_only=True skips the ODE entirely' if ch0_only else ''}).",
                UserWarning,
                stacklevel=2,
            )

        if self.use_cross_attn:
            ctx_summary, ctx_mem = self.encode_context(ctx_val, ctx_mask, return_memory=True)
        else:
            ctx_summary, ctx_mem = self.encode_context(ctx_val, ctx_mask), None

        uncond_summary, uncond_mem = None, None
        if abs(cfg_scale - 1.0) > 1e-4:
            if self.use_cross_attn:
                uncond_summary, uncond_mem = self.encode_context(
                    torch.zeros_like(ctx_val), torch.zeros_like(ctx_mask), return_memory=True
                )
            else:
                uncond_summary = self.encode_context(torch.zeros_like(ctx_val), torch.zeros_like(ctx_mask))

        # M2 FIX: Mask unlaunched/dead assets (unobserved over entire last 1h) out of decoder cross-asset attention!
        win_1h = min(12, ctx_mask.shape[1])
        fut_asset_valid = (ctx_mask[:, -win_1h:, :, 0].amax(dim=1, keepdim=True) > 0.5).expand(B, self.horizon_steps, self.n_assets)

        ctx_skip_b = (
            self._extract_scale_skip_feats(ctx_val, ctx_mask)
            if (self.use_factored_r2 or (self.use_scale_skip and (self.use_scale_head or self.use_dyn_corr)))
            else None
        )
        active_chol = corr_chol if corr_chol is not None else (self.corr_chol if self.use_corr_prior else None)
        f_params = None
        if self.use_factored_r2:
            fc_b = fut_clock.unsqueeze(0) if (fut_clock is not None and fut_clock.ndim == 2) else (
                fut_clock if fut_clock is not None else ctx_val.new_zeros((B, self.horizon_steps, self.fut_clock_dim))
            )
            f_params = self.factored_head.predict_params(
                ctx_summary,
                fc_b,
                ctx_skip_b,
                active_chol if active_chol is not None else self.corr_chol,
            )
            active_chol = f_params["L_2h"][0] if (B == 1 and n_samples > 1) else f_params["L_2h"]
        elif self.use_dyn_corr:
            fc_b = fut_clock.unsqueeze(0) if (fut_clock is not None and fut_clock.ndim == 2) else fut_clock
            L_dyn_b, _ = self.predict_dyn_corr(ctx_summary, base_chol=active_chol, fut_clock=fc_b, ctx_skip=ctx_skip_b)
            active_chol = L_dyn_b[0] if (B == 1 and n_samples > 1) else L_dyn_b

        if B == 1 and n_samples > 1:
            ctx_summary = ctx_summary.expand(n_samples, -1, -1)
            if ctx_mem is not None:
                ctx_mem = ctx_mem.expand(n_samples, -1, -1, -1)
            if uncond_summary is not None:
                uncond_summary = uncond_summary.expand(n_samples, -1, -1)
            if uncond_mem is not None:
                uncond_mem = uncond_mem.expand(n_samples, -1, -1, -1)
            fut_asset_valid = fut_asset_valid.expand(n_samples, -1, -1)
            if fut_clock is not None:
                if fut_clock.ndim == 2:
                    fut_clock = fut_clock.unsqueeze(0)
                fut_clock = fut_clock.expand(n_samples, -1, -1)
            N = n_samples
        else:
            if fut_clock is not None and fut_clock.ndim == 2:
                fut_clock = fut_clock.unsqueeze(0).expand(B, -1, -1)
            N = B

        gen = None
        if seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)

        # When use_whitened_flow=True (S2e), draw isotropic Student-t base noise (isotropic=True)
        # and apply L_dyn AFTER the ODE so cross-asset correlation is 100% preserved!
        x = self._draw_base_noise(
            (N, self.horizon_steps, self.n_assets, self.c_target),
            device=device, dtype=ctx_val.dtype, generator=gen,
            corr_chol=active_chol, isotropic=self.use_whitened_flow,
        ) * float(noise_scale)
        z0 = x.clone()
        taus = torch.linspace(0.0, 1.0, n_steps + 1, device=device, dtype=ctx_val.dtype)

        # P1-1 FIX: Pre-compute scale_mult once before shock setup so cond_ret & clamping match scale_head space!
        scale_mult = None
        if self.use_factored_r2 and f_params is not None:
            scale_mult = torch.exp(f_params["log_s_2h"]).to(x.dtype)
            if B == 1 and n_samples > 1:
                scale_mult = scale_mult.expand(n_samples, -1)
        elif self.use_scale_head:
            log_s_eff = self.predict_log_scale(ctx_summary, fut_clock, ctx_skip=ctx_skip_b)  # [N, A]
            scale_mult = torch.exp(log_s_eff).to(x.dtype)  # [N, A]

        # Normalize single or multi-asset shocks into a unified active shock list
        raw_specs: list[dict[str, Any]] = []
        if multi_shock_specs:
            raw_specs.extend(multi_shock_specs)
        elif shock_spec is not None:
            raw_specs.append(shock_spec)

        active_shocks: list[tuple[int, int, torch.Tensor, float]] = []
        for sp in raw_specs:
            strength = float(sp.get("strength", 1.0))
            if abs(strength) > 0:
                a_i = int(sp["asset_idx"])
                c_i = int(sp.get("channel_idx", 0))
                prof_raw = torch.tensor(sp["target_profile"], device=device, dtype=ctx_val.dtype)
                active_shocks.append((a_i, c_i, prof_raw, strength))

        # For whitened flow or factored R2 + ch0 shocks, run unconditional path sampling -> correlated space,
        # then apply exact Block Schur conditional shock on R_dyn / R_2h so shocked targets match target_profile!
        defer_whitened_ch0_shocks = bool(
            (self.use_whitened_flow or self.use_factored_r2)
            and any(c_i == 0 for _, c_i, _, _ in active_shocks)
        )
        ode_shocks = [s for s in active_shocks if not (defer_whitened_ch0_shocks and s[1] == 0)]

        # Fast path: when use_factored_r2=True with no ODE-level shocks and caller only needs ch-0 returns,
        # paths_r2 overwrites x[:, :, :, 0] identically using its own seeded RNG without reading the ODE output.
        # Skipping the discarded 2*n_steps Heun DiT passes produces bit-for-bit identical ch-0 trajectories.
        skip_unused_ode = bool(
            ch0_only
            and self.use_factored_r2
            and f_params is not None
            and not ode_shocks
        )

        if skip_unused_ode:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                paths_r2, _ = self.factored_head.sample_totals_and_paths(
                    f_params,
                    n_samples=n_samples,
                    seed=int(seed if seed is not None else 42),
                    bridge_eta=None,
                    sampling_mode=sampling_mode,
                )
            x = torch.zeros((N, self.horizon_steps, self.n_assets, self.c_target), device=device, dtype=ctx_val.dtype)
            x[:, :, :, 0] = paths_r2.to(x.dtype)
        else:
            cond_ret = None
            cond_mask = None
            if self.use_cond_shock:
                cond_ret = x.new_zeros((N, self.horizon_steps, self.n_assets, 1))
                cond_mask = x.new_zeros((N, self.horizon_steps, self.n_assets, 1))
                for a_i, c_i, prof, st_i in ode_shocks:
                    if c_i == 0:
                        prof_eff = (prof[None, :] / scale_mult[:, a_i:a_i + 1].clamp_min(0.25)) if scale_mult is not None else prof[None, :].expand(N, -1)
                        cond_ret[:, :, a_i, 0] = prof_eff.clamp(-12.0, 12.0) * st_i
                        cond_mask[:, :, a_i, 0] = st_i
                        fut_asset_valid = fut_asset_valid.clone()
                        fut_asset_valid[:, :, a_i] = True
            else:
                ch0_shocks = [s for s in ode_shocks if s[1] == 0]
                if ch0_shocks and active_chol is not None:
                    chol_2d = active_chol[0] if active_chol.ndim == 3 else active_chol
                    sigma = torch.matmul(chol_2d.float(), chol_2d.float().T).to(device=device, dtype=torch.float32)
                    s_idx = torch.tensor([s[0] for s in ch0_shocks], device=device, dtype=torch.long)
                    sig_ss = sigma[s_idx][:, s_idx] + 1e-5 * torch.eye(len(s_idx), device=device, dtype=torch.float32)
                    sig_as = sigma[:, s_idx]
                    beta_mat = torch.linalg.solve(sig_ss, sig_as.T).T.to(ctx_val.dtype)
                    deltas = []
                    for a_i, _, prof, st_i in ch0_shocks:
                        prof_eff = (prof[None, :] / scale_mult[:, a_i:a_i + 1].clamp_min(0.25)) if scale_mult is not None else prof[None, :]
                        deltas.append((prof_eff - x[:, :, a_i, 0]) * st_i)
                    delta_s = torch.stack(deltas, dim=-1)
                    shift = torch.matmul(delta_s, beta_mat.T)
                    x = x.clone()
                    x[:, :, :, 0] = x[:, :, :, 0] + shift
                    z0 = x.clone()

            def apply_shock_clamp(x_cur: torch.Tensor, tau_val: float) -> torch.Tensor:
                if not ode_shocks:
                    return x_cur
                x_cur = x_cur.clone()
                for a_i, c_i, prof, st_i in ode_shocks:
                    prof_eff = (prof[None, :] / scale_mult[:, a_i:a_i + 1].clamp_min(0.25)) if (c_i == 0 and scale_mult is not None) else prof[None, :]
                    target_path = (1.0 - tau_val) * z0[:, :, a_i, c_i] + tau_val * prof_eff
                    x_cur[:, :, a_i, c_i] = (1.0 - st_i) * x_cur[:, :, a_i, c_i] + st_i * target_path
                return x_cur

            vel_call = self.predict_velocity if ode_shocks else self.predict_velocity_equivariant

            def vel_fn(x_cur: torch.Tensor, tau_vec: torch.Tensor) -> torch.Tensor:
                vc = vel_call(
                    x_cur, tau_vec, ctx_summary,
                    fut_asset_valid=fut_asset_valid,
                    ctx_mem=ctx_mem,
                    fut_clock=fut_clock,
                    cond_ret=cond_ret,
                    cond_mask=cond_mask,
                )
                if uncond_summary is not None:
                    vu = vel_call(
                        x_cur, tau_vec, uncond_summary,
                        fut_asset_valid=fut_asset_valid,
                        ctx_mem=uncond_mem,
                        fut_clock=fut_clock,
                        cond_ret=cond_ret,
                        cond_mask=cond_mask,
                    )
                    return vu + cfg_scale * (vc - vu)
                return vc

            for i in range(n_steps):
                t0 = float(taus[i])
                t1 = float(taus[i + 1])
                dt = t1 - t0
                x = apply_shock_clamp(x, t0)
                tau0 = torch.full((N,), t0, device=device, dtype=ctx_val.dtype)
                v0 = vel_fn(x, tau0)
                x_euler = apply_shock_clamp(x + dt * v0, t1)
                # Full 2nd-order Heun predictor-corrector on EVERY step including the final step!
                tau1 = torch.full((N,), t1, device=device, dtype=ctx_val.dtype)
                v1 = vel_fn(x_euler, tau1)
                x = x + 0.5 * dt * (v0 + v1)

            x = apply_shock_clamp(x, 1.0)
            if self.use_factored_r2 and f_params is not None:
                # R2/R3: Construct exact 2h total from factored MVT-t + i.i.d. Gaussian correlated
                # bridge increments (bridge_eta=None) so VR == 1.00 and 15m/1h/2h cov80 stay calibrated
                # without double-Student-t shrinkage from heavy-tailed flow residuals.
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    paths_r2, _ = self.factored_head.sample_totals_and_paths(
                        f_params,
                        n_samples=n_samples,
                        seed=int(seed if seed is not None else 42),
                        bridge_eta=None,
                        sampling_mode=sampling_mode,
                    )
                x = x.clone()
                x[:, :, :, 0] = paths_r2.to(x.dtype)
            else:
                if self.use_whitened_flow and active_chol is not None:
                    with torch.amp.autocast(device_type=device.type, enabled=False):
                        L_f = active_chol.to(device=device, dtype=torch.float32)
                        x0_corr = torch.matmul(x[:, :, :, 0].float(), L_f.transpose(-1, -2))
                    x = x.clone()
                    x[:, :, :, 0] = x0_corr.to(x.dtype)
                if scale_mult is not None:
                    x = x.clone()
                    x[:, :, :, 0] = x[:, :, :, 0] * scale_mult[:, None, :]
        if defer_whitened_ch0_shocks:
            ch0_shocks = [s for s in active_shocks if s[1] == 0]
            with torch.amp.autocast(device_type=device.type, enabled=False):
                L_2d = (active_chol[0] if (active_chol is not None and active_chol.ndim == 3) else (active_chol if active_chol is not None else self.corr_chol)).to(device=device, dtype=torch.float32)
                R_dyn_2d = torch.matmul(L_2d, L_2d.T)
                sm_vec = scale_mult[0].float() if scale_mult is not None else torch.ones(self.n_assets, device=device, dtype=torch.float32)
                sigma_s = R_dyn_2d * sm_vec[:, None] * sm_vec[None, :]
                s_idx = torch.tensor([s[0] for s in ch0_shocks], device=device, dtype=torch.long)
                sig_ss = sigma_s[s_idx][:, s_idx] + 1e-5 * torch.eye(len(s_idx), device=device, dtype=torch.float32)
                sig_as = sigma_s[:, s_idx]
                beta_mat = torch.linalg.solve(sig_ss, sig_as.T).T
                deltas = [(prof.float()[None, :] - x[:, :, a_i, 0].float()) * st_i for a_i, _, prof, st_i in ch0_shocks]
                delta_s = torch.stack(deltas, dim=-1)
                shift = torch.matmul(delta_s, beta_mat.T)
                x = x.clone()
                x[:, :, :, 0] = (x[:, :, :, 0].float() + shift).to(x.dtype)
        if was_training:
            self.train()
        if return_meta:
            meta: dict[str, torch.Tensor] = {}
            if scale_mult is not None:
                meta["scale_mult"] = scale_mult[0].detach().float()
            if active_chol is not None:
                L_2d = active_chol[0] if active_chol.ndim == 3 else active_chol
                meta["R_corr"] = torch.matmul(L_2d.float(), L_2d.float().T).detach()
            if f_params is not None:
                meta["step_w"] = f_params["step_w"][0].detach().float()
                if "log_s_4h" in f_params:
                    meta["log_s_4h"] = f_params["log_s_4h"][0].detach().float()
                if "log_s_24h" in f_params:
                    meta["log_s_24h"] = f_params["log_s_24h"][0].detach().float()
                if "p_crash" in f_params:
                    meta["p_crash"] = f_params["p_crash"][0].detach().float()
            return x, meta
        return x

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
