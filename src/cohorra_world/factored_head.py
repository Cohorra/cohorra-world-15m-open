"""Factored 2h total, per-step session scale profile, and asymmetric tail inference head.

Generates coherent 2h multi-asset return totals and variance-preserving intraday bridge paths
with dynamic cross-asset correlation, session volatility profiles, and analytical 4h/24h cones.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import gammaincinv, ndtri


class FactoredTotalAndProfileHead(nn.Module):
    """Inference head predicting 2h multi-asset return distribution, session profile, and 4h/24h cones."""

    def __init__(
        self,
        d_model: int,
        n_assets: int,
        n_groups: int,
        horizon_steps: int,
        fut_clock_dim: int,
        ctx_skip_dim: int,
        asset_group_ids: list[int],
        dyn_corr_rank: int = 6,
        use_session_profile_r3: bool = True,
        use_asym_tails_r4: bool = True,
        min_group_df: float = 2.8,
        use_mkt_disp_skip: bool = False,
        use_multi_horizon_4h_24h: bool = False,
        ctx_summary_norm: bool = False,
    ):
        super().__init__()
        self.n_assets = int(n_assets)
        self.n_groups = int(n_groups)
        self.horizon_steps = int(horizon_steps)
        self.fut_clock_dim = int(fut_clock_dim)
        self.ctx_skip_dim = int(ctx_skip_dim)
        self.dyn_corr_rank = int(dyn_corr_rank)
        self.use_session_profile_r3 = bool(use_session_profile_r3)
        self.use_asym_tails_r4 = bool(use_asym_tails_r4)
        self.min_group_df = float(min_group_df)
        self.use_mkt_disp_skip = bool(use_mkt_disp_skip)
        self.use_multi_horizon_4h_24h = bool(use_multi_horizon_4h_24h)
        self.ctx_summary_norm = bool(ctx_summary_norm)
        self.register_buffer("asset_group_ids", torch.tensor(asset_group_ids, dtype=torch.long), persistent=True)

        # Per-group Student-t df and group embeddings
        self.raw_group_df = nn.Parameter(torch.full((n_groups,), 1.05))
        self.group_emb = nn.Embedding(n_groups, 16)

        # 2h log-scale head
        mkt_disp_dim = 4 if self.use_mkt_disp_skip else 0
        in_2h = d_model + 16 + fut_clock_dim + self.ctx_skip_dim + mkt_disp_dim
        self.scale_2h_net = nn.Sequential(
            nn.LayerNorm(in_2h),
            nn.Linear(in_2h, 96),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(96, 1),
        )
        nn.init.zeros_(self.scale_2h_net[-1].weight)
        nn.init.zeros_(self.scale_2h_net[-1].bias)

        # Analytical 4h & 24h probability-cone scale heads
        if self.use_multi_horizon_4h_24h:
            self.scale_4h_net = nn.Sequential(
                nn.LayerNorm(in_2h),
                nn.Linear(in_2h, 64),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(64, 1),
            )
            self.scale_24h_net = nn.Sequential(
                nn.LayerNorm(in_2h),
                nn.Linear(in_2h, 64),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.scale_4h_net[-1].weight)
            nn.init.zeros_(self.scale_4h_net[-1].bias)
            nn.init.zeros_(self.scale_24h_net[-1].weight)
            nn.init.zeros_(self.scale_24h_net[-1].bias)

        # Dynamic 2h SPD correlation head: R_2h = (1 - alpha) R_prior + alpha corr(U U^T + diag(d))
        self.corr_u_net = nn.Sequential(
            nn.LayerNorm(in_2h),
            nn.Linear(in_2h, 64),
            nn.SiLU(),
            nn.Linear(64, dyn_corr_rank + 1),
        )
        nn.init.zeros_(self.corr_u_net[-1].weight)
        nn.init.zeros_(self.corr_u_net[-1].bias)
        self.corr_blend_logit = nn.Parameter(torch.tensor(-3.8))

        # Per-step session-profile head driven by fut_clock[h], transition flags, group emb, and ctx_skip
        if self.use_session_profile_r3:
            in_step = fut_clock_dim * 2 + 2 + 16 + self.ctx_skip_dim
            self.step_profile_net = nn.Sequential(
                nn.LayerNorm(in_step),
                nn.Linear(in_step, 48),
                nn.SiLU(),
                nn.Linear(48, 1),
            )
            nn.init.zeros_(self.step_profile_net[-1].weight)
            nn.init.zeros_(self.step_profile_net[-1].bias)

        # Zero-mean asymmetric stress-regime tail parameters (market-conditioned)
        if self.use_asym_tails_r4:
            in_mkt = d_model + fut_clock_dim + self.ctx_skip_dim
            self.crash_prob_net = nn.Sequential(
                nn.LayerNorm(in_mkt),
                nn.Linear(in_mkt, 48),
                nn.SiLU(),
                nn.Linear(48, 2),  # [logit_p_crash, logit_beta_corr_uplift]
            )
            nn.init.zeros_(self.crash_prob_net[-1].weight)
            with torch.no_grad():
                self.crash_prob_net[-1].bias.copy_(torch.tensor([-1.73, -1.73]))
            self.raw_group_skew_mu = nn.Parameter(torch.full((n_groups,), -1.8))
            self.raw_group_stress_gamma = nn.Parameter(torch.full((n_groups,), -1.2))

    def group_df(self) -> torch.Tensor:
        """Per-group Student-t df [G] clamped in [min_group_df, 30.0]."""
        base = 2.6 if self.min_group_df <= 2.8 else self.min_group_df
        return (base + F.softplus(self.raw_group_df)).clamp(self.min_group_df, 30.0)

    def asset_df(self) -> torch.Tensor:
        return self.group_df()[self.asset_group_ids]

    def _compute_tail_regime_params(
        self,
        p_crash: torch.Tensor,
        raw_skew: torch.Tensor,
        raw_gamma: torch.Tensor,
        B: int,
        A: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu0_a = (0.35 * torch.tanh(F.softplus(raw_skew)))[self.asset_group_ids]  # [A] in (0, 0.35)
        gamma_a = F.softplus(raw_gamma).clamp(0.0, 0.85)[self.asset_group_ids]  # [A]
        p_b = p_crash[:, None]  # [B, 1]
        mu0_b = mu0_a[None, :].expand(B, A)
        mu1_b = ((1.0 - p_b) / p_b) * mu0_b
        s_stress_rel = torch.exp(gamma_a)[None, :].expand(B, A)
        mix_var = (1.0 - p_b) * (1.0 + mu0_b ** 2) + p_b * (s_stress_rel ** 2 + mu1_b ** 2)
        norm_fac = torch.sqrt(mix_var.clamp_min(1e-4))
        return mu0_b / norm_fac, mu1_b / norm_fac, 1.0 / norm_fac, s_stress_rel / norm_fac

    def predict_params(
        self,
        ctx_summary: torch.Tensor,
        fut_clock: torch.Tensor,
        ctx_skip: torch.Tensor,
        base_chol: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Predict 2h scales, dynamic correlation R_2h/L_2h, per-step weights w_{h,a}, and tail params."""
        B, A, D = ctx_summary.shape
        H = self.horizon_steps
        device = ctx_summary.device

        # Run entire lightweight factored head (<0.2M params) in fp32 to eliminate bf16 exp/scale instability
        with torch.amp.autocast(device_type=device.type, enabled=False):
            ctx_summary = ctx_summary.float()
            fut_clock = fut_clock.float()
            ctx_skip = ctx_skip.float()

            g_emb = self.group_emb(self.asset_group_ids).float().unsqueeze(0).expand(B, A, -1)  # [B, A, 16]
            fc_mean = fut_clock.mean(dim=1).unsqueeze(1).expand(B, A, -1)  # [B, A, Fc]

            feat_parts = [ctx_summary, g_emb, fc_mean, ctx_skip]
            if self.use_mkt_disp_skip:
                # Causal cross-market 1h realized dispersion features masked over active observed assets only.
                c_tot = max(1, ctx_skip.shape[-1] // 3)
                ret_m1 = ctx_skip[:, :, 0]
                ret_rms1 = ctx_skip[:, :, c_tot]
                active = ret_rms1 > 1e-6
                has_act = active.any(dim=1, keepdim=True)
                w = torch.where(has_act, active.float(), torch.ones_like(ret_rms1))
                w_sum = w.sum(dim=1, keepdim=True).clamp_min(1.0)
                mkt_rms_mean = (ret_rms1 * w).sum(dim=1, keepdim=True) / w_sum
                diff_sq = ((ret_rms1 - mkt_rms_mean) ** 2) * w
                mkt_rms_std = (diff_sq.sum(dim=1, keepdim=True) / w_sum).clamp_min(1e-8).sqrt()
                n_act = w.sum(dim=1).long().clamp_min(1)
                sorted_rms, _ = torch.sort(torch.where(w > 0.5, ret_rms1, torch.full_like(ret_rms1, -1e9)), dim=1)
                q_idx = (A - n_act + ((n_act - 1).float() * 0.80).long()).clamp(0, A - 1)
                mkt_rms_q80 = sorted_rms.gather(1, q_idx.unsqueeze(1))
                mkt_abs_ret = ((ret_m1 * w).sum(dim=1, keepdim=True) / w_sum).abs()
                mkt_disp = torch.stack([mkt_rms_mean, mkt_rms_std, mkt_rms_q80, mkt_abs_ret], dim=-1).expand(B, A, 4)
                feat_parts.append(mkt_disp)
            feat_2h = torch.cat(feat_parts, dim=-1)

            raw_s_2h = self.scale_2h_net(feat_2h)
            log_s_2h = raw_s_2h.squeeze(-1).clamp(-0.95, 0.95)  # [B, A]

            # Dynamic 2h SPD correlation matrix
            L_base = base_chol.float()
            if L_base.ndim == 2:
                L_base = L_base.unsqueeze(0).expand(B, -1, -1)
            R_base = torch.matmul(L_base, L_base.transpose(-1, -2))
            diag_b = torch.diagonal(R_base, dim1=-2, dim2=-1).clamp_min(1e-6).sqrt()
            R_base = R_base / (diag_b.unsqueeze(-1) * diag_b.unsqueeze(-2))

            cu = self.corr_u_net(feat_2h)
            U = cu[:, :, :self.dyn_corr_rank]  # [B, A, r]
            d_pos = F.softplus(cu[:, :, -1]) + 0.35  # [B, A]
            C_raw = torch.matmul(U, U.transpose(-1, -2)) + torch.diag_embed(d_pos)
            d_c = torch.diagonal(C_raw, dim1=-2, dim2=-1).clamp_min(1e-6).sqrt()
            R_learned = C_raw / (d_c.unsqueeze(-1) * d_c.unsqueeze(-2))

            alpha = torch.sigmoid(self.corr_blend_logit.float()).clamp(0.0, 0.25)
            eye = torch.eye(A, device=device, dtype=torch.float32).unsqueeze(0)
            R_2h = (1.0 - alpha) * R_base + alpha * R_learned
            R_2h = 0.997 * R_2h + 0.003 * eye
            d_2h = torch.diagonal(R_2h, dim1=-2, dim2=-1).clamp_min(1e-6).sqrt()
            R_2h = R_2h / (d_2h.unsqueeze(-1) * d_2h.unsqueeze(-2))
            L_2h = torch.linalg.cholesky(R_2h)

            # Per-step variance profile w_{h,a} normalized so mean_h(w_{h,a}^2) == 1.0
            if self.use_session_profile_r3:
                fc_f = fut_clock  # [B, H, Fc]
                fc_prev = torch.cat([fc_f[:, :1, :], fc_f[:, :-1, :]], dim=1)
                fc_diff = fc_f - fc_prev
                pos = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32)
                pos_feat = torch.stack([pos, pos * pos], dim=-1).view(1, H, 1, 2).expand(B, H, A, 2)
                fc_exp = fc_f.unsqueeze(2).expand(B, H, A, -1)
                df_exp = fc_diff.unsqueeze(2).expand(B, H, A, -1)
                ge_exp = g_emb.unsqueeze(1).expand(B, H, A, -1)
                sk_exp = ctx_skip.unsqueeze(1).expand(B, H, A, -1)
                step_in = torch.cat([fc_exp, df_exp, pos_feat, ge_exp, sk_exp], dim=-1)
                raw_step = self.step_profile_net(step_in)
                raw_log_w = raw_step.squeeze(-1).clamp(-1.4, 1.4)  # [B, H, A]
                w2 = torch.exp(2.0 * raw_log_w)
                w2 = w2 / w2.mean(dim=1, keepdim=True).clamp_min(1e-6)  # exact mean(w^2) == 1
                step_w = torch.sqrt(w2)  # [B, H, A]
            else:
                step_w = torch.ones((B, H, A), device=device, dtype=torch.float32)

            out: dict[str, torch.Tensor] = {
                "log_s_2h": log_s_2h.float(),
                "R_base": R_base,
                "R_2h": R_2h,
                "L_2h": L_2h,
                "step_w": step_w,
                "asset_df": self.asset_df().float(),
            }
            if self.use_multi_horizon_4h_24h:
                raw_s_4h = self.scale_4h_net(feat_2h)
                raw_s_24h = self.scale_24h_net(feat_2h)
                out["log_s_4h"] = raw_s_4h.squeeze(-1).clamp(-0.95, 0.95).float()
                out["log_s_24h"] = raw_s_24h.squeeze(-1).clamp(-0.95, 0.95).float()

            if self.use_asym_tails_r4:
                mkt_in = torch.cat([ctx_summary.mean(dim=1), fut_clock.mean(dim=1), ctx_skip.mean(dim=1)], dim=-1)
                cp_out = self.crash_prob_net(mkt_in)  # [B, 2]
                p_crash = 0.04 + 0.36 * torch.sigmoid(cp_out[:, 0])  # [B] in (0.04, 0.40)
                beta_stress = 0.45 * torch.sigmoid(cp_out[:, 1])     # [B] in (0, 0.45)
                out["p_crash"] = p_crash
                out["beta_stress"] = beta_stress

                raw_skew = self.raw_group_skew_mu.float()
                raw_gamma = self.raw_group_stress_gamma.float()
                mu0_u, mu1_u, s0_r, s1_r = self._compute_tail_regime_params(p_crash, raw_skew, raw_gamma, B, A)
                out.update({
                    "mu0_unit": mu0_u,  # [B, A] in s_2h units
                    "mu1_unit": mu1_u,  # [B, A] in s_2h units
                    "s0_rel": s0_r,     # [B, A]
                    "s1_rel": s1_r,     # [B, A]
                })
            return out

    @staticmethod
    def _draw_lhs_normal(np_rng: np.random.Generator, S: int, ncols: int, center: bool = True) -> np.ndarray:
        """Full-S Latin Hypercube standard normal draws [S, ncols] with exact Uniform(0,1) strata."""
        if S <= 1:
            return np_rng.standard_normal((S, ncols)).astype(np.float32)
        perms = np.argsort(np_rng.random((S, ncols)), axis=0)
        u = np.clip((perms + np_rng.random((S, ncols))) / float(S), 1e-6, 1.0 - 1e-6)
        z = ndtri(u)
        if center:
            z = z - np.mean(z, axis=0, keepdims=True)
        return z.astype(np.float32)

    @torch.no_grad()
    def sample_totals_and_paths(
        self,
        params: dict[str, torch.Tensor],
        n_samples: int,
        seed: int,
        bridge_eta: torch.Tensor | None = None,
        sampling_mode: str = "mc",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample coherent multi-asset paths from predicted 2h distribution and per-step session profile."""
        if sampling_mode not in ("mc", "lhs_all", "lhs_antithetic"):
            raise ValueError(
                f"Unsupported sampling_mode={sampling_mode!r}; expected 'mc', 'lhs_all', or 'lhs_antithetic'"
            )

        log_s = params["log_s_2h"]
        device = log_s.device
        B = int(log_s.shape[0])
        S = int(n_samples)
        A = self.n_assets
        H = self.horizon_steps

        s_2h = torch.exp(log_s).float()           # [B, A]
        R_2h = params["R_2h"].float()             # [B, A, A]
        L_2h = params["L_2h"].float()             # [B, A, A]
        step_w = params["step_w"].float()         # [B, H, A]
        nu_lo = max(3.2, self.min_group_df)
        nu_mvt = max(nu_lo, min(18.0, float(params["asset_df"].mean().item())))

        # Deterministic, thread-safe local CPU sampling (zero global torch/numpy RNG mutation)
        np_rng = np.random.default_rng(int(seed))
        if sampling_mode == "mc":
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed))
            g_draw_np = np_rng.gamma(shape=nu_mvt / 2.0, scale=2.0 / nu_mvt, size=(S,)).astype(np.float32)
            g_draw = torch.from_numpy(g_draw_np).to(device=device, dtype=torch.float32)  # [S]
            z_tot = torch.randn((S, A), generator=gen, device="cpu", dtype=torch.float32).to(device)  # [S, A]
            u_reg = torch.rand((S,), generator=gen, device="cpu", dtype=torch.float32).to(device)     # [S]
            eta_cpu = (
                torch.randn((S, H, A), generator=gen, device="cpu", dtype=torch.float32)
                if bridge_eta is None
                else None
            )
        elif sampling_mode == "lhs_all":
            # Full-S LHS across all draws: maintains rank >= min(S-1, A) (e.g. rank 58 at S=64, A=58!)
            perm_g = np_rng.permutation(S)
            u_g = np.clip((perm_g + np_rng.random(S)) / float(S), 1e-6, 1.0 - 1e-6)
            g_draw_np = (gammaincinv(nu_mvt / 2.0, u_g) * (2.0 / nu_mvt)).astype(np.float32)
            g_draw = torch.from_numpy(g_draw_np).to(device=device, dtype=torch.float32)

            z_tot_np = self._draw_lhs_normal(np_rng, S, A, center=(S >= 2))
            z_tot = torch.from_numpy(z_tot_np).to(device=device, dtype=torch.float32)

            perm_r = np_rng.permutation(S)
            u_reg_np = ((perm_r + np_rng.random(S)) / float(S)).astype(np.float32)
            u_reg = torch.from_numpy(u_reg_np).to(device=device, dtype=torch.float32)

            if bridge_eta is None:
                eta_np = self._draw_lhs_normal(np_rng, S, H * A, center=(S >= 2)).reshape(S, H, A)
                eta_cpu = torch.from_numpy(eta_np)
            else:
                eta_cpu = None
        else:
            # sampling_mode == "lhs_antithetic": strictly require S >= 2*A and even S so rank stays full (A)
            if S < 2 * A or (S % 2 != 0):
                raise ValueError(
                    f"sampling_mode='lhs_antithetic' requires even S >= 2*A (got S={S}, A={A}); use 'lhs_all' instead"
                )
            half = S // 2
            perm_g = np_rng.permutation(half)
            u_g = np.clip((perm_g + np_rng.random(half)) / float(half), 1e-6, 1.0 - 1e-6)
            g_half = (gammaincinv(nu_mvt / 2.0, u_g) * (2.0 / nu_mvt)).astype(np.float32)
            g_draw = torch.from_numpy(np.concatenate([g_half, g_half], axis=0)).to(device=device, dtype=torch.float32)

            z_half = self._draw_lhs_normal(np_rng, half, A, center=False)
            z_tot = torch.from_numpy(np.concatenate([z_half, -z_half], axis=0)).to(device=device, dtype=torch.float32)

            perm_r = np_rng.permutation(S)
            u_reg_np = ((perm_r + np_rng.random(S)) / float(S)).astype(np.float32)
            u_reg = torch.from_numpy(u_reg_np).to(device=device, dtype=torch.float32)

            if bridge_eta is None:
                eta_half = self._draw_lhs_normal(np_rng, half, H * A, center=False).reshape(half, H, A)
                eta_cpu = torch.from_numpy(np.concatenate([eta_half, -eta_half], axis=0))
            else:
                eta_cpu = None

        t_scale = torch.sqrt(((nu_mvt - 2.0) / nu_mvt) / g_draw.clamp_min(1e-4))[None, :, None]  # [1, S, 1]
        z_tot_b = z_tot.unsqueeze(0).expand(B, S, A)  # [B, S, A]

        if self.use_asym_tails_r4:
            p_b = params["p_crash"].float()[:, None]              # [B, 1]
            beta_b = params["beta_stress"].float()[:, None, None]  # [B, 1, 1]
            is_stress = (u_reg.unsqueeze(0) < p_b).unsqueeze(-1)  # [B, S, 1]
            mu0 = (params["mu0_unit"].float() * s_2h)[:, None, :]   # [B, 1, A]
            mu1 = -(params["mu1_unit"].float() * s_2h)[:, None, :]  # [B, 1, A]
            s0 = (params["s0_rel"].float() * s_2h)[:, None, :]      # [B, 1, A]
            s1 = (params["s1_rel"].float() * s_2h)[:, None, :]      # [B, 1, A]

            eye_a = torch.eye(A, device=device, dtype=torch.float32).unsqueeze(0)
            R_stress = 0.99 * ((1.0 - beta_b) * R_2h + beta_b * torch.ones_like(R_2h)) + 0.01 * eye_a
            L_stress = torch.linalg.cholesky(R_stress)            # [B, A, A]

            corr0 = torch.bmm(z_tot_b, L_2h.transpose(-1, -2)) * t_scale      # [B, S, A]
            corr1 = torch.bmm(z_tot_b, L_stress.transpose(-1, -2)) * t_scale  # [B, S, A]
            r2h = torch.where(is_stress, mu1 + s1 * corr1, mu0 + s0 * corr0)  # [B, S, A], exact E[r2h] == 0
            bridge_scale = torch.where(is_stress, s1, s0) * t_scale           # [B, S, A]
        else:
            corr0 = torch.bmm(z_tot_b, L_2h.transpose(-1, -2)) * t_scale      # [B, S, A]
            r2h = s_2h[:, None, :] * corr0                                    # [B, S, A]
            bridge_scale = s_2h[:, None, :] * t_scale                         # [B, S, A]

        S_2h = r2h * math.sqrt(float(H))  # [B, S, A] exact 2h cumulative return in origin-lv units!

        # Bridge increments eta [B, S, H, A] correlated by L_2h (so 5m/15m/1h steps carry cross-asset correlation too!)
        if bridge_eta is None:
            assert eta_cpu is not None
            eta_raw = eta_cpu.to(device).reshape(S * H, A).unsqueeze(0).expand(B, S * H, A)
            eta = torch.bmm(eta_raw, L_2h.transpose(-1, -2)).reshape(B, S, H, A)
        else:
            eta_f = bridge_eta.float()
            if eta_f.ndim == 3:
                eta = eta_f.unsqueeze(0).expand(B, -1, -1, -1)
            elif eta_f.ndim == 4:
                eta = eta_f
            else:
                raise ValueError(f"Expected 3D [S, H, A] or 4D [B, S, H, A] bridge_eta, got {tuple(eta_f.shape)}")

        # Variance-preserving weighted Brownian bridge (exact sum == S_2h, exact VR == 1.0 across calm & stress draws!)
        w = step_w[:, None, :, :]                                   # [B, 1, H, A]
        w2 = w * w                                                  # [B, 1, H, A], sum_h w2 == H
        w_sum_eta = (w * eta).sum(dim=2, keepdim=True) / float(H)   # [B, S, 1, A]
        eta_zero_sum = eta - w * w_sum_eta                          # satisfies sum_h(w_h * eta_zero_sum_h) == 0
        paths = (w2 / float(H)) * S_2h[:, :, None, :] + bridge_scale[:, :, None, :] * w * eta_zero_sum

        if B == 1:
            return paths[0], S_2h[0]
        if S == 1:
            return paths[:, 0], S_2h[:, 0]
        return paths, S_2h
