"""Standalone SafeTensors + config.json loader and high-level 58-asset simulation interface.

Supports both:
  - `cohorra.world_open/2` (`Cohorra-World-v2-Open`, 4-seed ensemble with 15m/1h/2h/4h/24h cones)
  - `cohorra.world_open/1` (legacy `Cohorra-World-15M-Open` v1.0.0 single-checkpoint release)
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import inspect
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file
from scipy import stats as sp_stats

from .calendar import compute_session_clock
from .calibration import GroupVarianceCalibration
from .har_anchor import predict_har_mult_single
from .model import MarketWorldModel
from .public_hl import LiveContext, build_synthetic_context, fetch_hyperliquid_context

_PARKINSON_DENOM = math.sqrt(4.0 * math.log(2.0))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _verify_checksums(weights_dir: Path) -> None:
    sums_path = weights_dir / "SHA256SUMS.txt"
    if not sums_path.exists():
        return
    for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        expected, fname = parts[0].lower(), parts[-1]
        fpath = weights_dir / fname
        if fpath.exists():
            actual = _sha256_file(fpath).lower()
            if actual != expected:
                raise ValueError(
                    f"SHA-256 mismatch for {fpath.name}: expected {expected[:16]}..., got {actual[:16]}..."
                )


@dataclass
class OpenModelBundle:
    """Loaded `Cohorra-World` open-weight model bundle (v2 4-seed ensemble or v1 single model)."""

    model: MarketWorldModel
    config: dict[str, Any]
    norm_mean: np.ndarray                          # [58, 17] float32
    norm_std: np.ndarray                           # [58, 17] float32
    variance_calibration: GroupVarianceCalibration | None
    device: torch.device
    models: list[MarketWorldModel] = field(default_factory=list)
    low_obs_mask: np.ndarray | None = None         # [58, 17] bool
    seasonality: dict[str, Any] | None = None
    har_anchor: dict[str, Any] | None = None
    public_slot_indices: list[int] | None = None
    model_input_dim: int = 17

    def __post_init__(self) -> None:
        if not self.models:
            self.models = [self.model]

    @property
    def is_v2(self) -> bool:
        return str(self.config.get("schema", "")).endswith("/2")

    @property
    def fut_clock_dim(self) -> int:
        return int(self.config.get("architecture", {}).get("fut_clock_dim", 6))

    @property
    def assets(self) -> list[dict[str, str]]:
        return list(self.config["assets"])

    @property
    def corr_chol(self) -> np.ndarray:
        return self.model.corr_chol.detach().cpu().numpy().astype(np.float32)

    def resolve_asset(self, name: str) -> int:
        key = name.strip().upper()
        for i, a in enumerate(self.config["assets"]):
            if a["label"].upper() == key or a["symbol"].upper() == key:
                return i
        raise KeyError(f"Unknown asset '{name}'")

    def fetch_live_context(self, **kwargs: Any) -> LiveContext:
        """Fetch live public Hyperliquid `/info` context configured for this bundle."""
        return fetch_hyperliquid_context(
            self.assets,
            self.norm_mean,
            self.norm_std,
            self.corr_chol,
            seasonality=self.seasonality,
            low_obs_mask=self.low_obs_mask,
            fut_clock_dim=self.fut_clock_dim,
            **kwargs,
        )

    def build_synthetic_context(self, *, seed: int = 0, **kwargs: Any) -> LiveContext:
        """Build a deterministic offline synthetic context configured for this bundle."""
        return build_synthetic_context(
            len(self.assets),
            self.norm_mean,
            self.norm_std,
            self.corr_chol,
            seed=seed,
            assets=self.assets,
            seasonality=self.seasonality,
            low_obs_mask=self.low_obs_mask,
            fut_clock_dim=self.fut_clock_dim,
            **kwargs,
        )

    def _prepare_v2_inputs(
        self, context: LiveContext, fut_len: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cv_in = context.ctx_val
        cm_in = context.ctx_mask
        if cv_in.shape[-1] == 17 and self.model_input_dim > 17 and self.public_slot_indices is not None:
            t_ctx, n_assets, _ = cv_in.shape
            cv_pad = np.zeros((t_ctx, n_assets, self.model_input_dim), dtype=np.float32)
            cm_pad = np.zeros((t_ctx, n_assets, self.model_input_dim), dtype=np.float32)
            for j, slot in enumerate(self.public_slot_indices):
                cv_pad[:, :, slot] = cv_in[:, :, j]
                cm_pad[:, :, slot] = cm_in[:, :, j]
            cv_use, cm_use = cv_pad, cm_pad
        else:
            cv_use, cm_use = cv_in, cm_in

        fc_use = context.fut_clock
        if fc_use.shape[-1] != self.fut_clock_dim and self.fut_clock_dim == 8:
            step_ns = 300 * 1_000_000_000
            fut_ts_ns = int(context.origin_ts_ns) + np.arange(fut_len, dtype=np.int64) * step_ns
            fc_use = compute_session_clock(
                fut_ts_ns, cme_sunday_open=True, include_macro=True, include_boundary_30m=True
            )

        lv0 = np.maximum(context.local_vol_t0.astype(np.float64), 1e-6)
        if (
            self.har_anchor is not None
            and context.raw_ret_5m is not None
            and context.obs_mask_ret is not None
            and context.origin_clock_row is not None
        ):
            hm = predict_har_mult_single(
                self.har_anchor,
                context.raw_ret_5m,
                context.obs_mask_ret,
                lv0,
                context.origin_clock_row,
                fc_use,
                self.assets,
                origin_ts_ns=int(context.origin_ts_ns),
            )
            lv0 = np.maximum(lv0 * hm, 1e-6)
        return cv_use, cm_use, fc_use, lv0

    @torch.no_grad()
    def simulate(
        self,
        context: LiveContext,
        *,
        n_samples: int | None = None,
        n_ode_steps: int | None = None,
        seed: int | None = 42,
        sampling_mode: str | None = None,
        apply_calibration: bool = True,
        portfolio: dict[str, float] | None = None,
        use_bf16: bool | None = None,
    ) -> dict[str, Any]:
        """Run joint 58-asset forecast from a `LiveContext`.

        For v2 (`cohorra.world_open/2`), runs the 4-seed ensemble with stratified sampling
        to produce `15m/1h/2h` trajectory cones (`q05/q10/q50/q90/q95`), analytical `4h/24h`
        Student-t cones, 58x58 simulated 2h correlation matrix, and optional portfolio VaR90/CVaR90.
        """
        t0_wall = time.time()
        defaults = self.config.get("sampling_defaults", {})
        s_n = int(n_samples if n_samples is not None else defaults.get("n_samples", 256 if self.is_v2 else 48))
        steps = int(n_ode_steps if n_ode_steps is not None else defaults.get("n_ode_steps", 32))
        cfg_scale = float(defaults.get("cfg_scale", 1.0))
        noise_scale = float(defaults.get("noise_scale", 1.0))
        s_mode = str(sampling_mode if sampling_mode is not None else defaults.get("sampling_mode", "lhs_all" if self.is_v2 else "mc"))
        fut_len = int(self.config.get("architecture", {}).get("horizon_steps", 24))

        assets = self.assets
        w_vec = np.zeros(len(assets), dtype=np.float64)
        cleaned_port: dict[str, float] = {}
        if portfolio:
            for k, v in portfolio.items():
                wf = float(v)
                if not math.isfinite(wf):
                    raise ValueError(f"Non-finite portfolio weight for '{k}': {v}")
                ai = self.resolve_asset(str(k))
                if abs(wf) > 0:
                    w_vec[ai] = wf
                    cleaned_port[assets[ai]["label"]] = wf

        auto_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_on = auto_bf16 if use_bf16 is None else bool(use_bf16 and self.device.type == "cuda")
        ctx_amp = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if amp_on
            else contextlib.nullcontext()
        )

        if self.is_v2:
            cv_use, cm_use, fc_use, lv0 = self._prepare_v2_inputs(context, fut_len)
            cv = torch.from_numpy(cv_use).unsqueeze(0).to(device=self.device, dtype=torch.float32)
            cm = torch.from_numpy(cm_use).unsqueeze(0).to(device=self.device, dtype=torch.float32)
            chol_t = torch.from_numpy(context.rolling_chol).to(device=self.device, dtype=torch.float32)
            fc_t = torch.from_numpy(fc_use).unsqueeze(0).to(device=self.device, dtype=torch.float32)

            n_ens = len(self.models)
            per_seed = [s_n // n_ens + (1 if i < (s_n % n_ens) else 0) for i in range(n_ens)]
            parts: list[np.ndarray] = []
            mh_s4_list: list[np.ndarray] = []
            mh_s24_list: list[np.ndarray] = []
            mh_nu_list: list[np.ndarray] = []

            for ki, mdl in enumerate(self.models):
                k_samples = per_seed[ki]
                if k_samples <= 0:
                    continue
                k_seed = (int(seed) + ki * 1009) if seed is not None else None
                with ctx_amp:
                    samp = mdl.sample_trajectories(
                        cv,
                        cm,
                        n_samples=k_samples,
                        n_steps=steps,
                        seed=k_seed,
                        cfg_scale=cfg_scale,
                        noise_scale=noise_scale,
                        corr_chol=chol_t,
                        fut_clock=fc_t,
                        ch0_only=True,
                        sampling_mode=s_mode,
                    )
                    if getattr(mdl, "use_multi_horizon_4h_24h", False) and getattr(mdl, "factored_head", None) is not None:
                        ctx_s = mdl.encode_context(cv, cm)
                        ctx_sk = mdl._extract_scale_skip_feats(cv, cm)
                        fp = mdl.factored_head.predict_params(ctx_s, fc_t, ctx_sk, chol_t)
                        mh_s4_list.append(np.exp(fp["log_s_4h"][0].float().cpu().numpy()) * lv0 * math.sqrt(48.0))
                        mh_s24_list.append(np.exp(fp["log_s_24h"][0].float().cpu().numpy()) * lv0 * math.sqrt(288.0))
                        mh_nu_list.append(fp["asset_df"].float().cpu().numpy())
                parts.append(samp.float().cpu().numpy()[:, :, :, 0].astype(np.float64) * lv0[None, None, :])

            step_rets = np.concatenate(parts, axis=0)
            cum_rets = np.cumsum(step_rets, axis=1)  # [S, 24, 58]
            cal_applied = False

            qs = [0.05, 0.10, 0.50, 0.90, 0.95]
            q_names = ("q05", "q10", "q50", "q90", "q95")
            cones_by_h: dict[str, dict[str, np.ndarray]] = {}
            for hn, step_i in (("15m", 2), ("1h", 11), ("2h", fut_len - 1)):
                q_arr = np.quantile(cum_rets[:, step_i, :], qs, axis=0)
                cones_by_h[hn] = {qn: q_arr[qi] for qi, qn in enumerate(q_names)}

            if mh_s4_list and mh_s24_list and mh_nu_list:
                s4_ens = np.sqrt(np.mean(np.square(np.stack(mh_s4_list, axis=0)), axis=0))
                s24_ens = np.sqrt(np.mean(np.square(np.stack(mh_s24_list, axis=0)), axis=0))
                nu_ens = np.mean(np.stack(mh_nu_list, axis=0), axis=0)
                scale_u = np.sqrt(np.maximum(nu_ens - 2.0, 0.5) / np.maximum(nu_ens, 2.5))
                for hn, s_arr in (("4h", s4_ens), ("24h", s24_ens)):
                    q_rows = []
                    for qv in qs:
                        z_q = np.array([float(sp_stats.t.ppf(qv, df=max(float(df_i), 2.5))) for df_i in nu_ens])
                        q_rows.append(z_q * scale_u * s_arr)
                    q_mat = np.stack(q_rows, axis=0)
                    cones_by_h[hn] = {qn: q_mat[qi] for qi, qn in enumerate(q_names)}

            per_asset: dict[str, dict[str, Any]] = {}
            for ai, a in enumerate(assets):
                lbl = a["label"]
                sc = cum_rets[:, :, ai]
                end_pct = np.expm1(sc[:, -1]) * 100.0
                h1_pct = np.expm1(sc[:, fut_len // 2 - 1]) * 100.0
                q10, q50, q90 = np.quantile(end_pct, [0.10, 0.50, 0.90])
                close_val = float(context.close_t0[ai])
                per_asset[lbl] = {
                    "symbol": a["symbol"],
                    "group": a["group"],
                    "close_t0": round(close_val, 6) if math.isfinite(close_val) else None,
                    "local_vol_5m_bp": round(float(lv0[ai] * 10000.0), 2),
                    "ret_1h_q50_pct": round(float(np.median(h1_pct)), 3),
                    "ret_2h_q10_pct": round(float(q10), 3),
                    "ret_2h_q50_pct": round(float(q50), 3),
                    "ret_2h_q90_pct": round(float(q90), 3),
                    "pred_5m_vol_bp": round(float(np.std(step_rets[:, :, ai]) * 10000.0), 2),
                    "cones_bp": {
                        hn: {qn: round(float(cones_by_h[hn][qn][ai]) * 10000.0, 1) for qn in q_names}
                        for hn in cones_by_h
                    },
                }
        else:
            cv = torch.from_numpy(context.ctx_val).unsqueeze(0).to(device=self.device, dtype=torch.float32)
            cm = torch.from_numpy(context.ctx_mask).unsqueeze(0).to(device=self.device, dtype=torch.float32)
            chol_t = torch.from_numpy(context.rolling_chol).to(device=self.device, dtype=torch.float32)
            fc_t = torch.from_numpy(context.fut_clock).unsqueeze(0).to(device=self.device, dtype=torch.float32)
            with ctx_amp:
                raw_traj = self.model.sample_trajectories(
                    cv,
                    cm,
                    n_samples=s_n,
                    n_steps=steps,
                    seed=seed,
                    cfg_scale=cfg_scale,
                    noise_scale=noise_scale,
                    corr_chol=chol_t,
                    fut_clock=fc_t,
                )
            traj_np = raw_traj.float().cpu().numpy()
            lv0 = np.maximum(context.local_vol_t0.astype(np.float64), 1e-6)
            step_rets = traj_np[:, :, :, 0].astype(np.float64) * lv0[None, None, :]
            cal_applied = bool(apply_calibration and self.variance_calibration is not None)
            if cal_applied and self.variance_calibration is not None:
                step_rets = self.variance_calibration.apply(step_rets, assets)
            cum_rets = np.cumsum(step_rets, axis=1)

            lf = cum_rets.shape[1]
            per_asset = {}
            for ai, a in enumerate(assets):
                lbl = a["label"]
                sc = cum_rets[:, :, ai]
                end_pct = np.expm1(sc[:, -1]) * 100.0
                h1_pct = np.expm1(sc[:, lf // 2 - 1]) * 100.0
                q10, q50, q90 = np.quantile(end_pct, [0.10, 0.50, 0.90])
                vol_raw = (traj_np[:, :, ai, 1] * float(self.norm_std[ai, 1]) + float(self.norm_mean[ai, 1])) / _PARKINSON_DENOM
                pred_5m_vol_bp = round(float(np.median(np.maximum(vol_raw, 0.0)) * 10000.0), 2)
                close_val = float(context.close_t0[ai])
                per_asset[lbl] = {
                    "symbol": a["symbol"],
                    "group": a["group"],
                    "close_t0": round(close_val, 6) if math.isfinite(close_val) else None,
                    "local_vol_5m_bp": round(float(lv0[ai] * 10000.0), 2),
                    "ret_1h_q50_pct": round(float(np.median(h1_pct)), 3),
                    "ret_2h_q10_pct": round(float(q10), 3),
                    "ret_2h_q50_pct": round(float(q50), 3),
                    "ret_2h_q90_pct": round(float(q90), 3),
                    "pred_5m_vol_bp": pred_5m_vol_bp,
                }

        portfolio_out: dict[str, Any] | None = None
        gross = float(np.sum(np.abs(w_vec)))
        if gross > 0.0:
            pnl_pct = np.expm1(cum_rets[:, -1, :]) @ w_vec * 100.0
            q10_p = float(np.quantile(pnl_pct, 0.10))
            tail = pnl_pct[pnl_pct <= q10_p]
            var90 = -q10_p
            cvar90 = float(-np.mean(tail)) if len(tail) > 0 else var90
            portfolio_out = {
                "weights": cleaned_port,
                "gross_exposure": round(gross, 4),
                "net_exposure": round(float(np.sum(w_vec)), 4),
                "median_2h_pct": round(float(np.median(pnl_pct)), 3),
                "q10_2h_pct": round(q10_p, 3),
                "q90_2h_pct": round(float(np.quantile(pnl_pct, 0.90)), 3),
                "var90_2h_pct": round(var90, 3),
                "cvar90_2h_pct": round(cvar90, 3),
                "prob_loss_pct": round(float(np.mean(pnl_pct < 0.0) * 100.0), 1),
            }

        cmat = np.corrcoef(cum_rets[:, -1, :].T)
        cmat = np.where(np.isfinite(cmat), np.round(cmat, 4), 0.0)

        return {
            "model_name": self.config.get("model_name", "Cohorra-World-v2-Open"),
            "version": self.config.get("version", "2.0.0"),
            "origin_ts_utc": context.origin_ts_utc,
            "source": context.source,
            "assets_observed": context.assets_observed,
            "device": str(self.device),
            "n_ensemble_seeds": len(self.models),
            "n_samples": s_n,
            "n_ode_steps": steps,
            "sampling_mode": s_mode,
            "calibration_applied": cal_applied,
            "elapsed_ms": round((time.time() - t0_wall) * 1000.0, 1),
            "assets": per_asset,
            "portfolio": portfolio_out,
            "corr_matrix_2h": cmat,
            "cum_log_returns": cum_rets,
        }


def load_open_model(
    weights_dir: str | Path,
    device: str | torch.device = "auto",
    *,
    verify_sha256: bool = True,
) -> OpenModelBundle:
    """Load `Cohorra-World-v2-Open` (4-seed SafeTensors) or legacy `v1` (`model.safetensors`).

    Zero pickle execution (`safetensors` only). Supports CPU, CUDA, and Apple Silicon MPS.
    """
    wdir = Path(weights_dir)
    cfg_path = wdir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing {cfg_path}")

    if verify_sha256:
        _verify_checksums(wdir)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dev = _resolve_device(device)
    arch = cfg["architecture"]
    schema = str(cfg.get("schema", "cohorra.world_open/1"))

    if schema == "cohorra.world_open/2":
        ens_files = list(cfg["ensemble_files"])
        if not ens_files:
            raise ValueError("config.json has empty ensemble_files")
        for fn in ens_files:
            if not (wdir / fn).exists():
                raise FileNotFoundError(
                    f"Missing {wdir / fn}. Download all v2.0.0 SafeTensors weights from the release."
                )

        valid_init_keys = set(inspect.signature(MarketWorldModel.__init__).parameters) - {"self"}
        model_kwargs = {
            k: v
            for k, v in arch.items()
            if k in valid_init_keys
        }
        models: list[MarketWorldModel] = []
        norm_mean: np.ndarray | None = None
        norm_std: np.ndarray | None = None
        low_obs_mask: np.ndarray | None = None

        for fn in ens_files:
            tensors = load_file(str(wdir / fn), device="cpu")
            nm = tensors.pop("norm_mean").numpy().astype(np.float32)
            ns = tensors.pop("norm_std").numpy().astype(np.float32)
            lom = tensors.pop("low_obs_mask").numpy().astype(bool) if "low_obs_mask" in tensors else None
            if norm_mean is None:
                norm_mean, norm_std, low_obs_mask = nm, ns, lom
            gids = tensors["asset_group_ids"].tolist()
            corr_chol = tensors["corr_chol"]
            mdl = MarketWorldModel(
                asset_group_ids=gids,
                corr_chol=corr_chol,
                **model_kwargs,
            )
            mdl.load_state_dict(tensors, strict=True)
            mdl.to(dev).eval()
            models.append(mdl)

        seasonality = copy.deepcopy(cfg.get("seasonality"))
        har_anchor = copy.deepcopy(cfg.get("har_anchor"))
        if har_anchor is not None and seasonality is not None:
            har_anchor["seasonality"] = seasonality
        ch_cfg = cfg["channels"]
        return OpenModelBundle(
            model=models[0],
            models=models,
            config=cfg,
            norm_mean=norm_mean,
            norm_std=norm_std,
            variance_calibration=None,
            device=dev,
            low_obs_mask=low_obs_mask,
            seasonality=seasonality,
            har_anchor=har_anchor,
            public_slot_indices=list(ch_cfg["public_slot_indices"]),
            model_input_dim=int(ch_cfg["model_input_dim"]),
        )

    # Legacy v1.0.0 single-checkpoint loader (`cohorra.world_open/1`)
    sf_path = wdir / "model.safetensors"
    if not sf_path.exists():
        raise FileNotFoundError(
            f"Missing {sf_path}. Download model.safetensors + config.json from the release."
        )
    tensors = load_file(str(sf_path), device="cpu")
    norm_mean = tensors.pop("norm_mean").numpy().astype(np.float32)
    norm_std = tensors.pop("norm_std").numpy().astype(np.float32)
    gids = tensors["asset_group_ids"].tolist()
    corr_chol = tensors["corr_chol"]

    model = MarketWorldModel(
        n_assets=int(arch["n_assets"]),
        n_groups=int(arch["n_groups"]),
        c_total=int(arch["c_total"]),
        c_target=int(arch["c_target"]),
        horizon_steps=int(arch["horizon_steps"]),
        asset_group_ids=gids,
        corr_chol=corr_chol,
        d_model=int(arch["d_model"]),
        n_heads=int(arch["n_heads"]),
        enc_layers=int(arch["enc_layers"]),
        dec_layers=int(arch["dec_layers"]),
        mlp_ratio=float(arch["mlp_ratio"]),
        dropout=float(arch["dropout"]),
        prior_df=float(arch["prior_df"]),
        use_cross_attn=bool(arch["use_cross_attn"]),
        use_fut_clock=bool(arch["use_fut_clock"]),
        fut_clock_dim=int(arch["fut_clock_dim"]),
        use_cond_shock=bool(arch.get("use_cond_shock", False)),
    )
    model.load_state_dict(tensors, strict=True)
    model.to(dev).eval()

    cal = GroupVarianceCalibration.from_config(cfg)
    return OpenModelBundle(
        model=model,
        models=[model],
        config=cfg,
        norm_mean=norm_mean,
        norm_std=norm_std,
        variance_calibration=cal,
        device=dev,
        model_input_dim=int(arch["c_total"]),
    )
