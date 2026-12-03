"""Standalone SafeTensors + config.json loader and high-level 58-asset simulation interface."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from .calibration import GroupVarianceCalibration
from .model import MarketWorldModel
from .public_hl import LiveContext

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
    """Loaded `Cohorra-World-15M-Open` model + train normalization stats + group variance calibration."""

    model: MarketWorldModel
    config: dict[str, Any]
    norm_mean: np.ndarray        # [58, 17] float32
    norm_std: np.ndarray         # [58, 17] float32
    variance_calibration: GroupVarianceCalibration
    device: torch.device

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

    @torch.no_grad()
    def simulate(
        self,
        context: LiveContext,
        *,
        n_samples: int | None = None,
        n_ode_steps: int | None = None,
        seed: int | None = 42,
        apply_calibration: bool = True,
        portfolio: dict[str, float] | None = None,
        use_bf16: bool | None = None,
    ) -> dict[str, Any]:
        """Run joint 58-asset 2-hour simulation from a `LiveContext`.

        Returns per-asset quantile fans (q10/q50/q90), 58x58 simulated 2h return correlation
        matrix, raw calibrated cumulative return samples `[S, 24, 58]`, and optional portfolio
        VaR90 / CVaR90 metrics.
        """
        t0_wall = time.time()
        defaults = self.config.get("sampling_defaults", {})
        s_n = int(n_samples if n_samples is not None else defaults.get("n_samples", 48))
        steps = int(n_ode_steps if n_ode_steps is not None else defaults.get("n_ode_steps", 32))
        cfg_scale = float(defaults.get("cfg_scale", 1.0))
        noise_scale = float(defaults.get("noise_scale", 1.0))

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

        cv = torch.from_numpy(context.ctx_val).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        cm = torch.from_numpy(context.ctx_mask).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        chol_t = torch.from_numpy(context.rolling_chol).to(device=self.device, dtype=torch.float32)
        fc_t = torch.from_numpy(context.fut_clock).unsqueeze(0).to(device=self.device, dtype=torch.float32)

        auto_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_on = auto_bf16 if use_bf16 is None else bool(use_bf16 and self.device.type == "cuda")

        ctx_amp = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if amp_on
            else contextlib.nullcontext()
        )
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

        traj_np = raw_traj.float().cpu().numpy()  # [S, 24, 58, 3]
        lv0 = np.maximum(context.local_vol_t0.astype(np.float64), 1e-6)
        step_rets = traj_np[:, :, :, 0].astype(np.float64) * lv0[None, None, :]
        if apply_calibration:
            step_rets = self.variance_calibration.apply(step_rets, assets)
        cum_rets = np.cumsum(step_rets, axis=1)  # [S, 24, 58]

        lf = cum_rets.shape[1]
        per_asset: dict[str, dict[str, Any]] = {}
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
            "model_name": self.config.get("model_name", "Cohorra-World-15M-Open"),
            "version": self.config.get("version", "1.0.0"),
            "origin_ts_utc": context.origin_ts_utc,
            "source": context.source,
            "assets_observed": context.assets_observed,
            "device": str(self.device),
            "n_samples": s_n,
            "n_ode_steps": steps,
            "calibration_applied": bool(apply_calibration),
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
    """Load `Cohorra-World-15M-Open` cleanly from `model.safetensors` + `config.json`.

    Zero pickle execution (`safetensors` only). Supports CPU, CUDA, and Apple Silicon MPS.
    """
    wdir = Path(weights_dir)
    sf_path = wdir / "model.safetensors"
    cfg_path = wdir / "config.json"
    if not sf_path.exists():
        raise FileNotFoundError(
            f"Missing {sf_path}. Download model.safetensors + config.json from the v1.0.0 release."
        )
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing {cfg_path}")

    if verify_sha256:
        _verify_checksums(wdir)

    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    arch = config["architecture"]
    assets = config["assets"]
    groups = config.get("groups") or sorted({a["group"] for a in assets})
    gids = [groups.index(a["group"]) for a in assets]

    tensors = load_file(str(sf_path), device="cpu")
    norm_mean = tensors.pop("norm_mean").float().numpy()
    norm_std = tensors.pop("norm_std").float().numpy()

    model = MarketWorldModel(
        n_assets=int(arch["n_assets"]),
        n_groups=int(arch["n_groups"]),
        c_total=int(arch["c_total"]),
        c_target=int(arch["c_target"]),
        horizon_steps=int(arch["horizon_steps"]),
        asset_group_ids=gids,
        d_model=int(arch["d_model"]),
        n_heads=int(arch["n_heads"]),
        enc_layers=int(arch["enc_layers"]),
        dec_layers=int(arch["dec_layers"]),
        mlp_ratio=float(arch["mlp_ratio"]),
        dropout=float(arch.get("dropout", 0.14)),
        prior_df=float(arch.get("prior_df", 0.0)),
        use_fut_clock=bool(arch.get("use_fut_clock", True)),
        fut_clock_dim=int(arch.get("fut_clock_dim", 6)),
    )
    missing, unexpected = model.load_state_dict(tensors, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing}, unexpected={unexpected}")

    dev = _resolve_device(device)
    model = model.to(dev).eval()
    variance_cal = GroupVarianceCalibration.from_config(config)

    return OpenModelBundle(
        model=model,
        config=config,
        norm_mean=norm_mean,
        norm_std=norm_std,
        variance_calibration=variance_cal,
        device=dev,
    )
