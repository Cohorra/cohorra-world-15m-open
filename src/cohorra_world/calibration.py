"""Output-space 2h path-total group variance calibration and optional 2h mean-zeroing.

Decomposes each sampled 5-minute log-return path r[s, t, a] into:
  1. Zero-sum intraday shape:  r_shape[s, t, a] = r[s, t, a] - T[s, a] / L_f
  2. Across-sample mean total: M[a]             = mean_s(T[s, a])
  3. Deviation of total:       D[s, a]          = T[s, a] - M[a]

Scales only the deviation of the 2-hour path total by one validation-fitted
scalar alpha_{g(a)} per asset group:
  r_cal[s, t, a] = r_shape[s, t, a] + ((0 if zero_mean_2h else M[a]) + alpha_{g(a)} * D[s, a]) / L_f

Properties:
  - Preserves zero-sum intraday path shape exactly.
  - Preserves cross-asset correlation matrix of 2h totals exactly (positive per-asset scaling).
  - Leaves auxiliary target channels (Parkinson volatility, log USD volume) untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_GROUP_VARIANCE_SCALES: dict[str, float] = {
    "crypto_alt": 1.15,
    "crypto_major": 1.15,
    "hip3_commodity": 0.85,
    "hip3_equity": 1.05,
    "hip3_index": 0.95,
}


@dataclass(frozen=True)
class GroupVarianceCalibration:
    group_scales: dict[str, float]
    zero_mean_2h: bool = True

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GroupVarianceCalibration":
        cal = config.get("variance_calibration") or config.get("u6_calibration") or {}
        raw_scales = cal.get("group_scales") or DEFAULT_GROUP_VARIANCE_SCALES
        scales = {str(k): float(v) for k, v in raw_scales.items()}
        return cls(
            group_scales=scales,
            zero_mean_2h=bool(cal.get("zero_mean_2h", True)),
        )

    def apply(self, sim_step_rets: np.ndarray, assets: list[dict[str, str]]) -> np.ndarray:
        return apply_output_total_calibration(
            sim_step_rets,
            assets=assets,
            group_scales=self.group_scales,
            zero_mean_2h=self.zero_mean_2h,
        )


def apply_output_total_calibration(
    sim_step_rets: np.ndarray,
    assets: list[dict[str, str]],
    group_scales: dict[str, float],
    zero_mean_2h: bool = True,
) -> np.ndarray:
    """Apply group-level total-deviation scaling and optional 2h mean-zeroing to sampled 5m step returns.

    Accepts either:
      - [S, L_f, A] (single forecast origin)
      - [W, S, L_f, A] (multi-window evaluation batch)
    Returns calibrated step returns with identical shape and dtype.
    """
    arr = np.asarray(sim_step_rets, dtype=np.float64)
    alphas = np.array([float(group_scales.get(a["group"], 1.0)) for a in assets], dtype=np.float64)

    if arr.ndim == 3:
        _, lf, a_n = arr.shape
        if a_n != len(alphas):
            raise ValueError(f"Asset count mismatch: array has {a_n}, assets has {len(alphas)}")
        totals = np.sum(arr, axis=1)  # [S, A]
        mean_tot = np.mean(totals, axis=0, keepdims=True)  # [1, A]
        dev = totals - mean_tot  # [S, A]
        new_tot = (0.0 if zero_mean_2h else mean_tot) + dev * alphas[None, :]
        delta_per_step = (new_tot - totals) / float(lf)
        out = arr + delta_per_step[:, None, :]
        return out.astype(sim_step_rets.dtype, copy=False)

    if arr.ndim == 4:
        _, _, lf, a_n = arr.shape
        if a_n != len(alphas):
            raise ValueError(f"Asset count mismatch: array has {a_n}, assets has {len(alphas)}")
        totals = np.sum(arr, axis=2)  # [W, S, A]
        mean_tot = np.mean(totals, axis=1, keepdims=True)  # [W, 1, A]
        dev = totals - mean_tot  # [W, S, A]
        new_tot = (0.0 if zero_mean_2h else mean_tot) + dev * alphas[None, None, :]
        delta_per_step = (new_tot - totals) / float(lf)
        out = arr + delta_per_step[:, :, None, :]
        return out.astype(sim_step_rets.dtype, copy=False)

    raise ValueError(f"Expected 3D [S, Lf, A] or 4D [W, S, Lf, A] array, got shape {arr.shape}")
