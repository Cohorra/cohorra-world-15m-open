"""Public Hyperliquid /info API fetcher & 17-channel feature builder for Cohorra-World-15M-Open.

Fetches strictly public market data from https://api.hyperliquid.xyz/info:
  - candleSnapshot (5m up to 15 days + 1m up to 30 hours)
  - fundingHistory (hourly fundingRate + premium up to 8 days)
  - metaAndAssetCtxs (default crypto dex + dex="xyz" HIP-3 equities/indices/commodities)

Historical Open Interest nuance:
  Hyperliquid's public /info endpoint exposes live instantaneous openInterest via
  metaAndAssetCtxs, not historical OI candles. Unless the caller supplies optional
  `oi_history`, historical `log_oi_usd` bars (< t0-1) and `oi_delta_1h` are honestly
  masked with `obs_mask = 0`.
"""
from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np

from .calendar import compute_session_clock
from .seasonality import compute_activity_ewma_local_vol_shifted

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"

PUBLIC_CHANNELS_17: list[str] = [
    "log_ret_5m",
    "parkinson_vol_5m",
    "log_vol_usd",
    "funding_bp_8h",
    "log_rv_1m_5m",
    "basis_bp",
    "log_oi_usd",
    "oi_delta_1h",
    "ret_1h",
    "ret_24h",
    "local_vol_log",
    "is_us_cash",
    "is_weekend",
    "tod_sin",
    "tod_cos",
    "dow_sin",
    "dow_cos",
]

BOUNDED_CHANNELS_6: frozenset[str] = frozenset({
    "is_us_cash", "is_weekend", "tod_sin", "tod_cos", "dow_sin", "dow_cos",
})
CAUSAL_ROLLING_CHANNELS: frozenset[str] = frozenset({
    "funding_bp_8h", "basis_bp", "log_oi_usd",
})


@dataclass
class LiveContext:
    """Prepared 17-channel inference context ready for `OpenModelBundle.simulate()`."""

    ctx_val: np.ndarray          # [context_steps, 58, 17] float32
    ctx_mask: np.ndarray         # [context_steps, 58, 17] float32 (0.0 or 1.0)
    local_vol_t0: np.ndarray     # [58] float32 (causal 5m volatility anchor at t0 - 1)
    close_t0: np.ndarray         # [58] float64 (last observed close at or before t0 - 1)
    rolling_chol: np.ndarray     # [58, 58] float32 (14d rolling shrinkage Cholesky or fallback)
    fut_clock: np.ndarray        # [horizon_steps, 6] float32
    origin_ts_ns: int            # Forecast origin timestamp (bar t0, UTC ns)
    origin_ts_utc: str           # ISO-8601 UTC timestamp
    source: str                  # "hyperliquid_public_api" or "synthetic"
    assets_observed: int         # Number of assets with observed returns in last 1h
    raw_ret_5m: np.ndarray | None = None        # [T, A] float32 (for v2 HAR anchor)
    obs_mask_ret: np.ndarray | None = None      # [T, A] uint8 (for v2 HAR anchor)
    origin_clock_row: np.ndarray | None = None  # [fut_clock_dim] float32 (for v2 HAR anchor)


def _safe_clip(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    out = arr.copy()
    finite = np.isfinite(out)
    out[finite] = np.clip(out[finite], lo, hi)
    return out


def _causal_rolling_zscore(
    col_vals: np.ndarray,
    obs: np.ndarray,
    window_bars: int = 2016,
    min_obs: int = 24,
    stride: int = 12,
    fallback_mu: float = 0.0,
    fallback_scale: float = 1.0,
) -> np.ndarray:
    """Strictly causal trailing 7d median/MAD z-score with train-split fallback."""
    n_steps = len(col_vals)
    out = np.zeros(n_steps, dtype=np.float32)
    vals64 = col_vals.astype(np.float64)
    obs_b = (obs > 0.5) & np.isfinite(vals64)
    scale_floor = max(float(fallback_scale) * 0.25, 1e-3)

    for t0 in range(0, n_steps, stride):
        t1 = min(n_steps, t0 + stride)
        seg_m = obs_b[t0:t1]
        if not np.any(seg_m):
            continue
        p0 = max(0, t0 - window_bars)
        hist_m = obs_b[p0:t0]
        if int(np.sum(hist_m)) >= min_obs:
            hv = vals64[p0:t0][hist_m]
            mu = float(np.median(hv))
            mad = float(np.median(np.abs(hv - mu))) * 1.4826
            sd = float(np.std(hv))
            sc = max(mad, sd * 0.5, scale_floor)
        else:
            mu = float(fallback_mu)
            sc = max(float(fallback_scale), 1e-3)
        z = np.clip((vals64[t0:t1] - mu) / sc, -12.0, 12.0)
        out[t0:t1] = np.where(seg_m, z, 0.0).astype(np.float32)
    return out


def compute_rolling_corr_chol(
    raw_ret: np.ndarray,
    local_vol: np.ndarray,
    obs_mask_r: np.ndarray,
    fallback_chol: np.ndarray,
    blk: int = 24,
    hl_days: float = 14.0,
    shrink: float = 0.06,
) -> np.ndarray:
    """Estimate causal 14-day exponentially weighted 2h-block shrinkage Cholesky factor [A, A]."""
    n_steps, n_assets = raw_ret.shape
    om = obs_mask_r > 0.5
    if n_steps < blk + 24:
        return fallback_chol.astype(np.float32, copy=True)

    b_starts = np.arange(1, max(2, n_steps - blk + 1), 6)
    b_ends = b_starts + blk - 1
    z_mat = np.full((len(b_starts), n_assets), np.nan, dtype=np.float64)
    sc = math.sqrt(float(blk))
    for bi, t in enumerate(b_starts):
        mb = om[t : t + blk]
        oka = np.all(mb, axis=0)
        if oka.any():
            lv0 = np.maximum(local_vol[t - 1].astype(np.float64), 1e-6)
            s = np.sum(np.where(mb, raw_ret[t : t + blk].astype(np.float64), 0.0), axis=0) / (lv0 * sc)
            z_mat[bi, oka] = np.clip(s[oka], -10.0, 10.0)

    if len(b_starts) < 24:
        return fallback_chol.astype(np.float32, copy=True)

    m_mat = np.isfinite(z_mat).astype(np.float64)
    z0 = np.where(m_mat > 0, z_mat, 0.0)
    z2 = z0 * z0

    t_cut = n_steps - 1
    age_d = np.maximum(0.0, (t_cut - b_ends) / 288.0)
    w = np.exp(-math.log(2.0) * age_d / max(hl_days, 1.0))

    n_p = m_mat.T @ m_mat
    w_p = (w[:, None] * m_mat).T @ m_mat
    s_x = (w[:, None] * z0).T @ m_mat
    s_x2 = (w[:, None] * z2).T @ m_mat
    s_xy = (w[:, None] * z0).T @ z0

    valid = (n_p >= 24) & (w_p > 1e-12)
    if int(np.sum(valid)) < n_assets * 2:
        return fallback_chol.astype(np.float32, copy=True)

    ws = np.where(valid, w_p, 1.0)
    mu_i = s_x / ws
    mu_j = s_x.T / ws
    cov = s_xy / ws - mu_i * mu_j
    vi = np.maximum(s_x2 / ws - mu_i * mu_i, 0.0)
    vj = np.maximum(s_x2.T / ws - mu_j * mu_j, 0.0)
    denom = np.sqrt(vi * vj)
    c_est = np.where(valid & (denom > 1e-8), cov / np.where(denom > 1e-8, denom, 1.0), 0.0)
    extra = np.where(n_p < 100, 0.12, 0.0)
    c_est = np.clip(c_est * (1.0 - extra), -0.95, 0.96)
    c_est = 0.5 * (c_est + c_est.T)
    np.fill_diagonal(c_est, 1.0)

    # Blend unobserved pairs toward fallback static correlation before PSD projection
    fb_corr = fallback_chol.astype(np.float64) @ fallback_chol.astype(np.float64).T
    c_est = np.where(valid, c_est, fb_corr)
    eye_a = np.eye(n_assets, dtype=np.float64)
    c_est = (1.0 - shrink) * c_est + shrink * eye_a
    eigvals, eigvecs = np.linalg.eigh(c_est)
    eigvals = np.maximum(eigvals, 0.04)
    c_psd = (eigvecs * eigvals[None, :]) @ eigvecs.T
    ds = np.sqrt(np.maximum(np.diag(c_psd), 1e-8))
    c_psd = c_psd / np.outer(ds, ds)
    c_psd = 0.5 * (c_psd + c_psd.T)
    np.fill_diagonal(c_psd, 1.0)
    return np.linalg.cholesky(c_psd).astype(np.float32)


def _compute_causal_local_vol(
    raw_ret_5m: np.ndarray,
    raw_rv_1m_5m: np.ndarray,
    use_rv1m: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal 1h/6h EWMA local volatility [T, A] blending 1m RV (70%) + 5m r^2 (30%)."""
    n_steps, n_assets = raw_ret_5m.shape
    raw_r64 = raw_ret_5m.astype(np.float64)
    local_vol = np.empty((n_steps, n_assets), dtype=np.float32)
    lv_obs = np.zeros((n_steps, n_assets), dtype=bool)
    alpha_fast = 1.0 - math.exp(-math.log(2.0) / 12.0)
    alpha_slow = 1.0 - math.exp(-math.log(2.0) / 72.0)

    for ai in range(n_assets):
        v_fast = 0.002 ** 2
        v_slow = 0.002 ** 2
        run_r2_sum = 0.0
        col = raw_r64[:, ai]
        rv_col = raw_rv_1m_5m[:, ai]
        seen = 0
        for ti in range(n_steps):
            r_val = col[ti]
            if np.isfinite(r_val):
                seen += 1
                r2_ret = min(r_val * r_val, 0.15 ** 2)
                if use_rv1m and np.isfinite(rv_col[ti]) and rv_col[ti] > 0.0:
                    rv2 = min(float(rv_col[ti]) ** 2, 0.15 ** 2)
                    r2_raw = 0.70 * rv2 + 0.30 * r2_ret
                else:
                    r2_raw = r2_ret
                run_r2_sum += r2_raw
                causal_sd = max(math.sqrt(run_r2_sum / seen), 2e-4) if seen >= 24 else 0.002
                r2 = min(r2_raw, (causal_sd * 8.0) ** 2)
                if seen == 1:
                    v_fast = max(r2, 1e-8)
                    v_slow = v_fast
                else:
                    v_fast = (1.0 - alpha_fast) * v_fast + alpha_fast * r2
                    v_slow = (1.0 - alpha_slow) * v_slow + alpha_slow * r2
            causal_base = max(math.sqrt(run_r2_sum / seen), 2e-4) if seen >= 24 else 0.002
            lo_sd = max(causal_base * 0.25, 1e-4)
            hi_sd = max(causal_base * 6.0, 0.005)
            sd = math.sqrt(0.75 * v_fast + 0.25 * v_slow)
            local_vol[ti, ai] = float(min(max(sd, lo_sd), hi_sd))
            if seen >= 12 and np.isfinite(r_val):
                lv_obs[ti, ai] = True
    return local_vol, lv_obs


class _RatePacer:
    """Thread-safe minimum-interval pacer to stay politely under Hyperliquid /info rate limits."""

    def __init__(self, min_interval_s: float = 0.18):
        self.min_interval_s = max(0.0, float(min_interval_s))
        self._lock = threading.Lock()
        self._next_t = 0.0

    def wait(self) -> None:
        if self.min_interval_s <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            sleep_for = self._next_t - now
            if sleep_for > 0.0:
                self._next_t += self.min_interval_s
            else:
                self._next_t = now + self.min_interval_s
                sleep_for = 0.0
        if sleep_for > 0.0:
            time.sleep(sleep_for)


def _post_info(
    client: httpx.Client,
    payload: dict[str, Any],
    url: str = HYPERLIQUID_INFO_URL,
    max_retries: int = 6,
    pacer: _RatePacer | None = None,
) -> Any:
    delay = 1.0
    for attempt in range(max_retries):
        if pacer is not None:
            pacer.wait()
        resp = client.post(url, json=payload)
        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt + 1 == max_retries:
                resp.raise_for_status()
            retry_after = resp.headers.get("Retry-After")
            wait_s = delay
            if retry_after:
                try:
                    wait_s = max(wait_s, float(retry_after))
                except ValueError:
                    pass
            time.sleep(min(wait_s, 15.0))
            delay = min(delay * 2.0, 15.0)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"Failed Hyperliquid /info request after {max_retries} attempts")


def _fetch_meta_and_asset_ctxs(
    client: httpx.Client,
    url: str = HYPERLIQUID_INFO_URL,
    pacer: _RatePacer | None = None,
) -> dict[str, dict[str, float]]:
    """Fetch live openInterest, markPx, oraclePx, funding from default crypto + HIP-3 xyz dexes."""
    out: dict[str, dict[str, float]] = {}
    for dex in (None, "xyz"):
        payload: dict[str, Any] = {"type": "metaAndAssetCtxs"}
        if dex is not None:
            payload["dex"] = dex
        try:
            data = _post_info(client, payload, url=url, pacer=pacer)
        except Exception:
            continue
        if not isinstance(data, list) or len(data) < 2:
            continue
        meta, ctxs = data[0], data[1]
        universe = meta.get("universe", []) if isinstance(meta, dict) else []
        for u_item, ctx in zip(universe, ctxs):
            if not isinstance(u_item, dict) or not isinstance(ctx, dict):
                continue
            raw_name = str(u_item.get("name", ""))
            if not raw_name:
                continue
            sym = raw_name if (dex is None or ":" in raw_name) else f"{dex}:{raw_name}"

            def _f(key: str) -> float:
                val = ctx.get(key)
                try:
                    return float(val) if val is not None else float("nan")
                except (TypeError, ValueError):
                    return float("nan")

            mark_px = _f("markPx")
            oracle_px = _f("oraclePx")
            oi_coins = _f("openInterest")
            funding = _f("funding")
            oi_usd = (
                oi_coins * mark_px
                if (math.isfinite(oi_coins) and math.isfinite(mark_px) and oi_coins > 0 and mark_px > 0)
                else float("nan")
            )
            out[sym] = {
                "mark_px": mark_px,
                "oracle_px": oracle_px,
                "oi_usd": oi_usd,
                "funding_hourly": funding,
            }
    return out


def build_features_from_raw_grids(
    grid_ts_ns: np.ndarray,
    raw_close: np.ndarray,
    parkinson_vol_5m: np.ndarray,
    log_vol_usd: np.ndarray,
    raw_rv_1m_5m: np.ndarray,
    funding_bp_8h: np.ndarray,
    basis_bp: np.ndarray,
    log_oi_usd: np.ndarray,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    fallback_corr_chol: np.ndarray,
    context_steps: int = 288,
    horizon_steps: int = 24,
    causal_rolling_window_bars: int = 2016,
    rolling_corr_hl_days: float = 14.0,
    rolling_corr_shrink: float = 0.06,
    source: str = "hyperliquid_public_api",
    assets: list[dict[str, str]] | None = None,
    seasonality: dict[str, Any] | None = None,
    low_obs_mask: np.ndarray | None = None,
    fut_clock_dim: int = 6,
) -> LiveContext:
    """Transform aligned [T, 58] raw market grids into exact 17-channel normalized `LiveContext`."""
    n_steps, n_assets = raw_close.shape
    if n_steps < context_steps:
        raise ValueError(f"Need at least context_steps={context_steps} bars, got {n_steps}")

    ch_to_idx = {c: i for i, c in enumerate(PUBLIC_CHANNELS_17)}
    n_ch = len(PUBLIC_CHANNELS_17)
    values = np.full((n_steps, n_assets, n_ch), np.nan, dtype=np.float32)

    # Corporate-action / split guard: |5m log return| > 0.50 masked cleanly
    log_close = np.where((raw_close > 0) & np.isfinite(raw_close), np.log(raw_close), np.nan)
    raw_ret_5m = np.full((n_steps, n_assets), np.nan, dtype=np.float32)
    raw_lr = log_close[1:] - log_close[:-1]
    split_mask = np.zeros((n_steps, n_assets), dtype=bool)
    split_hits = np.isfinite(raw_lr) & (np.abs(raw_lr) > 0.50)
    split_mask[1:] = split_hits
    clean_lr = np.where(split_hits, np.nan, raw_lr).astype(np.float32)
    raw_ret_5m[1:] = _safe_clip(clean_lr, -0.50, 0.50)

    values[:, :, ch_to_idx["log_ret_5m"]] = raw_ret_5m
    values[:, :, ch_to_idx["parkinson_vol_5m"]] = parkinson_vol_5m.astype(np.float32)
    values[:, :, ch_to_idx["log_vol_usd"]] = log_vol_usd.astype(np.float32)
    values[:, :, ch_to_idx["funding_bp_8h"]] = _safe_clip(funding_bp_8h.astype(np.float32), -200.0, 200.0)
    values[:, :, ch_to_idx["basis_bp"]] = _safe_clip(basis_bp.astype(np.float32), -500.0, 500.0)
    values[:, :, ch_to_idx["log_oi_usd"]] = log_oi_usd.astype(np.float32)

    rv_clean = np.where(split_mask, np.nan, raw_rv_1m_5m)
    rv_ok = np.isfinite(rv_clean) & (rv_clean >= 0.0)
    values[:, :, ch_to_idx["log_rv_1m_5m"]] = np.where(
        rv_ok, np.log(np.maximum(rv_clean, 1e-6)), np.nan
    ).astype(np.float32)

    split_cs = np.cumsum(split_mask.astype(np.int32), axis=0)
    ret_1h = np.full((n_steps, n_assets), np.nan, dtype=np.float32)
    if n_steps > 12:
        no_split_1h = (split_cs[12:] - split_cs[:-12]) == 0
        ret_1h[12:] = np.where(no_split_1h, log_close[12:] - log_close[:-12], np.nan).astype(np.float32)
    values[:, :, ch_to_idx["ret_1h"]] = _safe_clip(ret_1h, -0.8, 0.8)

    ret_24h = np.full((n_steps, n_assets), np.nan, dtype=np.float32)
    if n_steps > 288:
        no_split_24h = (split_cs[288:] - split_cs[:-288]) == 0
        ret_24h[288:] = np.where(no_split_24h, log_close[288:] - log_close[:-288], np.nan).astype(np.float32)
    values[:, :, ch_to_idx["ret_24h"]] = _safe_clip(ret_24h, -1.5, 1.5)

    oi_d1h = np.full((n_steps, n_assets), np.nan, dtype=np.float32)
    if n_steps > 12:
        oi_d1h[12:] = values[12:, :, ch_to_idx["log_oi_usd"]] - values[:-12, :, ch_to_idx["log_oi_usd"]]
    values[:, :, ch_to_idx["oi_delta_1h"]] = _safe_clip(oi_d1h, -2.0, 2.0)

    use_v2_seas = seasonality is not None and assets is not None
    if use_v2_seas:
        obs_px = (np.isfinite(raw_close) & (raw_close > 0.0)) | np.isfinite(raw_ret_5m)
        local_vol, lv_obs, _ = compute_activity_ewma_local_vol_shifted(
            raw_ret_5m, rv_clean, None, obs_px, grid_ts_ns, assets, seasonality, use_gk=False
        )
        values[:, :, ch_to_idx["local_vol_log"]] = np.where(
            lv_obs, np.log(np.maximum(local_vol, 1e-5)), np.nan
        ).astype(np.float32)
    else:
        local_vol, lv_obs = _compute_causal_local_vol(raw_ret_5m, rv_clean, use_rv1m=True)
        values[:, :, ch_to_idx["local_vol_log"]] = np.where(
            lv_obs, np.log(np.maximum(local_vol, 1e-6)), np.nan
        ).astype(np.float32)

    if int(fut_clock_dim) == 8:
        clk = compute_session_clock(
            grid_ts_ns, cme_sunday_open=True, include_macro=True, include_boundary_30m=True
        )
    else:
        clk = compute_session_clock(grid_ts_ns)
    for k, cname in enumerate(("is_us_cash", "is_weekend", "tod_sin", "tod_cos", "dow_sin", "dow_cos")):
        values[:, :, ch_to_idx[cname]] = clk[:, k][:, None]

    obs_mask = np.isfinite(values).astype(np.float32)
    norm_values = np.zeros((n_steps, n_assets, n_ch), dtype=np.float32)

    if use_v2_seas:
        shifted_vol = local_vol
    else:
        shifted_vol = np.empty_like(local_vol)
        shifted_vol[0] = local_vol[0]
        shifted_vol[1:] = local_vol[:-1]

    low_obs_b = np.asarray(low_obs_mask, dtype=bool) if low_obs_mask is not None else None
    for ai in range(n_assets):
        for ci, cname in enumerate(PUBLIC_CHANNELS_17):
            if low_obs_b is not None and low_obs_b[ai, ci]:
                obs_mask[:, ai, ci] = 0.0
                norm_values[:, ai, ci] = 0.0
                continue
            m = obs_mask[:, ai, ci] > 0.5
            if ci == 0:
                vol_floor = 1e-4 if use_v2_seas else 1e-6
                norm_values[m, ai, ci] = np.clip(
                    raw_ret_5m[m, ai] / np.maximum(shifted_vol[m, ai], vol_floor), -12.0, 12.0
                )
            elif cname in BOUNDED_CHANNELS_6:
                norm_values[m, ai, ci] = np.clip(values[m, ai, ci], -2.0, 2.0)
            elif cname in CAUSAL_ROLLING_CHANNELS:
                norm_values[:, ai, ci] = _causal_rolling_zscore(
                    values[:, ai, ci],
                    obs_mask[:, ai, ci],
                    window_bars=causal_rolling_window_bars,
                    min_obs=24,
                    stride=12,
                    fallback_mu=float(norm_mean[ai, ci]),
                    fallback_scale=float(norm_std[ai, ci]),
                )
            else:
                norm_values[m, ai, ci] = np.clip(
                    (values[m, ai, ci] - float(norm_mean[ai, ci])) / max(float(norm_std[ai, ci]), 1e-6),
                    -12.0,
                    12.0,
                )

    rolling_chol = compute_rolling_corr_chol(
        raw_ret_5m,
        local_vol,
        obs_mask[:, :, 0],
        fallback_chol=fallback_corr_chol,
        blk=horizon_steps,
        hl_days=rolling_corr_hl_days,
        shrink=rolling_corr_shrink,
    )

    step_ns = 300 * 1_000_000_000
    origin_ts_ns = int(grid_ts_ns[-1]) + step_ns
    fut_ts_ns = origin_ts_ns + np.arange(horizon_steps, dtype=np.int64) * step_ns
    if int(fut_clock_dim) == 8:
        fut_clock = compute_session_clock(
            fut_ts_ns, cme_sunday_open=True, include_macro=True, include_boundary_30m=True
        )
    else:
        fut_clock = compute_session_clock(fut_ts_ns)

    ctx_val = norm_values[-context_steps:].copy()
    ctx_mask = obs_mask[-context_steps:].copy()
    local_vol_t0 = np.maximum(local_vol[-1].astype(np.float32), 1e-6)

    # Last finite close per asset
    close_t0 = np.full(n_assets, np.nan, dtype=np.float64)
    for ai in range(n_assets):
        fin = np.where(np.isfinite(raw_close[:, ai]) & (raw_close[:, ai] > 0))[0]
        if len(fin) > 0:
            close_t0[ai] = float(raw_close[fin[-1], ai])

    assets_observed = int(np.sum(ctx_mask[-12:, :, 0].max(axis=0) > 0.5))
    return LiveContext(
        ctx_val=ctx_val,
        ctx_mask=ctx_mask,
        local_vol_t0=local_vol_t0,
        close_t0=close_t0,
        rolling_chol=rolling_chol,
        fut_clock=fut_clock,
        origin_ts_ns=origin_ts_ns,
        origin_ts_utc=datetime.fromtimestamp(origin_ts_ns / 1e9, tz=timezone.utc).isoformat(),
        source=source,
        assets_observed=assets_observed,
        raw_ret_5m=raw_ret_5m.astype(np.float32, copy=True),
        obs_mask_ret=(obs_mask[:, :, 0] > 0.5).astype(np.uint8),
        origin_clock_row=clk[-1].astype(np.float32, copy=True),
    )


def fetch_hyperliquid_context(
    assets: list[dict[str, str]],
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    fallback_corr_chol: np.ndarray,
    *,
    context_steps: int = 288,
    horizon_steps: int = 24,
    lookback_days: int = 3,
    rv1m_hours: int = 26,
    include_1m_rv: bool = True,
    oi_history: dict[str, list[tuple[int, float]]] | None = None,
    info_url: str = HYPERLIQUID_INFO_URL,
    max_workers: int = 3,
    request_interval_s: float = 0.22,
    timeout_s: float = 20.0,
    seasonality: dict[str, Any] | None = None,
    low_obs_mask: np.ndarray | None = None,
    fut_clock_dim: int = 6,
) -> LiveContext:
    """Fetch live public Hyperliquid data for all 58 assets and build the 17-channel context.

    Parameters
    ----------
    assets : list[dict[str, str]]
        Ordered 58 asset descriptors from `config.json`.
    norm_mean, norm_std : np.ndarray
        Train-split `[58, 17]` static normalization arrays bundled in `model.safetensors`.
    fallback_corr_chol : np.ndarray
        Static `[58, 58]` Cholesky factor bundled in `model.safetensors`.
    lookback_days : int
        Days of 5m candles to fetch (default 3 days covers full 24h context + 24h return
        warmup at low API weight; pass 15 for full 14-day rolling correlation estimation).
    include_1m_rv : bool
        When True, also fetches 1m candles to compute `log_rv_1m_5m`. Set False to reduce
        API weight by ~40% (leaving `log_rv_1m_5m` cleanly masked with `obs_mask = 0`).
    oi_history : dict[str, list[tuple[int, float]]] | None
        Optional user-supplied historical OI USD series `{symbol: [(ts_ms, oi_usd), ...]}`.
        When None (default stateless public `/info` mode), `log_oi_usd` is populated only at
        the latest bar `t0 - 1` from live `metaAndAssetCtxs`, and earlier OI bars plus
        `oi_delta_1h` remain cleanly masked with `obs_mask = 0`.
    """
    step_ms = 300_000
    now_ms = int(time.time() * 1000)
    # Use last completed 5m candle boundary as t0 - 1 (avoid partial in-flight candle)
    last_bar_ms = ((now_ms // step_ms) - 1) * step_ms
    n_bars = max(context_steps + 288, lookback_days * 288)
    start_5m_ms = last_bar_ms - (n_bars - 1) * step_ms
    start_1m_ms = last_bar_ms - max(rv1m_hours, 26) * 3600 * 1000
    start_fund_ms = last_bar_ms - max(lookback_days, 3) * 86400 * 1000

    grid_ts_ms = np.arange(start_5m_ms, last_bar_ms + step_ms, step_ms, dtype=np.int64)
    grid_ts_ns = grid_ts_ms * 1_000_000
    ts_to_idx = {int(t): i for i, t in enumerate(grid_ts_ms)}
    n_steps = len(grid_ts_ms)
    n_assets = len(assets)

    raw_close = np.full((n_steps, n_assets), np.nan, dtype=np.float64)
    parkinson_vol_5m = np.full((n_steps, n_assets), np.nan, dtype=np.float32)
    log_vol_usd = np.full((n_steps, n_assets), np.nan, dtype=np.float32)
    raw_rv_1m_5m = np.full((n_steps, n_assets), np.nan, dtype=np.float64)
    funding_bp_8h = np.full((n_steps, n_assets), np.nan, dtype=np.float32)
    basis_bp = np.full((n_steps, n_assets), np.nan, dtype=np.float32)
    log_oi_usd = np.full((n_steps, n_assets), np.nan, dtype=np.float32)

    pacer = _RatePacer(min_interval_s=request_interval_s)
    with httpx.Client(timeout=timeout_s, limits=httpx.Limits(max_connections=max_workers + 4)) as client:
        live_ctxs = _fetch_meta_and_asset_ctxs(client, url=info_url, pacer=pacer)

        def _safe_post(payload: dict[str, Any]) -> list[dict]:
            try:
                res = _post_info(client, payload, url=info_url, pacer=pacer)
                return res if isinstance(res, list) else []
            except Exception:
                return []

        def _fetch_one(ai: int, sym: str) -> tuple[int, list[dict], list[dict], list[dict]]:
            c5 = _safe_post(
                {
                    "type": "candleSnapshot",
                    "req": {"coin": sym, "interval": "5m", "startTime": int(start_5m_ms), "endTime": int(last_bar_ms + step_ms)},
                }
            )
            c1 = (
                _safe_post(
                    {
                        "type": "candleSnapshot",
                        "req": {"coin": sym, "interval": "1m", "startTime": int(start_1m_ms), "endTime": int(last_bar_ms + step_ms)},
                    }
                )
                if include_1m_rv
                else []
            )
            fh = _safe_post(
                {
                    "type": "fundingHistory",
                    "coin": sym,
                    "startTime": int(start_fund_ms),
                    "endTime": int(last_bar_ms + step_ms),
                }
            )
            return ai, c5, c1, fh

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_fetch_one, ai, a["symbol"]) for ai, a in enumerate(assets)]
            for fut in as_completed(futs):
                ai, c5, c1, fh = fut.result()

                # 5m OHLCV candles
                for bar in c5:
                    t_ms = (int(bar["t"]) // step_ms) * step_ms
                    ti = ts_to_idx.get(t_ms, -1)
                    if ti < 0:
                        continue
                    hi = float(bar["h"])
                    lo = float(bar["l"])
                    cl = float(bar["c"])
                    vol_base = float(bar["v"])
                    if cl > 0:
                        raw_close[ti, ai] = cl
                    if hi > 0 and lo > 0 and hi >= lo:
                        parkinson_vol_5m[ti, ai] = math.log(hi / lo)
                    if vol_base >= 0 and cl >= 0:
                        log_vol_usd[ti, ai] = math.log(vol_base * cl + 1.0)

                # 1m candles -> 5m realized volatility
                if c1:
                    c1_sorted = sorted(c1, key=lambda r: int(r["t"]))
                    rv_sum_by_5m: dict[int, float] = {}
                    rv_cnt_by_5m: dict[int, int] = {}
                    prev_t: int | None = None
                    prev_c: float | None = None
                    for bar in c1_sorted:
                        t1 = int(bar["t"])
                        op = float(bar["o"])
                        cl = float(bar["c"])
                        r1 = None
                        if prev_t is not None and (t1 - prev_t) == 60_000 and cl > 0 and prev_c is not None and prev_c > 0:
                            r1 = max(-0.25, min(0.25, math.log(cl / prev_c)))
                        elif cl > 0 and op > 0:
                            r1 = max(-0.25, min(0.25, math.log(cl / op)))
                        prev_t, prev_c = t1, cl
                        if r1 is not None:
                            b5 = (t1 // step_ms) * step_ms
                            rv_sum_by_5m[b5] = rv_sum_by_5m.get(b5, 0.0) + r1 * r1
                            rv_cnt_by_5m[b5] = rv_cnt_by_5m.get(b5, 0) + 1
                    for b5, cnt in rv_cnt_by_5m.items():
                        ti = ts_to_idx.get(b5, -1)
                        if ti >= 0 and cnt >= 2:
                            raw_rv_1m_5m[ti, ai] = math.sqrt(rv_sum_by_5m[b5] * (5.0 / float(cnt)))

                # Hourly settled fundingHistory -> causal forward broadcast for [ts, ts + 1h)
                for row in sorted(fh, key=lambda r: int(r.get("time", 0))):
                    t_f = (int(row["time"]) // step_ms) * step_ms
                    ti0 = ts_to_idx.get(t_f, -1)
                    if ti0 < 0:
                        continue
                    ti1 = min(n_steps, ti0 + 12)
                    try:
                        fr = float(row["fundingRate"]) * 8.0 * 10000.0
                        if math.isfinite(fr):
                            funding_bp_8h[ti0:ti1, ai] = fr
                    except (KeyError, TypeError, ValueError):
                        pass
                    try:
                        prem = float(row["premium"]) * 10000.0
                        if math.isfinite(prem):
                            basis_bp[ti0:ti1, ai] = prem
                    except (KeyError, TypeError, ValueError):
                        pass

                # Optional user-supplied historical OI
                sym = assets[ai]["symbol"]
                if oi_history and sym in oi_history:
                    for ts_oi_ms, oi_usd in oi_history[sym]:
                        ti = ts_to_idx.get((int(ts_oi_ms) // step_ms) * step_ms, -1)
                        if ti >= 0 and math.isfinite(oi_usd) and oi_usd > 0:
                            log_oi_usd[ti, ai] = math.log(oi_usd + 1.0)

                # Live current bar t0 - 1 from metaAndAssetCtxs
                ctx = live_ctxs.get(sym)
                if ctx is not None:
                    if math.isfinite(ctx["oi_usd"]) and ctx["oi_usd"] > 0:
                        log_oi_usd[-1, ai] = math.log(ctx["oi_usd"] + 1.0)
                    if math.isfinite(ctx["funding_hourly"]):
                        funding_bp_8h[-1, ai] = ctx["funding_hourly"] * 8.0 * 10000.0
                    if math.isfinite(ctx["mark_px"]) and math.isfinite(ctx["oracle_px"]) and ctx["oracle_px"] > 0:
                        basis_bp[-1, ai] = ((ctx["mark_px"] - ctx["oracle_px"]) / ctx["oracle_px"]) * 10000.0

    return build_features_from_raw_grids(
        grid_ts_ns=grid_ts_ns,
        raw_close=raw_close,
        parkinson_vol_5m=parkinson_vol_5m,
        log_vol_usd=log_vol_usd,
        raw_rv_1m_5m=raw_rv_1m_5m,
        funding_bp_8h=funding_bp_8h,
        basis_bp=basis_bp,
        log_oi_usd=log_oi_usd,
        norm_mean=norm_mean,
        norm_std=norm_std,
        fallback_corr_chol=fallback_corr_chol,
        context_steps=context_steps,
        horizon_steps=horizon_steps,
        source="hyperliquid_public_api",
        assets=assets,
        seasonality=seasonality,
        low_obs_mask=low_obs_mask,
        fut_clock_dim=fut_clock_dim,
    )


def build_synthetic_context(
    n_assets: int,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    fallback_corr_chol: np.ndarray,
    *,
    context_steps: int = 288,
    horizon_steps: int = 24,
    seed: int = 0,
    mask_historical_oi: bool = True,
    assets: list[dict[str, str]] | None = None,
    seasonality: dict[str, Any] | None = None,
    low_obs_mask: np.ndarray | None = None,
    fut_clock_dim: int = 6,
) -> LiveContext:
    """Build a deterministic synthetic 17-channel context for offline smoke testing (zero network)."""
    rng = np.random.default_rng(seed)
    n_steps = context_steps + 288
    step_ns = 300 * 1_000_000_000
    base_ns = int(datetime(2026, 11, 25, 14, 0, tzinfo=timezone.utc).timestamp() * 1e9)
    grid_ts_ns = base_ns + np.arange(n_steps, dtype=np.int64) * step_ns

    z = rng.standard_normal((n_steps, n_assets)) @ fallback_corr_chol.T
    rets = z * 0.0018
    raw_close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    parkinson = np.abs(rets) * 1.4 + 0.0005
    log_vol_usd = np.full((n_steps, n_assets), 12.0, dtype=np.float32) + rng.normal(0.0, 0.3, (n_steps, n_assets)).astype(np.float32)
    rv_1m = np.abs(rets) * 0.9 + 0.0004
    funding = rng.normal(0.8, 0.5, (n_steps, n_assets)).astype(np.float32)
    basis = rng.normal(0.0, 2.5, (n_steps, n_assets)).astype(np.float32)
    log_oi = np.full((n_steps, n_assets), np.nan if mask_historical_oi else 16.0, dtype=np.float32)
    log_oi[-1, :] = 16.0 + rng.normal(0.0, 0.2, n_assets).astype(np.float32)

    return build_features_from_raw_grids(
        grid_ts_ns=grid_ts_ns,
        raw_close=raw_close,
        parkinson_vol_5m=parkinson.astype(np.float32),
        log_vol_usd=log_vol_usd,
        raw_rv_1m_5m=rv_1m,
        funding_bp_8h=funding,
        basis_bp=basis,
        log_oi_usd=log_oi,
        norm_mean=norm_mean,
        norm_std=norm_std,
        fallback_corr_chol=fallback_corr_chol,
        context_steps=context_steps,
        horizon_steps=horizon_steps,
        source="synthetic",
        assets=assets,
        seasonality=seasonality,
        low_obs_mask=low_obs_mask,
        fut_clock_dim=fut_clock_dim,
    )
