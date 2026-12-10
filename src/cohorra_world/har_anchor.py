"""Inference-only causal HAR volatility anchor with weekly seasonality support."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .seasonality import compute_forward_seasonal_integrals

logger = logging.getLogger(__name__)


def _unpack_sm(har_anchor: dict[str, Any], groups: list[str]) -> np.ndarray:
    sm = np.ones((len(groups), 3, 3), dtype=np.float64)
    raw_sm = har_anchor.get("session_mults", {})
    for g_i, gn in enumerate(groups):
        for ro in (0, 1, 2):
            for rf in (0, 1, 2):
                key = f"{gn}|{ro}|{rf}"
                if key in raw_sm:
                    sm[g_i, ro, rf] = float(raw_sm[key])
    return sm


def predict_har_mult_grid(
    har_anchor: dict[str, Any],
    raw_ret_5m: np.ndarray,
    obs_mask_ret: np.ndarray,
    local_vol: np.ndarray,
    fut_clock: np.ndarray,
    assets: list[dict[str, str]],
    eval_starts: list[int] | np.ndarray,
    *,
    grid_ts: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized causal HAR volatility multiplier [W, A] supporting schema/1 and schema/2."""
    fut_len = int(har_anchor["fut_len"])
    groups = list(har_anchor["groups"])
    gid = np.array([groups.index(a["group"]) for a in assets], dtype=np.int64)
    sm = _unpack_sm(har_anchor, groups)
    use_seas = bool(har_anchor.get("has_seasonality", False)) and (har_anchor.get("seasonality") is not None)
    if use_seas and grid_ts is None:
        raise ValueError("grid_ts is required for schema/2 HAR anchor with seasonality enabled")

    _, n_assets = raw_ret_5m.shape
    ok = (obs_mask_ret == 1) & np.isfinite(raw_ret_5m)
    r0 = np.where(ok, raw_ret_5m.astype(np.float64), 0.0)
    cs2 = np.vstack([np.zeros((1, n_assets)), np.cumsum(np.minimum(r0 * r0, 0.15 ** 2), axis=0)])
    cn = np.vstack([np.zeros((1, n_assets)), np.cumsum(ok.astype(np.float64), axis=0)])
    reg = np.where(fut_clock[:, 1] >= 0.5, 2, np.where(fut_clock[:, 0] >= 0.5, 1, 0)).astype(np.int32)
    creg = np.vstack([np.zeros((1, 3)), np.cumsum(np.eye(3)[reg], axis=0)])

    t0s_all = np.asarray(eval_starts, dtype=np.int64)
    n_tot = len(t0s_all)
    har_mult = np.ones((n_tot, n_assets), dtype=np.float64)
    if n_tot == 0:
        return har_mult

    seas_grid: np.ndarray | None = None
    if use_seas:
        assert grid_ts is not None
        seas_grid = compute_forward_seasonal_integrals(
            grid_ts, assets, har_anchor["seasonality"], horizons=(fut_len,)
        )[int(fut_len)]

    sm2 = sm ** 2
    b_coefs = [np.asarray(har_anchor["B_coef"][gn], dtype=np.float64) for gn in groups]
    cgs = [float(har_anchor["CG"][gn]) for gn in groups]
    g_sels = [gid == g_i for g_i in range(len(groups))]

    chunk = 32768
    for i0 in range(0, n_tot, chunk):
        t0s = t0s_all[i0 : i0 + chunk]
        m = len(t0s)
        l0 = np.maximum(local_vol[t0s - 1].astype(np.float64), 1e-6)
        nk = creg[t0s + fut_len] - creg[t0s]
        ro = reg[t0s - 1]

        def _rms(n: int) -> np.ndarray:
            s = cs2[t0s] - cs2[np.maximum(t0s - n, 0)]
            c = cn[t0s] - cn[np.maximum(t0s - n, 0)]
            return np.where(c >= 0.5 * n, np.sqrt(np.maximum(s, 0.0) / np.maximum(c, 1.0)), np.nan)

        v1_g = np.einsum("gbk,bk->bg", sm2[:, ro, :], nk) / fut_len
        v1 = v1_g[:, gid]
        f_a = np.log(np.maximum(_rms(12), 1e-7) / l0)
        f_b = np.log(np.maximum(_rms(72), 1e-7) / l0)
        f_c = np.log(np.maximum(_rms(288), 1e-7) / l0)
        f_d = np.log(np.maximum(_rms(2016), 1e-7) / l0)
        f_d = np.where(np.isfinite(f_d), f_d, f_c)
        s_t = fut_clock[t0s, 2].astype(np.float64)
        c_t = fut_clock[t0s, 3].astype(np.float64)
        clk = np.stack([
            s_t, c_t, 2.0 * s_t * c_t, c_t * c_t - s_t * s_t,
            nk[:, 1] / fut_len, nk[:, 2] / fut_len, (ro == 1).astype(np.float64), (ro == 2).astype(np.float64),
        ], axis=1)

        seas_c = seas_grid[t0s].astype(np.float64) if seas_grid is not None else None
        for g_i in range(len(groups)):
            sel = g_sels[g_i]
            na = int(np.sum(sel))
            if na == 0:
                continue
            if seas_c is not None:
                prior_col = 0.5 * seas_c[:, sel, 0]
                fb_mult = np.clip(np.exp(prior_col), 0.2, 5.0)
            else:
                prior_col = 0.5 * np.log(np.maximum(v1[:, sel], 1e-6))
                fb_mult = np.sqrt(np.maximum(v1[:, sel], 0.04))
            cols = [np.ones((m, na)), f_a[:, sel], f_b[:, sel], f_c[:, sel], f_d[:, sel], prior_col]
            for j in range(8):
                cols.append(np.repeat(clk[:, j : j + 1], na, axis=1))
            if seas_c is not None:
                cols.append(0.5 * (seas_c[:, sel, 1] - seas_c[:, sel, 0]))
                cols.append(seas_c[:, sel, 4])
                cols.append(seas_c[:, sel, 5])
            xg = np.stack(cols, axis=-1)
            fin = np.all(np.isfinite(xg), axis=-1)
            pred_m = np.exp(np.clip(np.where(fin[..., None], xg, 0.0) @ b_coefs[g_i], -3.0, 3.0)) * cgs[g_i]
            har_mult[i0 : i0 + m, sel] = np.where(fin, np.clip(pred_m, 0.15, 5.0), fb_mult)
    return har_mult


def predict_har_mult_single(
    har_anchor: dict[str, Any],
    hist_raw_ret_5m: np.ndarray,
    hist_obs_mask_ret: np.ndarray,
    lv0: np.ndarray,
    origin_clock_row: np.ndarray,
    fut_clock_horizon: np.ndarray,
    assets: list[dict[str, str]],
    *,
    origin_ts_ns: int | None = None,
) -> np.ndarray:
    """Compute strictly-causal HAR volatility multiplier [A] for one live rollout origin."""
    fut_len = int(har_anchor["fut_len"])
    groups = list(har_anchor["groups"])
    gid = np.array([groups.index(a["group"]) for a in assets], dtype=np.int64)
    sm = _unpack_sm(har_anchor, groups)
    use_seas = bool(har_anchor.get("has_seasonality", False)) and (har_anchor.get("seasonality") is not None)
    if use_seas and origin_ts_ns is None:
        raise ValueError("origin_ts_ns is required for schema/2 HAR anchor with seasonality enabled")

    t_h, n_assets = hist_raw_ret_5m.shape
    if n_assets != len(assets):
        raise ValueError(f"HAR anchor asset count mismatch: hist A={n_assets} vs len(assets)={len(assets)}")
    ok = (hist_obs_mask_ret == 1) & np.isfinite(hist_raw_ret_5m)
    win_24h = min(288, t_h)
    n_ok_24h = np.sum(ok[-win_24h:], axis=0) if win_24h > 0 else np.zeros(n_assets, dtype=np.int64)
    finite_frac_24h = float(np.sum(n_ok_24h)) / float(288 * max(n_assets, 1))
    valid_asset_frac_24h = float(np.mean(n_ok_24h >= 144)) if n_assets > 0 else 0.0
    if t_h < 144 or finite_frac_24h < 0.50 or valid_asset_frac_24h < 0.50:
        msg = (
            f"HAR anchor history invalid: only {finite_frac_24h:.1%} of 24h (288-bar) return history "
            f"is finite ({valid_asset_frac_24h:.1%} of {n_assets} assets >= 50% finite; T_h={t_h})."
        )
        logger.error(msg)
        raise ValueError(msg)

    if not np.all(np.isfinite(lv0)):
        raise ValueError("HAR anchor received non-finite lv0")
    if not np.all(np.isfinite(origin_clock_row)):
        raise ValueError("HAR anchor received non-finite origin_clock_row")
    if fut_clock_horizon.shape[0] < fut_len or not np.all(np.isfinite(fut_clock_horizon[:fut_len])):
        raise ValueError(f"HAR anchor received invalid fut_clock_horizon shape={fut_clock_horizon.shape}")

    r2 = np.where(ok, np.minimum(hist_raw_ret_5m.astype(np.float64) ** 2, 0.15 ** 2), 0.0)
    l0 = np.maximum(lv0.astype(np.float64), 1e-6)

    def _rms(n: int) -> np.ndarray:
        k = min(n, t_h)
        if k == 0:
            return np.full(n_assets, np.nan, dtype=np.float64)
        s = np.sum(r2[-k:], axis=0)
        c = np.sum(ok[-k:], axis=0).astype(np.float64)
        return np.where(c >= 0.5 * n, np.sqrt(np.maximum(s, 0.0) / np.maximum(c, 1.0)), np.nan)

    ro = 2 if float(origin_clock_row[1]) >= 0.5 else (1 if float(origin_clock_row[0]) >= 0.5 else 0)
    fc_h = fut_clock_horizon[:fut_len].astype(np.float64)
    reg_h = np.where(fc_h[:, 1] >= 0.5, 2, np.where(fc_h[:, 0] >= 0.5, 1, 0)).astype(np.int32)
    nk = np.bincount(reg_h, minlength=3).astype(np.float64)
    v1 = (sm[gid][:, ro, :] ** 2 @ nk) / float(fut_len)

    f_a = np.log(np.maximum(_rms(12), 1e-7) / l0)
    f_b = np.log(np.maximum(_rms(72), 1e-7) / l0)
    f_c = np.log(np.maximum(_rms(288), 1e-7) / l0)
    f_d = np.log(np.maximum(_rms(2016), 1e-7) / l0)
    f_d = np.where(np.isfinite(f_d), f_d, f_c)

    s_t = float(fc_h[0, 2])
    c_t = float(fc_h[0, 3])
    clk = np.array([
        s_t, c_t, 2.0 * s_t * c_t, c_t * c_t - s_t * s_t,
        nk[1] / fut_len, nk[2] / fut_len, float(ro == 1), float(ro == 2),
    ], dtype=np.float64)

    seas_1: np.ndarray | None = None
    if use_seas:
        assert origin_ts_ns is not None
        seas_1 = compute_forward_seasonal_integrals(
            np.array([int(origin_ts_ns)], dtype=np.int64),
            assets,
            har_anchor["seasonality"],
            horizons=(fut_len,),
        )[int(fut_len)][0].astype(np.float64)

    out = np.ones(n_assets, dtype=np.float64)
    for g_i, gn in enumerate(groups):
        sel = gid == g_i
        na = int(np.sum(sel))
        if na == 0:
            continue
        b_coef = np.asarray(har_anchor["B_coef"][gn], dtype=np.float64)
        cg = float(har_anchor["CG"][gn])
        if seas_1 is not None:
            prior_col = 0.5 * seas_1[sel, 0]
            fb_mult = np.clip(np.exp(prior_col), 0.2, 5.0)
        else:
            prior_col = 0.5 * np.log(np.maximum(v1[sel], 1e-6))
            fb_mult = np.sqrt(np.maximum(v1[sel], 0.04))
        cols = [np.ones(na), f_a[sel], f_b[sel], f_c[sel], f_d[sel], prior_col]
        for j in range(8):
            cols.append(np.full(na, clk[j], dtype=np.float64))
        if seas_1 is not None:
            cols.append(0.5 * (seas_1[sel, 1] - seas_1[sel, 0]))
            cols.append(seas_1[sel, 4])
            cols.append(seas_1[sel, 5])
        xg = np.stack(cols, axis=-1)
        fin = np.all(np.isfinite(xg), axis=-1)
        pred_m = np.exp(np.clip(np.where(fin[..., None], xg, 0.0) @ b_coef, -3.0, 3.0)) * cg
        out[sel] = np.where(fin, np.clip(pred_m, 0.15, 5.0), fb_mult)
    return out
