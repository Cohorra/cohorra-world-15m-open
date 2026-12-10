"""Inference-time weekly volatility seasonality lookup and causal EWMA local volatility."""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .calendar import (
    compute_asymmetric_event_pulses,
    compute_ny_cash_and_weekend,
    compute_ny_weekly_slot,
)

N_WEEKLY_BINS = 2016
STEP_NS = 300 * 1_000_000_000


def _sliding_window_max_1d(x: np.ndarray, window: int, out_len: int) -> np.ndarray:
    """Exact O(N) van Herk / Gil-Werman forward sliding window max over x[t : t + window] for t in [0, out_len)."""
    if out_len <= 0:
        return np.empty(0, dtype=np.float32)
    arr = np.asarray(x, dtype=np.float32)
    H = int(window)
    if H <= 1:
        return arr[:out_len].copy()
    need = out_len + H - 1
    if len(arr) < need:
        raise ValueError(f"Input length {len(arr)} < required {need} for out_len={out_len}, window={H}")
    arr = arr[:need]
    rem = need % H
    pad = (H - rem) % H
    if pad > 0:
        arr_pad = np.concatenate([arr, np.full(pad, -np.inf, dtype=np.float32)])
    else:
        arr_pad = arr
    blocks = arr_pad.reshape(-1, H)
    pref = np.maximum.accumulate(blocks, axis=1).ravel()
    suff = np.maximum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1].ravel()
    return np.maximum(suff[:out_len], pref[H - 1 : out_len + H - 1]).astype(np.float32)


def _resolve_groups_and_gids(
    assets: Sequence[dict[str, Any]],
    group_ids: Sequence[int] | np.ndarray | None = None,
) -> tuple[list[str], np.ndarray]:
    if group_ids is None:
        groups = sorted({str(a["group"]) for a in assets})
        gid = np.array([groups.index(str(a["group"])) for a in assets], dtype=np.int64)
        return groups, gid
    gid = np.asarray(group_ids, dtype=np.int64)
    if len(gid) != len(assets):
        raise ValueError(f"group_ids length {len(gid)} != len(assets) {len(assets)}")
    max_g = int(gid.max()) if len(gid) > 0 else -1
    # Map each integer group ID to a canonical group name from assets
    g_names: list[str] = []
    for gi in range(max_g + 1):
        matches = [str(assets[ai]["group"]) for ai in range(len(assets)) if int(gid[ai]) == gi]
        g_names.append(matches[0] if matches else f"group_{gi}")
    return g_names, gid


def _lookup_group_curve(
    mapping: dict[str, Any],
    group_name: str,
    default_val: float | np.ndarray,
) -> Any:
    """Resolve group seasonality curve or scalar with clean fallback."""
    if group_name in mapping:
        return mapping[group_name]
    return default_val


def make_unit_seasonality(
    assets: Sequence[dict[str, Any]],
    *,
    tr0: int = 0,
    tr1: int = 0,
    exclude_unscheduled: bool = True,
) -> dict[str, Any]:
    """Return a flat unit-valued `cohorra.seasonality/1` object (identity seasonality)."""
    groups = sorted({str(a["group"]) for a in assets})
    ones = [1.0] * N_WEEKLY_BINS
    return {
        "schema": "cohorra.seasonality/1",
        "n_bins": N_WEEKLY_BINS,
        "train_range": [int(tr0), int(tr1)],
        "groups": groups,
        "exclude_unscheduled": bool(exclude_unscheduled),
        "smooth_sigma_bins": 0.0,
        "eb_prior_n": 0.0,
        "s_var": {gn: list(ones) for gn in groups},
        "s_abs": {gn: list(ones) for gn in groups},
        "macro_mult_bwd": {gn: 1.0 for gn in groups},
        "macro_mult_fwd": {gn: 1.0 for gn in groups},
        "earn_mult_bwd": {gn: 1.0 for gn in groups},
        "earn_mult_fwd": {gn: 1.0 for gn in groups},
    }


def compute_activity_ewma_local_vol_shifted(
    raw_ret: np.ndarray,
    rv_1m: np.ndarray | None,
    raw_gk: np.ndarray | None,
    obs_px: np.ndarray,
    grid_ts: np.ndarray,
    assets: Sequence[dict[str, Any]],
    seasonality: dict[str, Any],
    *,
    use_gk: bool = False,
    init_state: dict[str, Any] | None = None,
    hl_fast: float = 12.0,
    hl_slow: float = 72.0,
    gk_prior_n0: float = 288.0,
    gk_hl: float = 2016.0,
    c_gk_bounds: tuple[float, float] = (0.5, 2.5),
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Strictly 1-bar-shifted (`<= t - 1`) deseasonalized activity-weighted EWMA local volatility.

    Key properties:
      - Activity-weighted decay: `alpha_eff = 1 - (1 - alpha)^s_var(w)` so EWMA decays in volatility time.
      - Deseasonalized updates: divides bar `t` variance observation by causal `s_var(w_t) * ev_mult_bwd(t)`.
      - Optional strictly causal online `c_gk` scale-matching (`<= t - 1`) clamped `[0.5, 2.5]` with
        empirical-Bayes shrinkage `N0 = 288` toward `1.0` (venue-handoff safe via 7d EWMA decay).
      - Exact incremental ring-head resume via `init_state` / `end_state` (batch == incremental).
    """
    rr = np.asarray(raw_ret, dtype=np.float64)
    obs = np.asarray(obs_px, dtype=bool)
    T, A = rr.shape
    if A != len(assets):
        raise ValueError(f"Asset count mismatch: raw_ret A={A} vs len(assets)={len(assets)}")
    ts_arr = np.asarray(grid_ts, dtype=np.int64)
    if len(ts_arr) != T:
        raise ValueError(f"grid_ts length {len(ts_arr)} != T={T}")

    # Resolve per-group seasonality curves & strictly causal backward event multipliers
    s_var_map = seasonality.get("s_var") or {}
    mb_map = seasonality.get("macro_mult_bwd") or {}
    eb_map = seasonality.get("earn_mult_bwd") or {}
    exclude_unsched = bool(seasonality.get("exclude_unscheduled", True))

    groups = sorted({str(a["group"]) for a in assets})
    gid = np.array([groups.index(str(a["group"])) for a in assets], dtype=np.int64)
    G = len(groups)
    ones_curve = np.ones(N_WEEKLY_BINS, dtype=np.float64)
    sv_curves = np.stack([
        np.asarray(_lookup_group_curve(s_var_map, gn, ones_curve), dtype=np.float64)
        for gn in groups
    ], axis=0)  # [G, 2016]
    mb_vec = np.array([float(_lookup_group_curve(mb_map, gn, 1.0)) for gn in groups], dtype=np.float64)  # [G]
    eb_vec = np.array([float(_lookup_group_curve(eb_map, gn, 1.0)) for gn in groups], dtype=np.float64)  # [G]
    eb_asset = eb_vec[gid]  # [A]

    slots = compute_ny_weekly_slot(ts_arr)  # [T]
    symbols = [str(a["symbol"]) for a in assets]
    macro_bwd, _, earn_bwd, _ = compute_asymmetric_event_pulses(
        ts_arr, symbols, exclude_unscheduled=exclude_unsched
    )

    # Precompute base retention constants (1 - alpha)
    log_ret_f = -math.log(2.0) / float(hl_fast)  # log(1 - a_f)
    log_ret_s = -math.log(2.0) / float(hl_slow)  # log(1 - a_s)
    # Per-group per-slot retention: (1 - a)^s_var(w) = exp(log(1 - a) * s_var(w))
    ret_f_curve = np.exp(log_ret_f * sv_curves)  # [G, 2016]
    ret_s_curve = np.exp(log_ret_s * sv_curves)  # [G, 2016]
    af_curve = 1.0 - ret_f_curve
    as_curve = 1.0 - ret_s_curve

    # Precompute per-bar variance components
    r2 = np.where(obs & np.isfinite(rr), rr * rr, np.nan)
    if rv_1m is not None:
        rv_arr = np.asarray(rv_1m, dtype=np.float64)
        rv2 = np.where(obs & np.isfinite(rv_arr) & (rv_arr > 0.0), rv_arr * rv_arr, np.nan)
    else:
        rv2 = np.full((T, A), np.nan, dtype=np.float64)

    has_gk_input = bool(use_gk) and (raw_gk is not None)
    if has_gk_input:
        gk_arr = np.asarray(raw_gk, dtype=np.float64)
        gk_valid = obs & np.isfinite(gk_arr) & (gk_arr > 1e-12) & (gk_arr <= 0.25)
        gk_clean = np.where(gk_valid, gk_arr, np.nan)
    else:
        gk_valid = None
        gk_clean = None

    # Initialize or resume exact EWMA + online c_gk state
    if init_state is not None:
        vf = np.asarray(init_state["vf"], dtype=np.float64).copy()
        vs = np.asarray(init_state["vs"], dtype=np.float64).copy()
        seen = np.asarray(init_state["seen"], dtype=np.int32).copy()
        init = np.asarray(init_state["init"], dtype=bool).copy()
        gk_sum_ref = np.asarray(init_state.get("gk_sum_ref", np.zeros(A)), dtype=np.float64).copy()
        gk_sum_gk = np.asarray(init_state.get("gk_sum_gk", np.zeros(A)), dtype=np.float64).copy()
        gk_eff_n = np.asarray(init_state.get("gk_eff_n", np.zeros(A)), dtype=np.float64).copy()
    else:
        vf = np.full(A, 0.002 ** 2, dtype=np.float64)
        vs = np.full(A, 0.002 ** 2, dtype=np.float64)
        seen = np.zeros(A, dtype=np.int32)
        init = np.zeros(A, dtype=bool)
        gk_sum_ref = np.zeros(A, dtype=np.float64)
        gk_sum_gk = np.zeros(A, dtype=np.float64)
        gk_eff_n = np.zeros(A, dtype=np.float64)

    lv = np.full((T, A), 0.002, dtype=np.float32)
    lv_obs = np.zeros((T, A), dtype=bool)

    if not has_gk_input:
        # Fast precomputed v_obs path when use_gk=False
        v_obs_all = np.where(
            np.isfinite(rv2) & np.isfinite(r2),
            0.70 * rv2 + 0.30 * r2,
            np.where(np.isfinite(r2), r2, rv2),
        )
        v_obs_all = np.clip(v_obs_all, 1e-10, 0.04)

    gk_decay = math.exp(-math.log(2.0) / float(gk_hl)) if gk_hl > 0.0 else 1.0
    c_lo, c_hi = float(c_gk_bounds[0]), float(c_gk_bounds[1])
    n0 = float(gk_prior_n0)
    has_earn_any = bool(np.any(earn_bwd > 0.0))

    # Per-group lookup arrays indexed by asset gid for fast inner-loop indexing
    sv_a_by_slot = sv_curves[gid]      # [A, 2016] -> transpose to [2016, A] for contiguous row reads!
    af_by_slot = af_curve[gid].T.copy()  # [2016, A]
    as_by_slot = as_curve[gid].T.copy()  # [2016, A]
    sv_by_slot = sv_a_by_slot.T.copy()   # [2016, A]
    mb_asset = mb_vec[gid]               # [A]

    for t in range(T):
        # 1. Record strictly causal lv[t] from EWMA state BEFORE observing bar t (<= t - 1)!
        lv[t] = np.clip(np.sqrt(0.75 * vf + 0.25 * vs), 1e-4, 0.15).astype(np.float32)
        lv_obs[t] = obs[t] & (seen >= 12)

        # 2. Compute bar t variance observation (using strictly causal c_gk from <= t - 1 if use_gk=True)
        if has_gk_input:
            assert gk_clean is not None and gk_valid is not None
            # Online c_gk from <= t - 1, shrunk with N0=288 toward 1.0, clamped [0.5, 2.5]
            raw_ratio = np.where(gk_sum_gk > 1e-12, gk_sum_ref / np.maximum(gk_sum_gk, 1e-12), 1.0)
            w_gk = gk_eff_n / (gk_eff_n + n0)
            c_gk = np.clip(w_gk * raw_ratio + (1.0 - w_gk) * 1.0, c_lo, c_hi)

            r2_t = r2[t]
            rv2_t = rv2[t]
            gk_t = gk_clean[t]
            has_r2 = np.isfinite(r2_t)
            has_rv2 = np.isfinite(rv2_t)
            has_gk = gk_valid[t]
            gk_sc = np.where(has_gk, np.clip(c_gk * gk_t, 1e-10, 0.04), np.nan)

            vo = np.full(A, np.nan, dtype=np.float64)
            m_all3 = has_rv2 & has_gk & has_r2
            m_gkr = (~has_rv2) & has_gk & has_r2
            m_rvr = has_rv2 & (~has_gk) & has_r2
            vo = np.where(m_all3, 0.50 * rv2_t + 0.35 * gk_sc + 0.15 * r2_t, vo)
            vo = np.where(m_gkr, 0.70 * gk_sc + 0.30 * r2_t, vo)
            vo = np.where(m_rvr, 0.70 * rv2_t + 0.30 * r2_t, vo)
            m_rem = ~np.isfinite(vo)
            if m_rem.any():
                fb = np.where(has_r2, r2_t, np.where(has_rv2, rv2_t, gk_sc))
                vo = np.where(m_rem, fb, vo)
            vo = np.clip(vo, 1e-10, 0.04)

            # Update causal online c_gk accumulators AFTER computing vo for bar t (used at >= t + 1)
            v_ref_t = np.where(has_rv2, rv2_t, r2_t)
            co_ok = has_gk & np.isfinite(v_ref_t) & (v_ref_t > 1e-12) & (v_ref_t <= 0.04)
            if co_ok.any():
                gk_sum_ref[co_ok] = gk_decay * gk_sum_ref[co_ok] + v_ref_t[co_ok]
                gk_sum_gk[co_ok] = gk_decay * gk_sum_gk[co_ok] + gk_t[co_ok]
                gk_eff_n[co_ok] = gk_decay * gk_eff_n[co_ok] + 1.0
        else:
            vo = v_obs_all[t]

        ok_t = np.isfinite(vo)
        if ok_t.any():
            w = int(slots[t])
            sv_t = sv_by_slot[w]
            # Strictly causal deseasonalization using s_var(w) and *_bwd event multipliers
            s_eff = sv_t
            mb_t = float(macro_bwd[t])
            if mb_t > 0.0:
                s_eff = s_eff * (1.0 + (mb_asset - 1.0) * mb_t)
            if has_earn_any:
                eb_t = earn_bwd[t]
                if np.any(eb_t > 0.0):
                    s_eff = s_eff * (1.0 + (eb_asset - 1.0) * eb_t)
            v_deseas = np.clip(vo / np.clip(s_eff, 0.15, 12.0), 1e-10, 0.04)

            first = ok_t & (~init)
            if first.any():
                vf[first] = v_deseas[first]
                vs[first] = v_deseas[first]
                init[first] = True
            upd = ok_t & (~first)
            if upd.any():
                af_u = af_by_slot[w][upd]
                as_u = as_by_slot[w][upd]
                vf[upd] = (1.0 - af_u) * vf[upd] + af_u * v_deseas[upd]
                vs[upd] = (1.0 - as_u) * vs[upd] + as_u * v_deseas[upd]
            seen[ok_t] += 1

    end_state = {
        "vf": vf.copy(),
        "vs": vs.copy(),
        "seen": seen.copy(),
        "init": init.copy(),
        "gk_sum_ref": gk_sum_ref.copy(),
        "gk_sum_gk": gk_sum_gk.copy(),
        "gk_eff_n": gk_eff_n.copy(),
    }
    return lv, lv_obs, end_state


def compute_forward_seasonal_integrals(
    grid_ts: np.ndarray,
    assets: Sequence[dict[str, Any]],
    seasonality: dict[str, Any],
    horizons: Sequence[int] = (24, 48, 288),
    *,
    cme_sunday_open: bool = True,
) -> dict[int, np.ndarray]:
    """Compute deterministic forward seasonal integral features `float32[T, A, 6]` per horizon H.

    Channels for each origin `t` integrating future bars `[t, t + H)`:
      0: `log_I_var_H`    = log(mean_{k=0..H-1} s_var(w_{t+k}) * macro_ev_fwd * earn_ev_fwd)
      1: `log_I_abs_H`    = log(mean_{k=0..H-1} s_abs(w_{t+k}) * macro_ev_fwd * earn_ev_fwd)
      2: `frac_us_cash_H` = fraction of `[t, t + H)` in NYSE cash session
      3: `frac_wknd_H`    = fraction of `[t, t + H)` in weekend session
      4: `max_macro_H`    = max_{k=0..H-1} macro_fwd[t + k]
      5: `max_earn_H`     = max_{k=0..H-1} earn_fwd[t + k, a]
    """
    ts_arr = np.asarray(grid_ts, dtype=np.int64)
    T = len(ts_arr)
    A = len(assets)
    h_list = [int(h) for h in horizons]
    if T == 0:
        return {h: np.zeros((0, A, 6), dtype=np.float32) for h in h_list}
    if not h_list:
        return {}

    h_max = max(h_list)
    # Deterministic calendar extension past T so final origins have full H-bar integrals
    tail_ts = ts_arr[-1] + np.arange(1, h_max + 1, dtype=np.int64) * STEP_NS
    ts_ext = np.concatenate([ts_arr, tail_ts])
    T_ext = len(ts_ext)

    s_var_map = seasonality.get("s_var") or {}
    s_abs_map = seasonality.get("s_abs") or {}
    mf_map = seasonality.get("macro_mult_fwd") or {}
    ef_map = seasonality.get("earn_mult_fwd") or {}
    exclude_unsched = bool(seasonality.get("exclude_unscheduled", True))

    groups = sorted({str(a["group"]) for a in assets})
    gid = np.array([groups.index(str(a["group"])) for a in assets], dtype=np.int64)
    G = len(groups)
    ones_curve = np.ones(N_WEEKLY_BINS, dtype=np.float64)
    sv_curves = np.stack([
        np.asarray(_lookup_group_curve(s_var_map, gn, ones_curve), dtype=np.float64)
        for gn in groups
    ], axis=0)  # [G, 2016]
    sa_curves = np.stack([
        np.asarray(_lookup_group_curve(s_abs_map, gn, ones_curve), dtype=np.float64)
        for gn in groups
    ], axis=0)  # [G, 2016]
    mf_vec = np.array([float(_lookup_group_curve(mf_map, gn, 1.0)) for gn in groups], dtype=np.float64)
    ef_vec = np.array([float(_lookup_group_curve(ef_map, gn, 1.0)) for gn in groups], dtype=np.float64)

    slots_ext = compute_ny_weekly_slot(ts_ext)
    is_cash_ext, is_wknd_ext = compute_ny_cash_and_weekend(ts_ext, cme_sunday_open=cme_sunday_open)
    symbols = [str(a["symbol"]) for a in assets]
    _, macro_fwd_ext, _, earn_fwd_ext = compute_asymmetric_event_pulses(
        ts_ext, symbols, exclude_unscheduled=exclude_unsched
    )

    # Group-level base seasonal + macro curves [T_ext, G]
    macro_ev_g = 1.0 + macro_fwd_ext[:, None].astype(np.float64) * (mf_vec[None, :] - 1.0)
    base_var_g = sv_curves[:, slots_ext].T * macro_ev_g  # [T_ext, G]
    base_abs_g = sa_curves[:, slots_ext].T * macro_ev_g  # [T_ext, G]

    cs_var_g = np.zeros((T_ext + 1, G), dtype=np.float64)
    cs_var_g[1:] = np.cumsum(base_var_g, axis=0)
    cs_abs_g = np.zeros((T_ext + 1, G), dtype=np.float64)
    cs_abs_g[1:] = np.cumsum(base_abs_g, axis=0)

    cs_cash = np.zeros(T_ext + 1, dtype=np.float64)
    cs_cash[1:] = np.cumsum(is_cash_ext.astype(np.float64))
    cs_wknd = np.zeros(T_ext + 1, dtype=np.float64)
    cs_wknd[1:] = np.cumsum(is_wknd_ext.astype(np.float64))

    # Sparse equity earnings delta prefix sums only for assets with non-zero earnings pulses
    earn_active_cols = [ai for ai in range(A) if np.any(earn_fwd_ext[:, ai] > 0.0)]
    cs_var_earn_delta: dict[int, np.ndarray] = {}
    cs_abs_earn_delta: dict[int, np.ndarray] = {}
    for ai in earn_active_cols:
        gi = int(gid[ai])
        em_excess = float(ef_vec[gi] - 1.0)
        if abs(em_excess) > 1e-9:
            e_fac = earn_fwd_ext[:, ai].astype(np.float64) * em_excess
            dv = np.zeros(T_ext + 1, dtype=np.float64)
            dv[1:] = np.cumsum(base_var_g[:, gi] * e_fac)
            da = np.zeros(T_ext + 1, dtype=np.float64)
            da[1:] = np.cumsum(base_abs_g[:, gi] * e_fac)
            cs_var_earn_delta[ai] = dv
            cs_abs_earn_delta[ai] = da

    out: dict[int, np.ndarray] = {}
    for H in h_list:
        inv_h = 1.0 / float(H)
        i_var_g = (cs_var_g[H : T + H] - cs_var_g[:T]) * inv_h  # [T, G]
        i_abs_g = (cs_abs_g[H : T + H] - cs_abs_g[:T]) * inv_h  # [T, G]

        i_var_a = i_var_g[:, gid].copy()  # [T, A]
        i_abs_a = i_abs_g[:, gid].copy()  # [T, A]
        for ai, dv in cs_var_earn_delta.items():
            i_var_a[:, ai] += (dv[H : T + H] - dv[:T]) * inv_h
        for ai, da in cs_abs_earn_delta.items():
            i_abs_a[:, ai] += (da[H : T + H] - da[:T]) * inv_h

        feat = np.zeros((T, A, 6), dtype=np.float32)
        feat[:, :, 0] = np.log(np.clip(i_var_a, 1e-4, 100.0)).astype(np.float32)
        feat[:, :, 1] = np.log(np.clip(i_abs_a, 1e-4, 100.0)).astype(np.float32)
        frac_cash = ((cs_cash[H : T + H] - cs_cash[:T]) * inv_h).astype(np.float32)
        frac_wknd = ((cs_wknd[H : T + H] - cs_wknd[:T]) * inv_h).astype(np.float32)
        max_macro = _sliding_window_max_1d(macro_fwd_ext, H, T)
        feat[:, :, 2] = frac_cash[:, None]
        feat[:, :, 3] = frac_wknd[:, None]
        feat[:, :, 4] = max_macro[:, None]
        for ai in earn_active_cols:
            feat[:, ai, 5] = _sliding_window_max_1d(earn_fwd_ext[:, ai], H, T)
        out[H] = feat
    return out
