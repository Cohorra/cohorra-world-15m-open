"""Smoke and unit tests for Cohorra-World-v2-Open standalone package."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import torch

from cohorra_world import (
    DEFAULT_GROUP_VARIANCE_SCALES,
    GroupVarianceCalibration,
    PUBLIC_CHANNELS_17,
    MarketWorldModel,
    apply_output_total_calibration,
    build_synthetic_context,
    compute_session_clock,
    load_open_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = REPO_ROOT / "weights"


def test_session_clock_holidays_halfdays_and_dst() -> None:
    # 1) Regular NYSE cash session (2026-11-25 15:00 UTC = 10:00 EST) -> is_us_cash=1, is_weekend=0
    # 2) Thanksgiving holiday (2026-11-26 15:00 UTC = 10:00 EST) -> is_us_cash=0
    # 3) Black Friday half-day before 13:00 EST (2026-11-27 17:30 UTC = 12:30 EST) -> is_us_cash=1
    # 4) Black Friday half-day after 13:00 EST (2026-11-27 18:30 UTC = 13:30 EST) -> is_us_cash=0
    # 5) Saturday weekend (2026-11-28 15:00 UTC) -> is_us_cash=0, is_weekend=1
    # 6) Summer EDT cash session (2026-07-06 14:00 UTC = 10:00 EDT) -> is_us_cash=1
    dts = [
        datetime(2026, 11, 25, 15, 0, tzinfo=timezone.utc),
        datetime(2026, 11, 26, 15, 0, tzinfo=timezone.utc),
        datetime(2026, 11, 27, 17, 30, tzinfo=timezone.utc),
        datetime(2026, 11, 27, 18, 30, tzinfo=timezone.utc),
        datetime(2026, 11, 28, 15, 0, tzinfo=timezone.utc),
        datetime(2026, 7, 6, 14, 0, tzinfo=timezone.utc),
    ]
    ts_ns = np.array([int(dt.timestamp() * 1e9) for dt in dts], dtype=np.int64)

    clk6 = compute_session_clock(ts_ns)
    assert clk6.shape == (6, 6)
    assert clk6.dtype == np.float32
    assert list(clk6[:, 0]) == [1.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    assert list(clk6[:, 1]) == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    np.testing.assert_allclose(clk6[:, 2] ** 2 + clk6[:, 3] ** 2, 1.0, atol=1e-5)
    np.testing.assert_allclose(clk6[:, 4] ** 2 + clk6[:, 5] ** 2, 1.0, atol=1e-5)

    clk8 = compute_session_clock(ts_ns, include_macro=True, include_boundary_30m=True)
    assert clk8.shape == (6, 8)
    assert clk8.dtype == np.float32
    np.testing.assert_allclose(clk8[:, :6], clk6, atol=1e-6)
    assert np.all(np.isfinite(clk8[:, 6:8]))


def test_variance_calibration_preserves_shape_and_correlation() -> None:
    rng = np.random.default_rng(123)
    assets = [
        {"symbol": "BTC", "label": "BTC", "group": "crypto_major"},
        {"symbol": "ETH", "label": "ETH", "group": "crypto_major"},
        {"symbol": "xyz:NVDA", "label": "NVDA", "group": "hip3_equity"},
        {"symbol": "xyz:GOLD", "label": "GOLD", "group": "hip3_commodity"},
    ]
    raw = rng.normal(0.0005, 0.002, size=(48, 24, 4)).astype(np.float64)
    cal = apply_output_total_calibration(raw, assets, DEFAULT_GROUP_VARIANCE_SCALES, zero_mean_2h=True)
    assert cal.shape == raw.shape

    cal_tot = cal.sum(axis=1)
    np.testing.assert_allclose(cal_tot.mean(axis=0), 0.0, atol=1e-12)

    raw_shape = raw - raw.sum(axis=1, keepdims=True) / 24.0
    cal_shape = cal - cal.sum(axis=1, keepdims=True) / 24.0
    np.testing.assert_allclose(cal_shape, raw_shape, atol=1e-12)

    corr_raw = np.corrcoef(raw.sum(axis=1).T)
    corr_cal = np.corrcoef(cal_tot.T)
    np.testing.assert_allclose(corr_cal, corr_raw, atol=1e-12)

    legacy = GroupVarianceCalibration.from_config(
        {"u6_calibration": {"zero_mean_2h": False, "group_scales": {"crypto_major": 1.2}}}
    )
    assert legacy.zero_mean_2h is False
    assert legacy.group_scales["crypto_major"] == 1.2


def test_tiny_model_forward_and_determinism() -> None:
    model = MarketWorldModel(
        n_assets=6,
        n_groups=2,
        c_total=17,
        c_target=3,
        horizon_steps=24,
        asset_group_ids=[0, 0, 0, 1, 1, 1],
        d_model=32,
        n_heads=4,
        enc_layers=1,
        dec_layers=1,
        mlp_ratio=2.0,
    ).eval()
    assert model.use_cond_shock is False
    assert tuple(model.ctx_in.weight.shape) == (32, 34)
    assert tuple(model.fut_in.weight.shape) == (32, 3)

    ctx_val = torch.randn(1, 32, 6, 17)
    ctx_mask = torch.ones(1, 32, 6, 17)
    fut_clock = torch.zeros(1, 24, 6)

    y1 = model.sample_trajectories(ctx_val, ctx_mask, n_samples=4, n_steps=4, seed=7, fut_clock=fut_clock)
    y2 = model.sample_trajectories(ctx_val, ctx_mask, n_samples=4, n_steps=4, seed=7, fut_clock=fut_clock)
    assert tuple(y1.shape) == (4, 24, 6, 3)
    assert torch.isfinite(y1).all()
    assert float((y1 - y2).abs().max().item()) == 0.0


def test_synthetic_context_masks_historical_oi() -> None:
    n_assets = 8
    ctx = build_synthetic_context(
        n_assets=n_assets,
        norm_mean=np.zeros((n_assets, 17), dtype=np.float32),
        norm_std=np.ones((n_assets, 17), dtype=np.float32),
        fallback_corr_chol=np.eye(n_assets, dtype=np.float32),
        mask_historical_oi=True,
        fut_clock_dim=8,
    )
    assert ctx.ctx_val.shape == (288, n_assets, 17)
    assert ctx.ctx_mask.shape == (288, n_assets, 17)
    assert ctx.fut_clock.shape == (24, 8)
    assert ctx.rolling_chol.shape == (n_assets, n_assets)

    oi_idx = PUBLIC_CHANNELS_17.index("log_oi_usd")
    oi_d1h_idx = PUBLIC_CHANNELS_17.index("oi_delta_1h")
    assert np.all(ctx.ctx_mask[:-1, :, oi_idx] == 0.0)
    assert np.all(ctx.ctx_mask[-1, :, oi_idx] == 1.0)
    assert np.all(ctx.ctx_mask[:, :, oi_d1h_idx] == 0.0)


@pytest.mark.skipif(not (WEIGHTS_DIR / "model_s100.safetensors").exists(), reason="Local v2 weights not staged")
def test_load_real_open_weights_and_smoke_simulate() -> None:
    bundle = load_open_model(WEIGHTS_DIR, device="cpu", verify_sha256=True)
    assert bundle.is_v2 is True
    assert len(bundle.models) == 4
    assert bundle.model.param_count() == 12_466_060
    assert bundle.model.c_total == 22
    assert bundle.model.use_cond_shock is False
    assert bundle.norm_mean.shape == (58, 17)
    assert bundle.norm_std.shape == (58, 17)
    assert np.all(np.isfinite(bundle.norm_mean))
    assert np.all(np.isfinite(bundle.norm_std)) and np.all(bundle.norm_std > 0.0)

    ctx = bundle.build_synthetic_context(seed=11, mask_historical_oi=True)
    res = bundle.simulate(
        ctx,
        n_samples=16,
        n_ode_steps=4,
        seed=11,
        portfolio={"BTC": 0.6, "ETH": 0.4},
    )
    assert res["version"] == "2.0.0"
    assert res["n_ensemble_seeds"] == 4
    assert len(res["assets"]) == 58
    for lbl, row in res["assets"].items():
        cones = row["cones_bp"]
        assert set(cones.keys()) == {"15m", "1h", "2h", "4h", "24h"}, f"Missing cones for {lbl}"
        for hn in ("15m", "1h", "2h", "4h", "24h"):
            c = cones[hn]
            vals = [c["q05"], c["q10"], c["q50"], c["q90"], c["q95"]]
            assert all(np.isfinite(v) for v in vals), f"Non-finite cone for {lbl} {hn}"
            assert c["q05"] <= c["q10"] <= c["q50"] <= c["q90"] <= c["q95"], (
                f"Non-monotone cone for {lbl} {hn}: {c}"
            )
    assert res["corr_matrix_2h"].shape == (58, 58)
    assert np.all(np.isfinite(res["corr_matrix_2h"]))
    assert res["portfolio"] is not None
    assert np.isfinite(res["portfolio"]["var90_2h_pct"])
    assert res["portfolio"]["cvar90_2h_pct"] >= res["portfolio"]["var90_2h_pct"] - 1e-6
