---
license: cc-by-nc-4.0
library_name: pytorch
pipeline_tag: time-series-forecasting
tags:
  - quantitative-finance
  - time-series
  - flow-matching
  - world-model
  - probabilistic-forecasting
  - hyperliquid
  - safetensors
  - pytorch
---

# Model Card — Cohorra-World-15M-Open (`v1.0.0`)

## 1. Model Overview

- **Model Name:** `Cohorra-World-15M-Open` (`v1.0.0`)
- **Developer:** Vestige LLC d/b/a Cohorra ([https://cohorra.com/data](https://cohorra.com/data))
- **Model Type:** Factored Spatio-Temporal Optimal-Transport Conditional Flow-Matching (OT-CFM) Transformer with 2nd-order Heun ODE integration and group-level variance calibration
- **Parameters:** `12,582,531` learnable parameters (`fp32` SafeTensors: `50,364,572 bytes` / `48.03 MiB`, `133` tensors including bundled `corr_chol`, `asset_group_ids`, `norm_mean`, `norm_std`)
- **Universe:** `58` Hyperliquid perpetual contracts (`30` crypto perpetuals + `28` HIP-3 `xyz:*` equities, indices, and commodities)
- **Context / Horizon:** `288 × 5-minute` bars (24 hours causal history) → `24 × 5-minute` bars (2 hours joint multi-asset future trajectories)
- **Licenses:** Dual-licensed — Code under **Apache 2.0** (`LICENSE-CODE`), Model Weights under **CC BY-NC 4.0** (`LICENSE-WEIGHTS`). Commercial rights and hosted 29-channel `Cohorra-World-53M-Pro` access are available via [https://cohorra.com/data](https://cohorra.com/data) (see `COMMERCIAL_LICENSE.md`).

---

## 2. Architecture Specification

| Hyperparameter | Value |
|---|---|
| `n_assets` / `n_groups` | `58` / `5` (`crypto_major`, `crypto_alt`, `hip3_equity`, `hip3_index`, `hip3_commodity`) |
| `c_total` / `c_target` | `17` input channels / `3` target channels (`log_ret_5m`, `parkinson_vol_5m`, `log_vol_usd`) |
| `d_model` / `n_heads` | `256` / `8` (1D RoPE along time axis, key-validity-masked cross-asset attention) |
| `enc_layers` / `dec_layers` | `4` Spatio-Temporal Encoder blocks / `5` AdaLN-Zero DiT Decoder blocks |
| `mlp_ratio` / `dropout` | `3.5` / `0.14` |
| `use_fut_clock` / `fut_clock_dim` | `True` / `6` (deterministic future NYSE/UTC session clock) |
| `use_cond_shock` | `False` (unconditional joint generative model) |
| Default ODE Sampling | `32` 2nd-order Heun steps, `48` trajectories, 14-day causal rolling shrinkage Cholesky prior |
| Group Variance Calibration (fitted on Val) | `zero_mean_2h: true`, scales `{crypto_alt: 1.15, crypto_major: 1.15, hip3_commodity: 0.85, hip3_equity: 1.05, hip3_index: 0.95}` |

---

## 3. Input Schema: Exact 17 Public Channels

All 17 input channels match Hyperliquid's public `/info` API schema (zero proprietary own-node microstructure inputs):

| # | Channel | Target? | Normalization | Public Hyperliquid Source |
|---:|---|:---:|---|---|
| 0 | `log_ret_5m` | Yes | Causal shifted `local_vol` (`[-12, 12]`) | `candleSnapshot` (`5m`) |
| 1 | `parkinson_vol_5m` | Yes | Train-split robust z-score | `candleSnapshot` (`5m`: `log(high / low)`) |
| 2 | `log_vol_usd` | Yes | Train-split robust z-score | `candleSnapshot` (`5m`: `log(vol_base * close + 1)`) |
| 3 | `funding_bp_8h` | No | Causal 7-day rolling robust z-score | `fundingHistory` + `metaAndAssetCtxs` |
| 4 | `log_rv_1m_5m` | No | Train-split robust z-score | `candleSnapshot` (`1m` realized volatility) |
| 5 | `basis_bp` | No | Causal 7-day rolling robust z-score | `fundingHistory` (`premium`) + live `markPx`/`oraclePx` |
| 6 | `log_oi_usd` | No | Causal 7-day rolling robust z-score | `metaAndAssetCtxs` (live `t0-1`) or optional OI history |
| 7 | `oi_delta_1h` | No | Train-split robust z-score | 1h delta of `log_oi_usd` (masked `obs_mask=0` if stateless) |
| 8 | `ret_1h` | No | Train-split robust z-score | 12-bar log return (split-guarded) |
| 9 | `ret_24h` | No | Train-split robust z-score | 288-bar log return (split-guarded) |
| 10 | `local_vol_log` | No | Train-split robust z-score | Causal 1h/6h EWMA blending 70% 1m RV + 30% 5m `r²` |
| 11–16 | `is_us_cash`, `is_weekend`, `tod_sin`, `tod_cos`, `dow_sin`, `dow_cos` | No | Bounded native `[0, 1]` / `[-1, 1]` | Deterministic 2026–2028 NYSE/UTC session clock |

---

## 4. Training Data Provenance & Clean-Room Disclosure

- **Chronological Splits (with 12-hour embargoes):**
  - **Train:** `2026-06-05 00:00 UTC` → `2026-11-18 12:00 UTC` (model weights and static `[58, 17]` train normalization stats fitted strictly inside train)
  - **Val (model selection & variance calibration):** `2026-11-19 00:00 UTC` → `2026-11-24 12:00 UTC`
  - **Val2 (reported development split):** `2026-11-25 00:00 UTC` → `2026-11-29 12:00 UTC` *(re-used across development iterations; not an unseen holdout)*
  - **Locked Test (`2026-11-30+`):** Untouched during all training, calibration, export, and validation steps.
- **Training Inputs & Coverage:** Historical training series were built from Cohorra's recorded Hyperliquid node bars and state contexts (`hl_node_bars_1m`, `hl_state_contexts`), restricted strictly to the 17 public Hyperliquid `/info` API-schema channels listed above (zero proprietary own-node microstructure channels). Seventeen of the 58 assets (newer crypto alts) have recorded history beginning `2026-11-07` rather than `2026-06-05` and are masked with `obs_mask = 0` prior to availability. Live inference runs 100% standalone against Hyperliquid's public `/info` REST endpoint.
- **Clean-Room Weight Parity:** The released SafeTensors file is an exact tensor-for-tensor export of the audited training checkpoint, verified at **`0.000e+00`** maximum absolute output difference in `fp32` on 4 sampled Val2 origins.

---

## 5. Val2 Evaluation & Missing-Historical-OI Ablation

Hyperliquid's public `/info` endpoint provides live instantaneous `openInterest` via `metaAndAssetCtxs`, but does not expose historical open-interest candles. In stateless live inference (`public_hl.py`), `log_oi_usd` is populated at the latest bar `t0 - 1` while historical `log_oi_usd` (`< t0 - 1`) and `oi_delta_1h` are masked with `obs_mask = 0`.

We ran an exact 32-window Val2 ablation comparing full historical OI vs. stateless public-API OI masking (identical seeds, 48 samples, 32 Heun steps, variance-calibrated):

| Val2 Setting (32 Windows, 58 Assets) | CRPS 2h (bp) `(lower is better)` | CRPS 1h (bp) `(lower is better)` | CRPS_z `(lower is better)` | Energy Score `(lower is better)` | Variogram p=0.5 `(lower is better)` | Cov80 `(target 76.7%)` | 58×58 Corr MAE `(lower is better)` | Block Corr MAE `(lower is better)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full 17-ch (Historical OI supplied)** | `53.64` | `33.80` | `0.5829` | `4.3650` | `0.1129` | `80.0%` | `0.1736` | `0.1211` |
| **Stateless Public `/info` (Historical OI masked)** | `53.64` | `33.80` | `0.5829` | `4.3648` | `0.1130` | `80.1%` | `0.1740` | `0.1217` |
| **Delta (Stateless − Full)** | **`+0.00`** | **`+0.00`** | **`+0.0000`** | **`-0.0002`** | **`+0.0001`** | **`+0.1%`** | **`+0.0004`** | **`+0.0006`** |

*(Note: `53.64 bp` here is pure `fp32` evaluation; the `53.65 bp` figure in `BENCHMARK.md` reflects `bf16` autocast GPU benchmarking — a `0.01 bp` numerical rounding difference.)*

Stateless public `/info` inference incurs effectively zero accuracy loss (`0.00 bp` CRPS, `-0.0002` Energy Score, `+0.0004` Corr MAE).

See [BENCHMARK.md](BENCHMARK.md) for the full 11-model Val2 comparison table, per-group breakdown, and auxiliary channel skill (`+19.24%` on `parkinson_vol_5m`, `+8.03%` on `log_vol_usd`).

---

## 6. Limitations & Intended Use

- **Intended Use:** Academic quantitative finance research, probabilistic multi-asset risk modeling, non-commercial prototyping, and open benchmarking of generative time-series models.
- **Out-of-Scope / Commercial Use:** Prohibited under `CC BY-NC 4.0` without a separate commercial license (see `COMMERCIAL_LICENSE.md`).
- **Known Limitations:**
  - Trained on a 5.5-month regime (June–November 2026); structural market shifts, novel contract listings, extreme black-swan shocks, or exchange outages can fall outside the training distribution.
  - HIP-3 equity/index contracts exhibit lower weekend liquidity and different volatility regimes around US cash open/close and earnings events.
  - Val2 spans 4.5 days (`32` non-overlapping 2-hour windows, including US Thanksgiving + weekend sessions) and was re-used during development rather than kept as an unseen holdout. On Val2, `Cohorra-World-15M-Open` (`53.65 bp`) does not beat calibrated classical baselines (`HAR Corr-EWMA Student-t + group cal`: `52.81 bp` / Energy Score `4.0675`; `FHS Bootstrap + group cal`: `53.36 bp`), statistically ties uncalibrated `FHS Bootstrap` (`p = 0.97`) and `Cohorra-World-53M-Pro` (`p = 0.73` CRPS, `p = 0.95` Energy Score), and trails `HAR` on 58×58 correlation MAE (`0.1736` vs `0.1626`). See [BENCHMARK.md](BENCHMARK.md) for full calibrated baseline comparisons and finite-sample centering caveats.
  - This open checkpoint is unconditional (`use_cond_shock=False`). Hosted interactive What-If stress-testing in `Cohorra-World-53M-Pro` applies analytical Multivariate Student-t (`df=5`) Block Schur-Complement conditioning over the unconditional 2-hour path distribution with path-consistent 6σ single-shock and joint Mahalanobis clamping (not trained conditional `use_cond_shock` inference). Pro differentiation is product capabilities: live 5-minute freshness, interactive What-If contagion, and portfolio tail VaR/CVaR.

---

## 7. Important Financial & Regulatory Disclaimer

`Cohorra-World-15M-Open` and all associated code, weights, scripts, and documentation are provided by Vestige LLC d/b/a Cohorra **strictly for educational and non-commercial quantitative research purposes**. Nothing in this repository or generated by this model constitutes investment, trading, financial, legal, or tax advice, nor a recommendation or solicitation to buy, sell, or hold any cryptocurrency, perpetual futures contract, equity, commodity, or derivative. Vestige LLC d/b/a Cohorra is **not** a registered investment adviser (RIA), broker-dealer, commodity trading advisor (CTA), or commodity pool operator (CPO). Model outputs are synthetic probabilistic scenario simulations — not forecasts or guarantees of future market behavior. Trading leveraged perpetual futures involves substantial risk of rapid and total loss of capital. All code and model weights are provided **"AS IS"**, without warranty of any kind, express or implied, including warranties of merchantability, fitness for a particular purpose, accuracy, or non-infringement. In no event shall Vestige LLC d/b/a Cohorra or its contributors be liable for any direct, indirect, incidental, consequential, or trading losses arising from the use of this software or model.
