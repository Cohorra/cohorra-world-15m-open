# Cohorra-World-15M-Open — Val2 Benchmark Report

This document reports audited evaluation metrics on the **Val2 development holdout split** (`2026-11-25 00:00 UTC` through `2026-11-29 12:00 UTC`, 32 non-overlapping 2-hour origins, 48 trajectories per origin, 58 Hyperliquid crypto + HIP-3 perpetuals).

---

## 1. Full 11-Model Val2 Comparison

All 11 models were evaluated on the exact same 32 Val2 origins, 48 samples, and scoring functions (`fair CRPS`, multivariate `Energy Score`, Scheuerer–Hamill `Variogram Score (p=0.5)`, `Cov80`, and `58×58` realized-vs-simulated 2h correlation MAE). Every column header explicitly states `(lower is better)`, `(higher is better)`, or `(target 76.7%)`.

| Model | Params | Scope | World Index `(0–100, higher is better)` | CRPS 2h (bp) `(lower is better)` | CRPS 1h (bp) `(lower is better)` | Energy Score `(lower is better)` | Variogram p=0.5 `(lower is better)` | Cov80 `(target 76.7%)` | 58×58 Corr MAE `(lower is better)` | Block Corr MAE `(lower is better)` | Rollout Latency (ms) `(lower is better)` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Cohorra-World-53M-Pro** *(Hosted API)* | 53.5M | Joint 58-asset (29ch) | **89.7** | **53.58** | **33.35** | 4.3657 | **0.1129** | 78.6% | **0.1552** | **0.0941** | 2,574.9 |
| **Cohorra-World-15M-Open** *(This Repo)* | **12.6M** | **Joint 58-asset (17ch)** | 88.8 | 53.65 | 33.80 | **4.3650** | **0.1129** | 80.0% | 0.1736 | 0.1211 | 969.9 |
| FHS Bootstrap *(Classical)* | 0 | Joint 58-asset | 87.6 | 53.62 | 33.39 | 4.4115 | 0.1210 | **76.9%** | 0.2429 | 0.2033 | **0.78** |
| HAR Corr-EWMA Student-t *(Classical)* | 0 | Joint 58-asset | 86.0 | 54.70 | 34.34 | 4.4400 | 0.1141 | 82.1% | 0.1626 | 0.1016 | 1.04 |
| Session Corr-EWMA Student-t *(Classical)* | 0 | Joint 58-asset | 85.7 | 55.04 | 34.06 | 4.4629 | 0.1169 | 80.7% | 0.1631 | 0.1019 | 1.18 |
| Corr-EWMA Student-t *(Classical)* | 0 | Joint 58-asset | 84.6 | 55.46 | 33.84 | 4.4997 | 0.1191 | 81.0% | 0.1626 | 0.1016 | 1.04 |
| Indep EWMA Gaussian *(Classical)* | 0 | Univariate | 75.6 | 54.30 | 33.96 | 4.4980 | 0.1636 | 82.0% | 0.5987 | 0.5859 | 0.85 |
| Amazon Chronos-2 *(Zero-Shot)* | 119.5M | 58-var encoder / Marginal quantiles | 69.1 | 56.45 | 35.58 | 4.6671 | 0.1242 | 64.2% | 0.5987 | 0.5878 | 8.7 |
| Amazon Chronos-Bolt-Base *(Zero-Shot)* | 205.3M | Univariate / Marginal quantiles | 67.8 | 58.08 | 35.93 | 4.8664 | 0.1458 | 76.0% | 0.5988 | 0.5888 | 8.5 |
| Amazon Chronos-T5-Small *(Zero-Shot)* | 46.2M | Univariate paths | 59.1 | 59.11 | 38.53 | 4.8067 | 0.1270 | 49.1% | 0.5987 | 0.5891 | 289.0 |
| Tsinghua Kronos-Small *(Zero-Shot)* | 28.7M | Univariate OHLCVA paths | 28.6 | 71.01 | 42.45 | 5.9143 | 0.1408 | 47.6% | 0.5991 | 0.5870 | 30,331.5 |

*Note on parameter count:* The standalone `model.safetensors` artifact contains **`12,582,531`** learnable parameters, verified at exact **`0.000e+00`** fp32 output parity against the audited training checkpoint. Neural latencies measured on a single GPU; classical baselines on CPU.

---

## 2. Per-Asset-Group & Session Breakdown (`Cohorra-World-15M-Open`, Val2)

| Group | Assets | CRPS 2h (bp) `(lower is better)` | CRPS_z `(lower is better)` | Cov80 `(target 76.7%)` |
|---|---:|---:|---:|---:|
| `crypto_major` | 5 | 45.96 | 0.6138 | 85.6% |
| `crypto_alt` | 25 | 69.03 | 0.6004 | 84.1% |
| `hip3_equity` | 19 | 42.15 | 0.5684 | 75.9% |
| `hip3_index` | 5 | 56.94 | 0.6303 | 64.2% |
| `hip3_commodity` | 4 | 20.44 | 0.4258 | 84.3% |

| Session | Windows | CRPS 2h (bp) `(lower is better)` | CRPS_z `(lower is better)` | Energy Score `(lower is better)` |
|---|---:|---:|---:|---:|
| Weekday | 20 | 64.72 | 0.6195 | 5.1433 |
| Weekend | 12 | 35.59 | 0.5154 | 3.0680 |

---

## 3. Auxiliary Channel Forecast Skill (Val2)

In addition to 5-minute log returns, `Cohorra-World-15M-Open` jointly predicts 5-minute Parkinson volatility and log USD volume over the 2-hour horizon:

| Target Channel | Model CRPS `(lower is better)` | Best Probabilistic Baseline CRPS `(lower is better)` | Skill vs Best Baseline `(higher is better)` |
|---|---:|---:|---:|
| `parkinson_vol_5m` | **0.4581** | 0.5672 *(Prob. Persistence)* | **+19.24%** |
| `log_vol_usd` | **0.5368** | 0.5837 *(Prob. Persistence)* | **+8.03%** |

---

## 4. Honest Methodology & Statistical Disclosures

1. **Short Val2 Holdout (4.5 days):** Val2 covers 4.5 calendar days (32 non-overlapping 2-hour windows). Paired day-block Diebold–Mariano tests carry a low-cluster warning. On univariate 2h CRPS, `Cohorra-World-15M-Open` statistically ties `FHS Bootstrap` (`53.65` vs `53.62 bp`, `p = 0.97`) while posting point-estimate improvements on all multivariate joint metrics: Energy Score (`4.3650` vs `4.4115`, `p = 0.37`), Variogram (`0.1129` vs `0.1210`, `p = 0.073`), and 58×58 Correlation MAE (`0.1736` vs `0.2429`).
2. **External Foundation Model Scope:** `Amazon Chronos-2` was evaluated zero-shot with native **58-variate cross-asset encoder attention** per window, outputting 21 marginal quantiles (no cross-asset copula -> independent stratified draws). `Chronos-Bolt-Base`, `Chronos-T5-Small`, and `Kronos-Small` were evaluated zero-shot and univariate (independent per-asset marginals/paths). Thus all four external models' ~`0.60` Correlation MAE reflects their lack of a cross-asset copula by construction. Chronos-Bolt's 9-quantile `[0.1..0.9]` grid also incurs ~1.2–1.6% heavy-tail clamping penalty.
3. **Finite-Sample Coverage Target:** For `S = 48` ensemble trajectories, an ideal well-calibrated empirical `[q10, q90]` interval covers `80% × (S - 1) / (S + 1) = 76.7%` of observations.
4. **Calibration Split Separation:** U6 group variance scales (`crypto_alt: 1.15`, `crypto_major: 1.15`, `hip3_commodity: 0.85`, `hip3_equity: 1.05`, `hip3_index: 0.95`) were fitted strictly on the earlier Val split (`2026-11-19` to `2026-11-24`), with a 12-hour embargo before Val2.
