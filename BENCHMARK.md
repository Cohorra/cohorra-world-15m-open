# Cohorra-World-15M-Open — Val2 Benchmark Report

This document reports audited evaluation metrics on the **Val2 development split** (`2026-11-25 00:00 UTC` through `2026-11-29 12:00 UTC`, 32 non-overlapping 2-hour origins, 48 trajectories per origin, 58 Hyperliquid crypto + HIP-3 perpetuals). Val2 was re-used across development iterations and is **not** an unseen holdout.

---

## 1. Val2 Comparison (Including Calibrated Classical Baselines)

All models were evaluated on the exact same 32 Val2 origins, 48 samples, and scoring functions (`fair CRPS`, multivariate `Energy Score`, Scheuerer–Hamill `Variogram Score (p=0.5)`, `Cov80`, and `58×58` realized-vs-simulated 2h correlation MAE). Note that the neural checkpoints use **Val-fitted group variance calibration with 2h sample mean centering (`zero_mean_2h=True`)**; the top two classical reference rows below apply the **exact same Val-fitted calibration** to `HAR Corr-EWMA Student-t` and `FHS Bootstrap` for an apples-to-apples comparison. Every column header explicitly states `(lower is better)`, `(higher is better)`, or `(target 76.7%)`.

| Model | Params | Scope | World Index `(0–100, higher is better)` | CRPS 2h (bp) `(lower is better)` | CRPS 1h (bp) `(lower is better)` | Energy Score `(lower is better)` | Variogram p=0.5 `(lower is better)` | Cov80 `(target 76.7%)` | 58×58 Corr MAE `(lower is better)` | Block Corr MAE `(lower is better)` | Rollout Latency (ms) `(lower is better)` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HAR Corr-EWMA Student-t + group cal** *(Calibrated Classical Ref)* | 0 | Joint 58-asset | — | **52.81** | — | **4.0675** | — | — | 0.1626 | 0.1016 | 1.04 |
| **FHS Bootstrap + group cal** *(Calibrated Classical Ref)* | 0 | Joint 58-asset | — | 53.36 | — | — | — | — | 0.2429 | 0.2033 | **0.78** |
| **Cohorra-World-53M-Pro** *(Hosted API, + group cal)* | 53.5M | Joint 58-asset (29ch) | **89.7** | 53.58 | **33.35** | 4.3657 | **0.1129** | 78.6% | **0.1552** | **0.0941** | 2,574.9 |
| **Cohorra-World-15M-Open** *(This Repo, + group cal)* | **12.6M** | **Joint 58-asset (17ch)** | 88.8 | 53.65 | 33.80 | 4.3650 | **0.1129** | 80.0% | 0.1736 | 0.1211 | 969.9 |
| FHS Bootstrap *(Uncalibrated Classical)* | 0 | Joint 58-asset | 87.6 | 53.62 | 33.39 | 4.4115 | 0.1210 | **76.9%** | 0.2429 | 0.2033 | **0.78** |
| HAR Corr-EWMA Student-t *(Uncalibrated Classical)* | 0 | Joint 58-asset | 86.0 | 54.70 | 34.34 | 4.4400 | 0.1141 | 82.1% | 0.1626 | 0.1016 | 1.04 |
| Session Corr-EWMA Student-t *(Uncalibrated Classical)* | 0 | Joint 58-asset | 85.7 | 55.04 | 34.06 | 4.4629 | 0.1169 | 80.7% | 0.1631 | 0.1019 | 1.18 |
| Corr-EWMA Student-t *(Uncalibrated Classical)* | 0 | Joint 58-asset | 84.6 | 55.46 | 33.84 | 4.4997 | 0.1191 | 81.0% | 0.1626 | 0.1016 | 1.04 |
| Indep EWMA Gaussian *(Uncalibrated Classical)* | 0 | Univariate | 75.6 | 54.30 | 33.96 | 4.4980 | 0.1636 | 82.0% | 0.5987 | 0.5859 | 0.85 |
| Amazon Chronos-2 *(Zero-Shot)* | 119.5M | 58-var encoder / Marginal quantiles | 69.1 | 56.45 | 35.58 | 4.6671 | 0.1242 | 64.2% | 0.5987 | 0.5878 | 8.7 |
| Amazon Chronos-Bolt-Base *(Zero-Shot)* | 205.3M | Univariate / Marginal quantiles | 67.8 | 58.08 | 35.93 | 4.8664 | 0.1458 | 76.0% | 0.5988 | 0.5888 | 8.5 |
| Amazon Chronos-T5-Small *(Zero-Shot)* | 46.2M | Univariate paths | 59.1 | 59.11 | 38.53 | 4.8067 | 0.1270 | 49.1% | 0.5987 | 0.5891 | 289.0 |
| Tsinghua Kronos-Small *(Zero-Shot)* | 28.7M | Univariate OHLCVA paths | 28.6 | 71.01 | 42.45 | 5.9143 | 0.1408 | 47.6% | 0.5991 | 0.5870 | 30,331.5 |

*Note on parameter count:* The standalone `model.safetensors` artifact contains **`12,582,531`** learnable parameters, verified at exact **`0.000e+00`** fp32 output parity against the audited training checkpoint on 4 sampled Val2 origins. Neural latencies measured on a single GPU; classical baselines on CPU.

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

1. **Short Re-Used Development Split (4.5 days) & Calibrated Classical Baselines:** Val2 covers 4.5 calendar days (32 non-overlapping 2-hour windows, including US Thanksgiving + weekend sessions) and was re-used across development iterations rather than held out unseen. Paired day-block Diebold–Mariano tests carry a low-cluster warning. Importantly, when the exact same Val-fitted group variance calibration (`zero_mean_2h=True`) is applied to classical baselines, `HAR Corr-EWMA Student-t + group cal` scores **`52.81 bp`** CRPS / **`4.0675`** Energy Score and `FHS Bootstrap + group cal` scores **`53.36 bp`** — ahead of both `Cohorra-World-15M-Open` (`53.65 bp`) and `Cohorra-World-53M-Pro` (`53.58 bp`). `Cohorra-World-15M-Open` also statistically ties uncalibrated `FHS Bootstrap` (`p = 0.97`), statistically ties `53M-Pro` on Val2 (`p = 0.73` CRPS, `p = 0.95` Energy Score), and trails `HAR` on 58×58 correlation MAE (`0.1736` vs `0.1626`).
2. **Finite-Sample Mean Centering (`zero_mean_2h=True` at `S = 48`):** Subtracting the 2h Monte Carlo sample mean at `S = 48` shrinks finite-sample dispersion without a corresponding adjustment in `fair_sample_crps`, inflating apparent skill versus uncentered runs. For `HAR + group cal`, turning off centering (`zero_mean_2h=False`) raises Val2 CRPS from `52.81 bp` to `54.77 bp`, and raising sample count to `S = 512` with `zero_mean_2h=True` yields `53.55 bp`. Future walk-forward benchmarks will score every model and baseline at `S >= 256` under both centered and uncentered settings.
3. **External Foundation Model Scope:** `Amazon Chronos-2` was evaluated zero-shot with native **58-variate cross-asset encoder attention** per window, outputting 21 marginal quantiles (no cross-asset copula -> independent stratified draws). `Chronos-Bolt-Base`, `Chronos-T5-Small`, and `Kronos-Small` were evaluated zero-shot and univariate (independent per-asset marginals/paths). Thus all four external models' ~`0.60` Correlation MAE reflects their lack of a cross-asset copula by construction. Chronos-Bolt's 9-quantile `[0.1..0.9]` grid also incurs ~1.2–1.6% heavy-tail clamping penalty.
4. **Finite-Sample Coverage Target:** For `S = 48` ensemble trajectories, an ideal well-calibrated empirical `[q10, q90]` interval covers `80% × (S - 1) / (S + 1) = 76.7%` of observations.
5. **Calibration Split Separation:** Group variance scales (`crypto_alt: 1.15`, `crypto_major: 1.15`, `hip3_commodity: 0.85`, `hip3_equity: 1.05`, `hip3_index: 0.95`) were fitted strictly on the earlier Val split (`2026-11-19` to `2026-11-24`), with a 12-hour embargo before Val2.

---

## 5. Portfolio Risk Backtest (`Cohorra-World-15M-Open`, Val2)

Does the model's 2-hour portfolio loss range hold up? For each window we form portfolios from the simulated joint paths, take the 10% quantile of simulated portfolio return as the "one-in-ten worst case", and compare it with the realized return.

- **Windows:** 164 two-hour windows on Val2, one every 30 minutes (overlapping), 48 paths each. Same data boundary as above; the locked test split is untouched.
- **Portfolios:** five named books plus 300 random long-only and 300 random long-short portfolios over the 58 assets, weights rescaled to gross exposure 1.
- **Reference:** Uncalibrated `FHS Bootstrap` (the strongest *uncalibrated* classical baseline on marginal CRPS in Section 1; note that Val-calibrated `HAR Corr-EWMA Student-t + group cal` scores lower marginal CRPS at `52.81 bp` and is discussed in item 3 below).
- **Significance:** moving-block bootstrap 95% CI on the per-window score difference (block = 4 hours), because overlapping windows are autocorrelated.

| Portfolio set | Lower-tail breach, Open `(target ~10%)` | Lower-tail breach, FHS `(target ~10%)` | Portfolio CRPS, Open (bp) `(lower is better)` | Portfolio CRPS, FHS (bp) `(lower is better)` | CRPS diff vs FHS `(negative = Open better)` | 10% quantile loss diff vs FHS `(negative = Open better)` |
|---|---:|---:|---:|---:|---:|---:|
| 300 random long-only | 9.0% | 9.7% | 35.88 | 36.50 | -1.7% (n.s.) | -4.3% (n.s.) |
| 300 random long-short | 8.7% | 9.4% | 8.89 | 9.08 | **-2.1% (significant)** | **-2.6% (significant)** |
| Equal weight, all 58 | 7.9% | 11.0% | 34.71 | 35.34 | -1.8% (n.s.) | -4.7% (n.s.) |
| BTC 40 / ETH 25 / SOL 15 / NVDA 10 / GOLD 10 | 8.5% | 7.9% | 30.76 | 31.31 | -1.8% (n.s.) | -1.9% (n.s.) |
| Crypto majors, equal weight | 9.2% | 7.3% | 37.23 | 38.13 | -2.4% (n.s.) | -2.4% (n.s.) |
| Long majors / short alts | 1.8% | 1.8% | 10.06 | 10.24 | -1.8% (n.s.) | +5.1% (significant, FHS better) |
| Long HIP-3 equities / short majors | 3.0% | 3.7% | 13.67 | 13.76 | -0.6% (n.s.) | -1.0% (n.s.) |

**Reading the table**

1. **Calibration holds.** Across 600 random portfolios, realized 2-hour losses passed the model's one-in-ten worst case about 9% of the time.
2. **A small, consistent edge over the bootstrap.** Portfolio CRPS is 0.6% to 2.4% lower on every set. The difference is statistically clear only on the random long-short portfolios, where cross-asset structure matters most.
3. **Classical volatility models remain competitive on downside risk.** On long-only books, `HAR Corr-EWMA Student-t` posts a lower 10% quantile loss than both the bootstrap and this model (about 10% to 12% below the bootstrap, not statistically clear) by quoting wider loss ranges.
4. **Known asymmetry.** On long-only books the upper end of the model's range is wide: realized gains passed the 90% quantile about 4% of the time. On the two group-neutral books, lower-tail breaches are well under 10% for every method, this model included.
5. **Same caveat as Section 4.** This is 4.5 days of one market regime.

