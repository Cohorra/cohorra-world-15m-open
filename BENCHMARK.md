# Benchmarks: Cohorra-World-v2-Open (`v2.0.0`)

All evaluations below use **strictly out-of-sample (OOS) chronological splits**, identical window grids, `S = 256` trajectories per window, canonical `window-equal` proper scoring rules, and paired day-block HAC Diebold–Mariano tests (`overlap_lag = 3`, gap-aware Bochner-PSD Bartlett kernel). Zero in-sample live-adapted checkpoints are ever reported on historical crashes.

---

## 1. Cohorra Market World Index (`0–100`) & Live 58-Asset Hyperliquid Walk-Forward (Strictly OOS)

- **Split:** 3 chronological walk-forward folds (`Mid-Oct`, `Early-Nov`, `Late-Nov`), **`258` OOS windows across `23` independent days**, 12-hour embargoes between splits, 17 strictly public Hyperliquid channels for Open v2.
- **Exact target parity:** The frozen Dec 10, 2026 `Pro v2` baseline and `Open v2` share the exact same `359,136` target cells (`0` differing cells) and identical zero-move anchors (`CRPS = 81.90 bp`, `Energy = 6.6237`, `CorrMAE = 0.5083`, `Variogram = 0.7601`, `Cov80 target = 79.4%`).
- **Kronos-Small disclosure:** Included in the benchmark harness, but exceeded the 600-second latency budget at window `20/30` and was excluded from pooled averages.

### 1A. Cohorra Market World Index (`0–100`, Equal 25% Average of 4 Pillars, `258` Windows)

| Rank | Model | World Index `(0–100)` | Marginal `(25%)` | Joint `(25%)` | Structure `(25%)` | Calibration `(25%)` | CRPS 2h `(bp)` | Energy | Vario `p=0.5` | `58×58` CorrMAE | `Cov80` `(tgt 79.4%)` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **Cohorra-World Pro v2 (Dec 2026 baseline)** | **91.6** | **93.3** | **95.1** | **80.1** | 98.0 | **59.51** | **4.7779** | **0.1376** | **0.1105** | 77.8% |
| **#2** | **Cohorra-World-v2-Open (12.5M)** | **90.1** | 92.6 | 94.3 | 75.2 | **98.2** | 59.68 | 4.7951 | 0.1386 | 0.1593 | 78.0% |
| #3 | Cohorra-World Pro `v1` (+ cal)* | 87.2 | 88.0 | 90.8 | 72.3 | 97.6 | 60.78 | 4.8619 | 0.1512 | 0.1802 | 81.3% |
| #4 | HAR-X Corr-EWMA Student-t | 87.1 | 90.8 | 93.1 | 70.8 | 93.8 | 60.11 | 4.8182 | 0.1480 | 0.1977 | 84.3% |
| #5 | HAR Corr-EWMA Student-t | 87.0 | 90.8 | 92.8 | 70.8 | 93.5 | 60.12 | 4.8225 | 0.1487 | 0.1977 | 84.6% |
| #6 | Cohorra-World-15M-Open `v1` (+ cal)* | 86.2 | 87.6 | 90.0 | 70.0 | 97.2 | 60.89 | 4.8782 | 0.1569 | 0.1999 | 81.6% |
| #7 | FHS Bootstrap | 79.7 | 74.0 | 86.4 | 72.6 | 86.0 | 64.15 | 4.9484 | 0.1859 | 0.1540 | 68.3% |
| #8 | Amazon Chronos-2 (120M) | 67.7 | 74.2 | 69.0 | 38.3 | 89.2 | 64.09 | 5.2856 | 0.1772 | 0.5083 | 70.8% |
| #9 | Amazon Chronos-Bolt-Base (205M) | 59.6 | 54.1 | 54.5 | 38.1 | 91.8 | 68.93 | 5.5672 | 0.1814 | 0.5084 | 72.9% |
| #10 | Amazon Chronos-T5-Small (46M) | 56.2 | 56.9 | 64.8 | 38.8 | 64.2 | 68.24 | 5.3658 | 0.1705 | 0.5084 | 51.0% |

*\*Both v1 models (`Pro v1` and `15M-Open v1`) overlapped folds 0–1 of this split; on the strictly-OOS 54w Late-Nov fold, `Open v2` (`72.43 bp`) and the frozen Dec 2026 `Pro v2` baseline (`72.69 bp`) widen their margin over `Pro v1` (`73.42 bp`). Even against a longer-history HAR baseline on the same split (`0.1314` CorrMAE, Index `88.5`), the frozen `Pro v2` baseline cuts CorrMAE by `−15.9%` and improves 2h CRPS by `−0.67 bp`.*

> **Hosted `Cohorra-World Pro` vs. Frozen Dec 10, 2026 Paper Baseline:** The `Pro v2` rows in Tables 1A–1B reflect the **frozen Dec 10, 2026 58-market paper baseline** from the initial `v2.0.0` release, retained strictly for apples-to-apples historical parity on this 58-market split. The **live hosted `Cohorra-World Pro`** service on [Cohorra Desk](https://cohorra.com/suite) and the [Cohorra Data & World API](https://cohorra.com/data) now runs a substantially upgraded commercial generation — with larger model capacity, expanded multi-asset coverage, continuous live grading on the public scorecard, plus cross-asset What-If stress tests, Risk Briefs, Portfolio X-Ray, and post-cost hedging.

### 1B. Full Live Walk-Forward Proper-Scoring Table (`258` Windows, Ranked by 2h CRPS)

| Rank | Model | CRPS 2h (bp) | Δ vs HAR (bp) | CRPS 2h (z) | Energy | Variogram (p=0.5) | Log-Vol Score | 2σ Tail Brier | 58×58 CorrMAE | PIT-KS | Cov80 | Latency (ms) | Notes / Paired DM |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **#1** | **Cohorra-World Pro v2 (Dec 2026 baseline)** | **59.51** | **−0.61** | **0.5646** | **4.7779** | **0.1376** | **1.2040** | **0.1255** | **0.1105** | 0.0416 | 77.8% | — | `−0.17 bp` vs Open v2; `−15.9%` CorrMAE vs ext-HAR |
| **#2** | **Cohorra-World-v2-Open (4-seed)** | **59.68** | **−0.45** | **0.5664** | **4.7951** | **0.1386** | **1.2049** | **0.1188** | **0.1593** | **0.0394** | **78.0%** | **25.6** | `#1` open weights (`230×` faster than v1) |
| #3 | HAR-X Corr-EWMA Student-t | 60.11 | −0.01 | 0.5704 | 4.8182 | 0.1480 | 1.2871 | 0.0929 | 0.1977 | 0.0643 | 84.3% | — | Open v2 CI `[−0.82, −0.04]`, DM `p=0.063`, Vario `p<1e-4` |
| #4 | HAR Corr-EWMA Student-t | 60.12 | 0.00 | 0.5705 | 4.8225 | 0.1487 | 1.2845 | 0.0932 | 0.1977 | 0.0656 | 84.6% | — | Open v2 CI `[−0.87, −0.01]`, DM `p=0.083`, Vario `p<1e-4` |
| #5 | Cohorra-World Pro `v1` (cal) | 60.78 | +0.66 | 0.5765 | 4.8619 | 0.1512 | 1.2813 | 0.0559 | 0.1802 | 0.0543 | 81.3% | — | Prior flagship; Late-Nov 54w OOS `73.42 bp` |
| #6 | Cohorra-World-15M-Open `v1` (cal) | 60.89 | +0.77 | 0.5785 | 4.8782 | 0.1569 | 1.3604 | 0.0476 | 0.1999 | 0.0519 | 81.6% | 5,892.9 | Open v2 vs v1: `−1.21 bp`, DM `p=0.0003` |
| #7 | Amazon Chronos-2 (120M) | 64.09 | +3.97 | 0.6062 | 5.2856 | 0.1772 | 1.8570 | 0.0090 | 0.5083 | 0.0687 | 70.8% | 9.7 | Open v2 vs C2: `−4.41 bp`, DM `p=0.0022` |
| #8 | FHS Bootstrap | 64.15 | +4.03 | 0.6030 | 4.9484 | 0.1859 | >100 | 0.0291 | 0.1540 | 0.0736 | 68.3% | — | Open v2 vs FHS: `−4.47 bp`, DM `p<1e-4` |
| #9 | Amazon Chronos-T5-Small (46M) | 68.24 | +8.12 | 0.6486 | 5.3658 | 0.1705 | 8.1713 | 0.0123 | 0.5084 | 0.2019 | 51.0% | 1,605.8 | Open v2 vs T5: `−8.56 bp`, DM `p<1e-4` |
| #10 | Amazon Chronos-Bolt-Base (205M) | 68.93 | +8.81 | 0.6484 | 5.5672 | 0.1814 | 2.4599 | −0.0532 | 0.5084 | 0.1438 | 72.9% | 11.8 | Open v2 vs Bolt: `−9.26 bp`, DM `p<1e-4` |

### 1C. Strictly-OOS Late-Nov Fold (`54w`, Nov 23–27) & Mutually-OOS Slice (`30w`, Nov 25–27)

- **On Late-Nov (`54w`):** `Cohorra-World-v2-Open` scores **`72.43 bp / 0.5679 z`** and the frozen Dec 2026 `Pro v2` baseline scores **`72.69 bp / 0.5680 z`**, both ahead of `HAR-X` (`73.04 bp`), `HAR` (`73.10 bp`), `Pro v1` (`73.42 bp`), `15M-Open v1` (`73.61 bp`), and `Chronos-2` (`81.27 bp`).
- **On the 3-day mutually-OOS `Nov 25–27` slice (`30w`, unseen by both `v1` and `v2`):** `v2-Open` (`65.61 bp`, `CorrMAE 0.1323`, `PIT-KS 0.0478`) beats `v1` (`65.84 bp`), `HAR-X` (`65.78 bp`), `Chronos-2` (`67.06 bp`), `Chronos-Bolt` (`74.12 bp`), and `Chronos-T5` (`77.27 bp`), and is statistically tied with `HAR` on raw bp (`65.58 bp`, `p = 0.97`) while leading `CorrMAE` (`0.1323` vs `0.1445`), `PIT-KS` (`0.0478` vs `0.0809`), and `Cov80` (`81.6%` vs `87.3%`).

---

## 2. Historical 6-Year Crash Suite (Strictly Chronological OOS)

- **Split:** 6 historical liquidity shocks (`2022–2026`), **`1,836` strictly OOS windows across `153` independent days**, raw with zero post-hoc calibration.
- **Exact baseline parity:** `HAR` matched across comparator runs to `0.000 bp / 0.00000 z` on both `1,836w` (`82.45 bp / 0.6044 z`) and `288w` (`88.33 bp / 0.6246 z`).

### 2A. Full `1,836`-Window Pooled Comparison (Public Crypto Suite)

| Rank | Model | CRPS 2h (bp) | Δ vs HAR (bp) | CRPS 2h (z) | Energy (z) | 58×58 CorrMAE | Log-Vol Score | PIT-KS | Cov80 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **Cohorra-World-v2-Open (Raw OOS)** | **81.67** *(81.72 mix)* | **−0.78** | **0.5966** | **2.7417** | **0.0820** | **1.2084** | **0.0284** | 77.5% |
| #2 | HAR-X Corr-EWMA Student-t | 82.38 | −0.07 | 0.6046 | 2.7692 | 0.1310 | 1.2105 | 0.0581 | 84.1% |
| #3 | HAR Corr-EWMA Student-t | 82.45 | 0.00 | 0.6044 | 2.7709 | 0.1310 | 1.2193 | 0.0567 | 83.9% |
| #4 | FHS Bootstrap | 83.23 | +0.78 | 0.6074 | 2.7857 | 0.1518 | 170.66 | 0.0285 | 76.3% |
| #5 | Amazon Chronos-2 (120M, Zero-Shot) | 84.39 | +1.94 | 0.6188 | 2.9133 | 0.7884 | — | — | 72.0% |
| #6 | Amazon Chronos-Bolt-Base (205M, Zero-Shot) | 89.30 | +6.85 | 0.6568 | 3.0683 | 0.7889 | — | — | 73.5% |

- Paired DM (`1,836w`): vs. `HAR` **`-0.78 bp` (`p = 0.0033`)**, **`-0.00782 z` (`p = 4.5e-9`)**, Variogram **`-13.0%` (`p = 3.3e-48`)**; vs. `HAR-X` **`-0.71 bp` (`p = 0.0057`)**, **`-0.00799 z` (`p = 5.3e-9`)**; vs. `FHS` **`-1.56 bp` (`p = 0.0001`)**.
- Separately, on Cohorra's cross-asset institutional 6-year crash suite (`1,836w`, `153d`, raw), the frozen Dec 2026 `Pro v2` baseline scores **`60.90 bp / 0.5481 z`** vs. HAR `62.34 bp` (**`−1.45 bp`**, `p = 7.1e-29`, **`6/6` crashes won** in both raw `bp` and `z`).

### 2B. Per-Crash Breakdown (`1,836` Strictly-OOS Windows, Open v2)

| Crash Fold | OOS Window (UTC) | Windows | Open v2 CRPS (bp) | HAR CRPS (bp) | Δ vs HAR (bp / z) | Δ vs HAR-X (bp) | Δ Variogram vs HAR | CorrMAE (v2 vs HAR) | VR (15m–2h) | 4h / 24h Cov80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Luna '22** | 2022-05-02 – 2022-05-27 | 300 | **103.46** | 103.80 | **−0.33** / **−0.0034z** | −0.02 | **−20.9%** | **0.1269** vs 0.1970 | 0.985–0.998 | 77.7% / 75.5% |
| **FTX '22** | 2022-11-01 – 2022-11-26 | 300 | **94.94** | 96.80 | **−1.85** / **−0.0076z** | **−1.76** | **−10.9%** | **0.0889** vs 0.1624 | 0.985–0.996 | 81.4% / 76.5% |
| **SVB '23** | 2023-03-04 – 2023-03-29 | 300 | 68.57* | 67.96 | +0.61* / **−0.0147z** | +0.67* | **−15.4%** | **0.0584** vs 0.1093 | 0.985–0.998 | 73.4% / 68.4% |
| **Yen Carry '24** | 2024-07-27 – 2024-08-21 | 300 | **72.99** | 74.49 | **−1.50** / **−0.0113z** | **−1.45** | **−12.8%** | **0.1058** vs 0.1225 | 0.989–0.996 | 79.4% / 77.3% |
| **Tariffs '25** | 2025-03-27 – 2025-04-21 | 300 | **84.23** | 85.07 | **−0.84** / **−0.0041z** | **−0.90** | **−11.8%** | **0.1159** vs 0.1558 | 0.989–0.995 | 81.9% / 81.2% |
| **H1 '26** | 2026-05-07 – 2026-06-04 | 336 | **66.99** | 67.78 | **−0.79** / **−0.0062z** | **−0.82** | **−7.0%** | **0.0789** vs 0.0966 | 0.991–0.996 | 78.3% / 81.9% |
| **Pooled (153 d)** | **2022–2026 (6 crashes)** | **1,836** | **81.67** | **82.45** | **−0.78** / **−0.0078z** | **−0.71** | **−13.0%** | **0.0820** vs 0.1310 | **0.985–0.998** | **79.3% / 79.3%** |

*\*SVB '23 caveat: 2 extreme volatility days around the `ARB` listing (`2023-03-23/24`) lifted raw unweighted `bp`, while `v2-Open` won `21/25` days in `CRPS_z` (`-0.0147 z`) and reduced `CorrMAE` by `-46.6%`.*

### 2C. Matched `288`-Window Slice (`48w × 6` Crashes — Adding `v1 15M-Open` & `Chronos-T5-Small`)

| Model | CRPS 2h (bp) | CRPS 2h (z) | Energy (z) | 58×58 CorrMAE | Cov80 |
|---|---:|---:|---:|---:|---:|
| **Cohorra-World-v2-Open (OOS)** | 88.52 | **0.6194** | **2.7966** | **0.1299** | 75.3% |
| HAR-X Corr-EWMA Student-t | 88.09 | 0.6243 | 2.8071 | 0.1787 | 82.3% |
| HAR Corr-EWMA Student-t | 88.33 | 0.6246 | 2.8132 | 0.1787 | 82.1% |
| Amazon Chronos-2 (120M) | 89.33 | 0.6349 | 2.9555 | 0.8356 | 69.9% |
| FHS Bootstrap | 89.51 | 0.6306 | 2.8311 | 0.2036 | 73.5% |
| Cohorra-World-15M-Open `v1` (raw) | 90.05 | 0.6415 | 2.8535 | 0.1604 | 81.0% |
| Cohorra-World-15M-Open `v1` (cal) | 90.56 | 0.6443 | 2.8588 | 0.1604 | 85.5% |
| Amazon Chronos-Bolt-Base (205M) | 95.05 | 0.6783 | 3.1239 | 0.8358 | 71.1% |
| Amazon Chronos-T5-Small (46M) | 97.33 | 0.6983 | 3.1530 | 0.8348 | 48.0% |

*On the subsampled `288w` slice, `v2-Open` ranks `#1` in `CRPS_z`, Energy, and `CorrMAE`, while raw `bp` (`88.52` vs `HAR 88.33`, `p = 0.82`) reflects subsampling noise; the full `1,836w` split above is the authoritative test.*
