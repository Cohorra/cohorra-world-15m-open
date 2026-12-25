# Model Card: Cohorra-World-v2-Open (`v2.0.0`)

## Model Summary

**Cohorra-World-v2-Open** is an open-weight **12.5M-parameter** (per seed, 4-seed ensemble) multi-asset financial market world model that generates coherent joint return paths (`15m / 1h / 2h`) and analytical probability cones (`4h / 24h`) across **58 Hyperliquid crypto and HIP-3 equity/index/commodity perpetuals** using strictly public market data.

| Field | Value |
|---|---|
| **Model Name** | `Cohorra-World-v2-Open` (release `v2.0.0` of `cohorra-world-15m-open`) |
| **Developer** | Vestige LLC d/b/a Cohorra |
| **Parameters** | `12,466,060` (`12.47M`, rounded `12.5M`) learnable parameters per seed (`4`-seed ensemble: `s100, s200, s300, s400`) |
| **Format** | Lossless `fp32` SafeTensors (`4 × 49.90 MB`, zero pickle) + `config.json` + `SHA256SUMS.txt` |
| **Code License** | Apache License 2.0 ([LICENSE-CODE](LICENSE-CODE)) |
| **Weights License** | CC BY-NC 4.0 ([LICENSE-WEIGHTS](LICENSE-WEIGHTS)) — non-commercial research & education |
| **Universe** | 58 assets: 5 crypto majors, 25 crypto alts, 5 HIP-3 indices, 19 HIP-3 equities, 4 HIP-3 commodities |
| **Input Schema** | `288 × 5m` (24-hour) context across 17 strictly public channels + 8-dim NYSE/UTC session clock |
| **Output Horizons** | Joint `24 × 5m` (`15m`, `1h`, `2h`) trajectories + analytical Student-t `4h` & `24h` cones |

---

## Key Upgrades from v1.0.0

1. **Multi-Regime Public Training Data (2020–2026):**
   - Trained exclusively on 6 years of strictly public historical spot, perpetual, and implied-volatility market data spanning six distinct liquidity shocks (`Luna '22`, `FTX '22`, `SVB '23`, `Yen Carry '24`, `Tariffs '25`, `H1 '26`), then adapted to the 58-asset Hyperliquid + HIP-3 universe strictly on 17 public `/info`-compatible channels (zero proprietary exchange feeds).
2. **Direct Single-Pass Joint 58-Asset Generation (230× Faster than v1):**
   - Replaces iterative multi-step ODE sampling on channel-0 returns with direct joint multi-asset path generation and stratified sampling, cutting warmed GPU core 4-seed `S=256` rollout latency from `5,892.9 ms` (`v1`) to **`25.6 ms`** (`12.3 ms` single-seed `S=256`, **`6.4 ms`** single-seed `S=64`) on pre-built context tensors in the benchmark harness. End-to-end `bundle.simulate()` wall time across all 4 seeds (including tensor prep, analytical `4h/24h` cone computation, quantile/correlation post-processing, and portfolio risk metrics) measures `~42–44 ms` on GPU (see verification below).
3. **Tighter Cross-Asset Correlation & Heavy-Tail Calibration:**
   - Captures time-varying 58×58 cross-asset co-movement and asymmetric downside stress dynamics, cutting `58×58` `CorrMAE` by `19.4%–37.4%` vs. `HAR` and delivering `2.5×` stronger 2σ Tail Brier Skill than `v1` (`13×` `Chronos-2`).
4. **Calibrated Multi-Horizon Cones (`15m / 1h / 2h / 4h / 24h`):**
   - Outputs coherent intraday trajectories (`15m`, `1h`, `2h`) alongside analytical `4h` and `24h` probability cones (`79.3% / 79.3%` 80%-interval coverage across the 6-year crash suite).
5. **SafeTensors Export & Numerical Parity:**
   - Ships strictly as inference-only code with zero pickle execution and verified `fp32` SafeTensors export parity across all 4 seeds (`head_max_abs_diff = 0.000e+00`, `traj_max_abs_diff <= 1.91e-6`).

---

## Input Channels (17 Strictly Public Channels)

| # | Channel | Description | Normalization |
|---:|---|---|---|
| 0 | `log_ret_5m` | 5-minute log return | Divided by causal local volatility |
| 1 | `parkinson_vol_5m` | 5-minute high-low log range | Robust median/MAD z-score |
| 2 | `log_vol_usd` | `log(quote_volume_usd + 1)` | Robust median/MAD z-score |
| 3 | `funding_bp_8h` | 8-hour equivalent funding rate (bp) | Causal 7-day rolling median/MAD z-score |
| 4 | `log_rv_1m_5m` | Log 5m realized volatility from 1m candles | Robust median/MAD z-score |
| 5 | `basis_bp` | Mark-vs-oracle basis/premium (bp) | Causal 7-day rolling median/MAD z-score |
| 6 | `log_oi_usd` | `log(open_interest_usd + 1)` | Causal 7-day rolling median/MAD z-score *(live bar only via public `/info`)* |
| 7 | `oi_delta_1h` | 1-hour log OI change | Robust median/MAD z-score *(masked when historical OI unavailable)* |
| 8 | `ret_1h` | Trailing 1-hour log return | Robust median/MAD z-score |
| 9 | `ret_24h` | Trailing 24-hour log return | Robust median/MAD z-score |
| 10 | `local_vol_log` | Log causal local volatility | Robust median/MAD z-score |
| 11–16 | `is_us_cash`, `is_weekend`, `tod_sin/cos`, `dow_sin/cos` | Deterministic NYSE & UTC session clock | Bounded |

*Historical Open Interest nuance:* Hyperliquid's stateless public `/info` endpoint exposes instantaneous live open interest via `metaAndAssetCtxs`, not historical OI candles. In default stateless live mode, `log_oi_usd` is populated at the latest bar `t0 - 1` and earlier OI bars plus `oi_delta_1h` are cleanly masked with `obs_mask = 0`.

---

## Standalone Live Public API Verification

All four exported checkpoints were verified end-to-end against live `https://api.hyperliquid.xyz/info` (`58/58` assets observed, zero private files):
- All 58 assets produced finite, strictly monotone (`q05 <= q10 <= q50 <= q90 <= q95`) probability cones across `15m`, `1h`, `2h`, `4h`, and `24h`.
- End-to-end 4-seed GPU `bundle.simulate()` wall time (including context tensorization, 4-seed rollout + analytical `4h`/`24h` cones, SciPy/NumPy quantile & correlation assembly, and portfolio VaR/CVaR): **`41.9 ms`** (`S=64`) / **`43.9 ms`** (`S=256`) — compared to **`25.6 ms`** warmed GPU core rollout latency alone in the benchmark harness above.

---

## Limitations & Intended Use

- **Intended use:** Non-commercial quantitative risk research, scenario simulation, correlation stress-testing, and academic benchmarking.
- **Not investment advice:** Outputs are probabilistic risk simulations, not directional trading signals or financial advice.
- **Sample-size transparency:** While the 6-year historical crash suite spans `153` unseen days (`1,836` windows, `p = 0.0033` bp / `p = 4.5e-9` z vs. `HAR`), the live Hyperliquid walk-forward split covers `23` unseen days (`258` windows), where CRPS margin vs. `HAR-X`/`HAR` (`-0.43 / -0.45 bp`) has bootstrap 95% CIs excluding zero and HAC DM `p = 0.063 / 0.083`, while cross-asset Variogram improvement is strongly significant (`p < 1e-4`).
- **Extreme listing-day spikes:** Unweighted raw bp CRPS can be sensitive to newly listed single-asset volatility spikes (e.g., `ARB` launch during `SVB '23`, where `v2-Open` won `21/25` days in `CRPS_z` at `-0.0147 z` while trailing `+0.61 bp` in raw bp).

## Data Attribution

- Historical Hyperliquid market fill archives used in open research pipelines incorporate data from **Hydromancer**, licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
