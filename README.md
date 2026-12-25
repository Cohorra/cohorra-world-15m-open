---
license: cc-by-nc-4.0
library_name: pytorch
pipeline_tag: time-series-forecasting
tags:
  - time-series-forecasting
  - probabilistic-forecasting
  - finance
  - quantitative-finance
  - world-model
  - crypto
  - equities
  - safetensors
---

# Cohorra-World-v2-Open (`cohorra-world-15m-open` v2.0.0)

![Cohorra Market World Index: Pro v2 (91.6) and Open v2 (90.1) head-to-head vs. v1, classical baselines, and open-weight TSFMs.](assets/world_index_card.png)

![Cohorra-World-v2-Open: Same-split out-of-sample Δ 2h CRPS vs. HAR across live 58-asset Hyperliquid and 6 historical market crashes.](assets/launch_card.png)

**Open-weight 12.5M-parameter (4-seed ensemble) multi-asset financial market world model for 58 Hyperliquid crypto and HIP-3 perpetuals.**

- **58 assets jointly modeled:** 5 crypto majors, 25 crypto alts, 5 HIP-3 equity indices, 19 HIP-3 single-name equities, and 4 HIP-3 commodities (`xyz:*`).
- **100% public market data:** Trained strictly on public historical spot, perpetual, and implied-volatility feeds (2020–2026) and the public Hyperliquid `/info` API — **17 public channels**, zero proprietary exchange feeds.
- **#1 open-weight model on the Cohorra Market World Index (`90.1 / 100`):** Beats our prior flagship (`Pro v1`, `87.2`), `HAR-X` (`87.1`), `HAR` (`87.0`), `15M-Open v1` (`86.2`), `FHS` (`79.7`), and `Amazon Chronos-2` (`67.7`), right behind the frozen Dec 10, 2026 `Cohorra-World Pro v2` paper baseline (`91.6`) on the same 58-market split.
- **Multi-horizon joint forecasts (`15m / 1h / 2h / 4h / 24h`) at 230× v1 speed:** **`25.6 ms`** for a 4-seed `S=256` 58-asset joint rollout (**`6.4 ms`** single-seed at `S=64`, vs. `5,893 ms` in v1) with calibrated `4h / 24h` probability cones and `19%–37%` tighter `58×58` cross-asset correlation error than HAR.
- **Safe, lossless SafeTensors weights:** Four `fp32` SafeTensors checkpoints (`model_s100.safetensors`–`model_s400.safetensors`, `49.9 MB` each, zero pickle) with bundled `[58, 17]` normalization statistics, `[58, 58]` fallback correlation Cholesky factor, inference calibration tables in `config.json`, and SHA-256 verification.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/Cohorra/cohorra-world-15m-open.git
cd cohorra-world-15m-open
pip install -e .
```

### 2. Download `v2.0.0` Weights

From [Hugging Face](https://huggingface.co/Cohorra/Cohorra-World-15M-Open) (`config.json` and `SHA256SUMS.txt` already ship in `./weights/`):

```bash
pip install -U huggingface_hub
hf download Cohorra/Cohorra-World-15M-Open \
  model_s100.safetensors model_s200.safetensors model_s300.safetensors model_s400.safetensors \
  --local-dir weights
```

Or download the four `model_s*.safetensors` files from the [v2.0.0 GitHub Release](https://github.com/Cohorra/cohorra-world-15m-open/releases/tag/v2.0.0) into `./weights/`. The loader verifies every SHA-256 checksum on load. Legacy `v1.0.0` (`model.safetensors`) weights remain supported automatically.

### 3. Run a Live 58-Asset Multi-Horizon Forecast (1 Command)

Fetches live public 1m/5m candles, funding history, and `metaAndAssetCtxs` (including `dex="xyz"` HIP-3) directly from `https://api.hyperliquid.xyz/info`, builds the 17-channel context, and prints `15m / 1h / 2h / 4h / 24h` probability cones plus joint portfolio VaR/CVaR:

```bash
python examples/simulate_58_assets.py --weights ./weights
```

For a fast zero-network offline smoke test on CPU:

```bash
python examples/simulate_58_assets.py --weights ./weights --synthetic --samples 64
```

### 4. Python API

```python
from cohorra_world import load_open_model

bundle = load_open_model("./weights", device="auto")  # CPU, CUDA, or Apple Silicon MPS
context = bundle.fetch_live_context()                 # Live public https://api.hyperliquid.xyz/info
result = bundle.simulate(
    context,
    n_samples=256,  # Or n_samples=64 for ultra-low latency (~6 ms single-seed GPU)
    seed=42,
    portfolio={"BTC": 0.40, "ETH": 0.25, "SOL": 0.15, "NVDA": 0.10, "GOLD": 0.10},
)

print("BTC cones (bp):", result["assets"]["BTC"]["cones_bp"])
print("Portfolio 2h risk:", result["portfolio"])
print("Simulated 58x58 2h correlation shape:", result["corr_matrix_2h"].shape)
```

---

## Same-Split Out-of-Sample Benchmark Summary

Every score below is **strictly out-of-sample (OOS)** on identical windows at `S = 256` trajectories (`window-equal` canonical CRPS). See [BENCHMARK.md](BENCHMARK.md) for complete per-crash breakdowns, latency checks, and paired Diebold–Mariano tests, and [MODEL_CARD.md](MODEL_CARD.md) for model specifications and disclosures.

### 1. Live 58-Asset Hyperliquid + HIP-3 (`258` OOS Windows / `23` Days, Market World Index & CRPS)

| Rank | Model | World Index `(0–100)` | CRPS 2h `(bp)` | CRPS 2h `(z)` | Energy | Variogram | 58×58 CorrMAE | 2σ Tail Brier | PIT-KS | Cov80 `(tgt 79.4%)` | Latency |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **Cohorra-World Pro v2 (Dec 2026 baseline)** | **91.6** | **59.51** | **0.5646** | **4.7779** | **0.1376** | **0.1105** | **0.1255** | 0.0416 | 77.8% | — |
| **#2** | **Cohorra-World-v2-Open (12.5M)** | **90.1** | **59.68** | **0.5664** | **4.7951** | **0.1386** | **0.1593** | **0.1188** | **0.0394** | **78.0%** | **25.6 ms** |
| #3 | Cohorra-World Pro `v1` (cal) | 87.2 | 60.78 | 0.5765 | 4.8619 | 0.1512 | 0.1802 | 0.0559 | 0.0543 | 81.3% | — |
| #4 | HAR-X Corr-EWMA Student-t | 87.1 | 60.11 | 0.5704 | 4.8182 | 0.1480 | 0.1977 | 0.0929 | 0.0643 | 84.3% | — |
| #5 | HAR Corr-EWMA Student-t | 87.0 | 60.12 | 0.5705 | 4.8225 | 0.1487 | 0.1977 | 0.0932 | 0.0656 | 84.6% | — |
| #6 | Cohorra-World-15M-Open `v1` (cal) | 86.2 | 60.89 | 0.5785 | 4.8782 | 0.1569 | 0.1999 | 0.0476 | 0.0519 | 81.6% | 5,892.9 ms |
| #7 | FHS Bootstrap | 79.7 | 64.15 | 0.6030 | 4.9484 | 0.1859 | 0.1540 | 0.0291 | 0.0736 | 68.3% | — |
| #8 | Amazon Chronos-2 (120M) | 67.7 | 64.09 | 0.6062 | 5.2856 | 0.1772 | 0.5083 | 0.0090 | 0.0687 | 70.8% | 9.7 ms |
| #9 | Amazon Chronos-Bolt-Base (205M) | 59.6 | 68.93 | 0.6484 | 5.5672 | 0.1814 | 0.5084 | −0.0532 | 0.1438 | 72.9% | 11.8 ms |
| #10 | Amazon Chronos-T5-Small (46M) | 56.2 | 68.24 | 0.6486 | 5.3658 | 0.1705 | 0.5084 | 0.0123 | 0.2019 | 51.0% | 1,605.8 ms |

- Beats `Pro v1` by **`+2.9` Index points (`-1.10 bp`)** and `v1 15M-Open` by **`+3.9` Index points (`-1.21 bp`, `p = 0.0003`)** while running **`230×` faster** (`25.6 ms` `S=256`, `6.4 ms` `S=64`).
- Beats `Amazon Chronos-2` by **`-4.41 bp` (`p = 0.0022`)**, `FHS` by **`-4.47 bp` (`p < 1e-4`)**, `Chronos-T5` by **`-8.56 bp` (`p < 1e-4`)**, and `Chronos-Bolt` by **`-9.26 bp` (`p < 1e-4`)**.
- Edges `HAR-X` / `HAR` by **`-0.43 / -0.45 bp`** (bootstrap 95% CIs excluding zero; conservative HAC DM `p = 0.063 / 0.083` across 23 days; Variogram `p < 1e-4`; `CorrMAE -19.4%`).

> **Note on Live Hosted `Cohorra-World Pro` vs. Frozen Dec 2026 Baseline:** The `Pro v2` row above is the **frozen Dec 10, 2026 58-market paper baseline** from the initial `v2.0.0` open release, kept strictly for apples-to-apples historical comparison on the same 58-market public split. The **live hosted `Cohorra-World Pro`** service on [Cohorra Desk](https://cohorra.com/suite) ([app.cohorra.com](https://app.cohorra.com)) and the [Cohorra Data & World API](https://cohorra.com/data) now runs a substantially upgraded commercial generation — with larger model capacity, expanded multi-asset coverage, continuous live grading on the public scorecard, plus cross-asset What-If stress tests, Risk Briefs, Portfolio X-Ray, and post-cost hedging.

### 2. Historical 6-Year Crash Suite (`1,836` Strictly Chronological OOS Windows / `153` Days, Raw)

Using strictly chronological walk-forward checkpoints trained strictly before each crash window (zero in-sample live-adapted checkpoints):

| Model | CRPS 2h `(bp)` | CRPS 2h `(z)` | Energy `(z)` | 58×58 CorrMAE | Log-Vol Score | PIT-KS | Cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Cohorra-World-v2-Open (Raw OOS)** | **81.67** *(81.72 mix)* | **0.5966** | **2.7417** | **0.0820** | **1.2084** | **0.0284** | 77.5% |
| HAR-X Corr-EWMA Student-t | 82.38 | 0.6046 | 2.7692 | 0.1310 | 1.2105 | 0.0581 | 84.1% |
| HAR Corr-EWMA Student-t | 82.45 | 0.6044 | 2.7709 | 0.1310 | 1.2193 | 0.0567 | 83.9% |
| FHS Bootstrap | 83.23 | 0.6074 | 2.7857 | 0.1518 | 170.66 | 0.0285 | 76.3% |
| Amazon Chronos-2 (120M, Zero-Shot) | 84.39 | 0.6188 | 2.9133 | 0.7884 | — | — | 72.0% |
| Amazon Chronos-Bolt-Base (205M, Zero-Shot) | 89.30 | 0.6568 | 3.0683 | 0.7889 | — | — | 73.5% |

- Wins **`6/6` historical crashes in `CRPS_z`** (`-0.00782 z`, `p = 4.5e-9` vs `HAR`; `-0.00799 z`, `p = 5.3e-9` vs `HAR-X`), pooled **`-0.78 bp` (`p = 0.0033`)** vs `HAR`, Variogram **`-13.0%` (`p = 3.3e-48`)**, and 58×58 **`CorrMAE -37.4%`** (`0.0820` vs `0.1310`). *(Caveat: on `SVB '23`, a 2-day `ARB` token listing volatility spike lifted raw `bp` by `+0.61 bp` while `v2-Open` won `21/25` days in `CRPS_z`, `-0.0147 z`, and cut `CorrMAE -46.6%`.)*
- Separately, on Cohorra's cross-asset institutional 6-year crash suite, the frozen Dec 2026 `Pro v2` baseline sweeps `6/6` crashes in both raw `bp` and `z` (`60.90 bp` vs HAR `62.34 bp`, `-1.45 bp`, `p = 7.1e-29`).
- *Tsinghua Kronos-Small* exceeded the 600-second latency budget at window `20/30` on live Hyperliquid and `77/288` on the 6-year crash suite and was excluded from pooled averages.

---

## License & Commercial Use

This repository is dual-licensed:

- **Code (`src/`, `examples/`, `tests/`):** [Apache License 2.0](LICENSE-CODE)
- **Model Weights (`model_s*.safetensors` & derived weights):** [CC BY-NC 4.0](LICENSE-WEIGHTS) (non-commercial research and educational use only)

For hosted access to the live commercial **`Cohorra-World Pro`** generation via **[Cohorra Desk](https://cohorra.com/suite)** ([app.cohorra.com](https://app.cohorra.com)) and the **20-tool** REST & [`@cohorra/mcp`](https://github.com/Cohorra/cohorra-mcp) Data & World API, or commercial rights to the weights, see [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md):

- **Cohorra Desk & 20-Tool Data / World API (`@cohorra/mcp`):** Explore live responses in the [API Playground](https://cohorra.com/data#playground) or mint a free API key at [suite.cohorra.com/data/keys](https://suite.cohorra.com/data/keys) for the **Live Free Sandbox** (`BTC` + `xyz:NVDA` live World Model fan, Risk Brief & 1-shock What-If + `BTC` live execution/cascade endpoints). Upgrade with the **`$19` 7-Day Live Pass** ([suite.cohorra.com/data/keys?intent=pass_7d](https://suite.cohorra.com/data/keys?intent=pass_7d), no auto-renewal, full `$19` credited toward Builder or Scale within 7 days), **Founding Builder** (`$49/mo`, list `$79/mo`, **18 of 20 MCP tools — 16 live, 2 nightly**, individual traders & personal live bots, plus `Series v1` `$29` Parquet archive included free), or **Founding Scale** (`$129/mo`, list `$199/mo`, **all 20 MCP tools**, team/firm commercial license, Portfolio X-Ray, post-cost Hedge Solver, 4-shock What-If, `Series v1` Parquet archive included free, plus **Cohorra Desk Pro** on Web & Mac where available) at **[https://cohorra.com/data](https://cohorra.com/data)** and **[https://cohorra.com/suite](https://cohorra.com/suite)**. Standalone Parquet archive packs: `Series v1` (`$29`; free on Builder & Scale) and `Full v1` (`$49` standalone).
- **Standalone Commercial Weight Licensing, External SaaS Embedding & Custom Feeds:** Visit **[https://cohorra.com/data#enterprise](https://cohorra.com/data#enterprise)** or contact `contact@cohorra.com`.
- **Data Attribution:** Historical Hyperliquid market fill archives used in open research pipelines incorporate data from **Hydromancer**, licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

---

## Important Financial & Regulatory Disclaimer

`Cohorra-World-v2-Open` (`cohorra-world-15m-open`) and all associated code, weights, scripts, and documentation are provided by Vestige LLC d/b/a Cohorra **strictly for educational and non-commercial quantitative research purposes**. Nothing in this repository or generated by this model constitutes investment, trading, financial, legal, or tax advice, nor a recommendation or solicitation to buy, sell, or hold any cryptocurrency, perpetual futures contract, equity, commodity, or derivative. Vestige LLC d/b/a Cohorra is **not** a registered investment adviser (RIA), broker-dealer, commodity trading advisor (CTA), or commodity pool operator (CPO). Model outputs are synthetic probabilistic scenario simulations — not forecasts or guarantees of future market behavior. Trading leveraged perpetual futures involves substantial risk of rapid and total loss of capital. All code and model weights are provided **"AS IS"**, without warranty of any kind, express or implied, including warranties of merchantability, fitness for a particular purpose, accuracy, or non-infringement. In no event shall Vestige LLC d/b/a Cohorra or its contributors be liable for any direct, indirect, incidental, consequential, or trading losses arising from the use of this software or model.
