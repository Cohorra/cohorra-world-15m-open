# Cohorra-World-15M-Open

![Cohorra-World-15M-Open: 58 markets, one joint simulation. Market World Index scoreboard.](assets/launch_card.png)

**Open-weight 12.6M-parameter multi-asset conditional flow-matching market world model for 58 Hyperliquid crypto and HIP-3 perpetuals.**

- **58 assets jointly modeled:** 5 crypto majors, 25 crypto alts, 5 HIP-3 equity indices, 19 HIP-3 single-name equities, and 4 HIP-3 commodities (`xyz:*`).
- **17 public Hyperliquid API-schema channels:** 1m/5m OHLCV, 1m realized volatility, Parkinson volatility, USD volume, funding rate, basis/premium, open interest, multi-horizon returns, causal local volatility, and a 2026–2028 NYSE/UTC session clock. Zero proprietary own-node microstructure inputs.
- **2-hour coherent trajectories:** Generates joint `24 × 5m` return, volatility, and volume trajectories via Optimal-Transport Conditional Flow Matching (OT-CFM) and a 2nd-order Heun ODE integrator with group-level variance calibration.
- **Safe, compact weights:** Single lossless `fp32` SafeTensors artifact (`~48.0 MiB`, zero pickle), bundling train-split `[58, 17]` normalization statistics and `[58, 58]` fallback correlation Cholesky factor with SHA-256 verification.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/Cohorra/cohorra-world-15m-open.git
cd cohorra-world-15m-open
pip install -e .
```

### 2. Download `v1.0.0` Weights

From [Hugging Face](https://huggingface.co/Cohorra/Cohorra-World-15M-Open) (`config.json` and `SHA256SUMS.txt` already ship in `./weights/`):

```bash
pip install -U huggingface_hub
hf download Cohorra/Cohorra-World-15M-Open model.safetensors --local-dir weights
```

Or download `model.safetensors` from the [v1.0.0 GitHub Release](https://github.com/Cohorra/cohorra-world-15m-open/releases/tag/v1.0.0) into `./weights/`. The loader verifies the SHA-256 checksum on load.

### 3. Run a Live 58-Asset 2-Hour Forecast (1 Command)

Fetches live public 1m/5m candles, funding history, and live `metaAndAssetCtxs` (including `dex="xyz"` HIP-3) directly from `https://api.hyperliquid.xyz/info`, builds the 17-channel context, and prints 2-hour return quantiles (`q10`/`q50`/`q90`) plus joint portfolio VaR/CVaR:

```bash
python examples/simulate_58_assets.py --weights ./weights
```

For a fast zero-network offline smoke test on CPU:

```bash
python examples/simulate_58_assets.py --weights ./weights --synthetic --samples 16 --steps 12
```

### 4. Python API

```python
from cohorra_world import (
    fetch_hyperliquid_context,
    load_open_model,
)

bundle = load_open_model("./weights", device="auto")  # CPU, CUDA, or Apple Silicon MPS
context = fetch_hyperliquid_context(
    bundle.assets,
    bundle.norm_mean,
    bundle.norm_std,
    bundle.corr_chol,
)
result = bundle.simulate(
    context,
    n_samples=48,
    n_ode_steps=32,
    seed=42,
    portfolio={"BTC": 0.40, "ETH": 0.25, "SOL": 0.15, "NVDA": 0.10, "GOLD": 0.10},
)

print("BTC 2h quantiles:", result["assets"]["BTC"])
print("Portfolio 2h risk:", result["portfolio"])
print("Simulated 58x58 2h correlation shape:", result["corr_matrix_2h"].shape)
```

---

## Audited Benchmark Summary (Val2 Development Split, Nov 25–29 2026)

Evaluated on 32 non-overlapping 2-hour Val2 origins, 48 samples, 58 assets. Val2 was re-used during development and is **not** an unseen holdout. The **World Index (0–100, higher is better)** is an equal 25% average of oracle-scaled CRPS skill, oracle-scaled 58-asset Energy skill, Co-Movement (Corr + Variogram) skill, and `Cov80` calibration accuracy (`target 76.7%`). Notice that applying the same Val-fitted group variance calibration (`zero_mean_2h=True`) to classical `HAR` and `FHS` baselines outperforms both neural checkpoints on Val2 (`52.81 bp` and `53.36 bp` vs `53.65 bp`), and `15M-Open` statistically ties `53M-Pro` on Val2 (`p = 0.73` CRPS, `p = 0.95` Energy Score). See [BENCHMARK.md](BENCHMARK.md) for full calibrated baselines, finite-sample centering caveats, per-group slices, and statistical disclosures, and [MODEL_CARD.md](MODEL_CARD.md) for architecture details and the missing-historical-OI ablation.

| Model | Params | Scope | World Index `(0–100, higher is better)` | CRPS 2h (bp) `(lower is better)` | Energy Score `(lower is better)` | Variogram p=0.5 `(lower is better)` | Cov80 `(target 76.7%)` | 58×58 Corr MAE `(lower is better)` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **HAR Corr-EWMA Student-t + group cal** *(Calibrated Ref)* | 0 | Joint 58-asset | — | **52.81** | **4.0675** | — | — | 0.1626 |
| **FHS Bootstrap + group cal** *(Calibrated Ref)* | 0 | Joint 58-asset | — | 53.36 | — | — | — | 0.2429 |
| **Cohorra-World-53M-Pro** *(Hosted API, + group cal)* | 53.5M | Joint 58-asset (29ch) | **89.7** | 53.58 | 4.3657 | **0.1129** | 78.6% | **0.1552** |
| **Cohorra-World-15M-Open** *(This Repo, + group cal)* | **12.6M** | **Joint 58-asset (17ch)** | 88.8 | 53.65 | 4.3650 | **0.1129** | 80.0% | 0.1736 |
| FHS Bootstrap *(Uncalibrated Classical)* | 0 | Joint 58-asset | 87.6 | 53.62 | 4.4115 | 0.1210 | **76.9%** | 0.2429 |
| HAR Corr-EWMA Student-t *(Uncalibrated Classical)* | 0 | Joint 58-asset | 86.0 | 54.70 | 4.4400 | 0.1141 | 82.1% | 0.1626 |
| Amazon Chronos-2 *(Zero-Shot)* | 119.5M | 58-var encoder / Marginal quantiles | 69.1 | 56.45 | 4.6671 | 0.1242 | 64.2% | 0.5987 |
| Amazon Chronos-Bolt-Base *(Zero-Shot)* | 205.3M | Univariate / Marginal quantiles | 67.8 | 58.08 | 4.8664 | 0.1458 | 76.0% | 0.5988 |
| Tsinghua Kronos-Small *(Zero-Shot)* | 28.7M | Univariate OHLCVA paths | 28.6 | 71.01 | 5.9143 | 0.1408 | 47.6% | 0.5991 |

On auxiliary channels (Val2), `Cohorra-World-15M-Open` achieves **`+19.24%`** CRPS skill `(higher is better)` on `parkinson_vol_5m` and **`+8.03%`** CRPS skill `(higher is better)` on `log_vol_usd` over probabilistic persistence.

---

## License & Commercial Use

This repository is dual-licensed:

- **Code (`src/`, `examples/`, `tests/`):** [Apache License 2.0](LICENSE-CODE)
- **Model Weights (`model.safetensors` & derived weights):** [CC BY-NC 4.0](LICENSE-WEIGHTS) (non-commercial research and educational use only)

For hosted access to **`Cohorra-World-53M-Pro`** (29-channel, own-node microstructure) and the 17-tool Hyperliquid REST & `@cohorra/mcp` API, or commercial rights to the weights, see [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md):

- **Self-Serve Hosted API (`Cohorra-World-53M-Pro` & 17-tool REST/MCP API):** Inspect live outputs in the [API Playground](https://cohorra.com/data#playground), start with the **`$19` 7-Day Live Pass** ([https://suite.cohorra.com/data/keys?intent=pass_7d](https://suite.cohorra.com/data/keys?intent=pass_7d), no auto-renewal, full `$19` credited toward Builder or Scale within 7 days), or subscribe to **Founding Builder** (`$49/mo`, list `$79/mo`, personal non-commercial) or **Founding Scale** (`$129/mo`, list `$199/mo`, commercial internal use) at **[https://cohorra.com/data](https://cohorra.com/data)**.
- **Standalone Commercial Weight Licensing, External SaaS Embedding & Custom Feeds:** Visit **[https://cohorra.com/data#enterprise](https://cohorra.com/data#enterprise)** or contact `sales@cohorra.com`.

---

## Important Financial & Regulatory Disclaimer

`Cohorra-World-15M-Open` and all associated code, weights, scripts, and documentation are provided by Vestige LLC d/b/a Cohorra **strictly for educational and non-commercial quantitative research purposes**. Nothing in this repository or generated by this model constitutes investment, trading, financial, legal, or tax advice, nor a recommendation or solicitation to buy, sell, or hold any cryptocurrency, perpetual futures contract, equity, commodity, or derivative. Vestige LLC d/b/a Cohorra is **not** a registered investment adviser (RIA), broker-dealer, commodity trading advisor (CTA), or commodity pool operator (CPO). Model outputs are synthetic probabilistic scenario simulations — not forecasts or guarantees of future market behavior. Trading leveraged perpetual futures involves substantial risk of rapid and total loss of capital. All code and model weights are provided **"AS IS"**, without warranty of any kind, express or implied, including warranties of merchantability, fitness for a particular purpose, accuracy, or non-infringement. In no event shall Vestige LLC d/b/a Cohorra or its contributors be liable for any direct, indirect, incidental, consequential, or trading losses arising from the use of this software or model.
