# Commercial Licensing & Cohorra Pro API

`Cohorra-World-v2-Open` (and prior `Cohorra-World-15M-Open` releases) uses a straightforward dual-license structure:

- **Source code (`src/`, `examples/`, `tests/`):** [Apache License 2.0](LICENSE-CODE) — permissive for open-source integration, forks, and SDK wrappers.
- **Model weights (`model_s*.safetensors`, `model.safetensors`, and derived fine-tuned weights):** [CC BY-NC 4.0](LICENSE-WEIGHTS) — free for academic research, personal study, and non-commercial prototyping.

---

## Plain-English Guide *(Informational FAQ — not legal advice)*

### Permitted Free Under `CC BY-NC 4.0`
- Academic papers, university courses, theses, and open benchmarks
- Personal, non-commercial quantitative research and paper-trading evaluation
- Open-source, non-commercial analysis tools and educational demos (with attribution to Vestige LLC d/b/a Cohorra)

### Requires a Paid Plan or Separate Written Agreement
- **Individual traders & personal live bots (hosted API):** Covered by **Founding Builder** (`$49/mo`, list `$79/mo`, at `https://cohorra.com/data`, subject to `https://cohorra.com/legal/terms`) for individual live trading and personal automated workflows via the hosted 20-tool REST & `@cohorra/mcp` API (individual use only — not team/firm commercial deployment or external redistribution).
- **Team/firm commercial internal use (hosted API + Cohorra Desk Pro):** Proprietary trading firms, hedge funds, desks, or commercial trading systems are covered by **Founding Scale** (`$129/mo`, list `$199/mo`, at `https://cohorra.com/data` and `https://cohorra.com/suite`, subject to `https://cohorra.com/legal/terms`), which also includes Portfolio X-Ray, post-cost Hedge Solver, 4-shock What-If, and **Cohorra Desk Pro (Web & Mac, where available)**.
- **External commercial redistribution, standalone commercial weight licensing, or product embedding** (paid signal/alert services, commercial risk engines or analytics platforms serving third parties, embedding weights in external SaaS products, or reselling/redistributing model inference or raw feeds) requires a **separate written commercial agreement** with Vestige LLC d/b/a Cohorra via **[https://cohorra.com/data#enterprise](https://cohorra.com/data#enterprise)** or `contact@cohorra.com`.

---

## Upgrade to Hosted Pro & Commercial Access: `https://cohorra.com/data` & `https://cohorra.com/suite`

If you need commercial rights, the live upgraded commercial generation of **`Cohorra-World Pro`**, or production-grade cross-asset risk physics and Hyperliquid execution models without managing live data infrastructure:

1. **Self-Serve Hosted `Cohorra-World Pro`, Cohorra Desk & 20-Tool REST/MCP API ([https://cohorra.com/data](https://cohorra.com/data) · [https://cohorra.com/suite](https://cohorra.com/suite) · [https://app.cohorra.com](https://app.cohorra.com)):**
   - **Hosted Cohorra-World Pro**, served via **[Cohorra Desk](https://cohorra.com/suite)** ([app.cohorra.com](https://app.cohorra.com)) and the **20-tool** REST & [`@cohorra/mcp`](https://github.com/Cohorra/cohorra-mcp) Data & World API (test live responses in the [API Playground](https://cohorra.com/data#playground)).
   - **Free API Key — Live Free Sandbox (`$0`):** Mint an instant key at **[https://suite.cohorra.com/data/keys](https://suite.cohorra.com/data/keys)** for live `BTC` + `xyz:NVDA` World Model fan, Risk Brief, and 1-shock What-If plus live `BTC` liquidation cascades, book walls, order cost, and passive fill forecasts.
   - **7-Day Live Pass (`$19` once):** Full live Builder access for 7 days, no auto-renewal, full `$19` credited toward Builder or Scale within 7 days — **[https://suite.cohorra.com/data/keys?intent=pass_7d](https://suite.cohorra.com/data/keys?intent=pass_7d)**.
   - **Founding Builder (`$49/mo`, list `$79/mo`):** First 25 seats, locked for life while active; **18 of 20 MCP tools (16 live, 2 nightly)** for **individual traders & personal live bots** (includes live cross-venue CEX consensus, multi-venue funding forecasts, and `Series v1` `$29` Parquet archive included free; only `cohorra_world_xray` and `cohorra_world_hedge` are Scale-only MCP tools; individual use only).
   - **Founding Scale (`$129/mo`, list `$199/mo`):** First 15 seats, locked for life while active; **all 20 MCP tools** + **team/firm commercial internal use** rights, Portfolio X-Ray, post-cost Hedge Solver, 2–4 shock What-If + VaR/CVaR, `Series v1` `$29` Parquet archive included free, and **Cohorra Desk Pro (Web & Mac, where available)**.
   - **Parquet Archive Packs:** `Series v1` (`$29` standalone; included free on Builder & Scale) and `Full v1` (`$49` standalone).
2. **Standalone Commercial Weight Licensing, External SaaS Embedding & Custom Feeds:**
   - Contact Vestige LLC d/b/a Cohorra via **[https://cohorra.com/data#enterprise](https://cohorra.com/data#enterprise)** or `contact@cohorra.com` for standalone commercial weight licensing, external SaaS embedding, and custom feed inquiries (from `$750/mo`).

---

## Important Financial & Regulatory Disclaimer

`Cohorra-World-v2-Open` and all associated code, weights, scripts, and documentation are provided by Vestige LLC d/b/a Cohorra **strictly for educational and non-commercial quantitative research purposes**. Nothing in this repository or generated by this model constitutes investment, trading, financial, legal, or tax advice, nor a recommendation or solicitation to buy, sell, or hold any cryptocurrency, perpetual futures contract, equity, commodity, or derivative. Vestige LLC d/b/a Cohorra is **not** a registered investment adviser (RIA), broker-dealer, commodity trading advisor (CTA), or commodity pool operator (CPO). Model outputs are synthetic probabilistic scenario simulations — not forecasts or guarantees of future market behavior. Trading leveraged perpetual futures involves substantial risk of rapid and total loss of capital. All code and model weights are provided **"AS IS"**, without warranty of any kind, express or implied, including warranties of merchantability, fitness for a particular purpose, accuracy, or non-infringement. In no event shall Vestige LLC d/b/a Cohorra or its contributors be liable for any direct, indirect, incidental, consequential, or trading losses arising from the use of this software or model.
