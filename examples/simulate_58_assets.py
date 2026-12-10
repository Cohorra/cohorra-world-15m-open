"""One-command 58-asset joint forecast (15m/1h/2h/4h/24h cones) & portfolio VaR/CVaR demo.

Examples:
    # Live public Hyperliquid /info fetch (58 crypto + HIP-3 perpetuals, S=256 default)
    python examples/simulate_58_assets.py --weights ./weights

    # Fast 64-path live forecast (~6 ms single-seed / ~42 ms 4-seed on GPU)
    python examples/simulate_58_assets.py --weights ./weights --samples 64

    # Fast deterministic offline smoke run (zero network)
    python examples/simulate_58_assets.py --weights ./weights --synthetic --samples 64
"""
from __future__ import annotations

import argparse
from pathlib import Path

from cohorra_world import load_open_model


def parse_portfolio(spec: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid portfolio item '{item}'. Expected ASSET:WEIGHT (e.g. BTC:0.5)")
        sym, w_str = item.split(":", 1)
        out[sym.strip()] = float(w_str.strip())
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Cohorra-World-v2-Open 58-asset multi-horizon simulation demo")
    p.add_argument("--weights", type=Path, default=Path("weights"), help="Directory containing SafeTensors weights & config.json")
    p.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda | mps")
    p.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic context instead of live Hyperliquid API")
    p.add_argument("--samples", type=int, default=256, help="Number of joint trajectories (default: 256; try 64 for ultra-low latency)")
    p.add_argument("--steps", type=int, default=32, help="Number of ODE steps (default: 32)")
    p.add_argument("--sampling-mode", type=str, default=None, help="lhs_all (default for v2) | mc")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--portfolio", type=str, default="BTC:0.40,ETH:0.25,SOL:0.15,NVDA:0.10,GOLD:0.10", help="Comma-separated ASSET:WEIGHT")
    p.add_argument("--top", type=int, default=16, help="Number of assets to print in summary table")
    args = p.parse_args()

    bundle = load_open_model(args.weights, device=args.device)
    print(
        f"Loaded {bundle.config['model_name']} v{bundle.config['version']} "
        f"({bundle.model.param_count():,} params/seed, {len(bundle.models)}-seed ensemble) on {bundle.device}"
    )

    if args.synthetic:
        ctx = bundle.build_synthetic_context(seed=args.seed)
    else:
        print(
            "Fetching live 58-asset public market data from https://api.hyperliquid.xyz/info "
            "(~45–75s with polite rate pacing)..."
        )
        ctx = bundle.fetch_live_context()
        if ctx.assets_observed == 0:
            raise RuntimeError(
                "0/58 assets returned from https://api.hyperliquid.xyz/info — check network connectivity or retry with --synthetic."
            )

    portfolio = parse_portfolio(args.portfolio) if args.portfolio else None
    out = bundle.simulate(
        ctx,
        n_samples=args.samples,
        n_ode_steps=args.steps,
        sampling_mode=args.sampling_mode,
        seed=args.seed,
        portfolio=portfolio,
    )

    print(
        f"\nOrigin: {out['origin_ts_utc']} | source={out['source']} | "
        f"observed={out['assets_observed']}/58 | seeds={out['n_ensemble_seeds']} | "
        f"samples={out['n_samples']} ({out['sampling_mode']}) | elapsed={out['elapsed_ms']:.1f} ms\n"
    )
    print(f"{'Asset':<10} {'Group':<15} {'Close':>11} {'2h q10':>9} {'2h q50':>9} {'2h q90':>9} {'4h 80%(bp)':>12} {'24h 80%(bp)':>13}")
    print("-" * 92)
    for lbl, row in list(out["assets"].items())[: args.top]:
        px_str = f"{row['close_t0']:.4f}" if row["close_t0"] is not None else "n/a"
        cones = row.get("cones_bp", {})
        c4 = f"±{cones['4h']['q90']:.0f}" if "4h" in cones else "n/a"
        c24 = f"±{cones['24h']['q90']:.0f}" if "24h" in cones else "n/a"
        print(
            f"{lbl:<10} {row['group']:<15} {px_str:>11} "
            f"{row['ret_2h_q10_pct']:>+8.2f}% {row['ret_2h_q50_pct']:>+8.2f}% "
            f"{row['ret_2h_q90_pct']:>+8.2f}% {c4:>12} {c24:>13}"
        )

    if out["portfolio"]:
        pf = out["portfolio"]
        print("\nPortfolio 2h Joint Scenario Risk:")
        print(f"  Weights:   {pf['weights']}")
        print(f"  Median:    {pf['median_2h_pct']:+.3f}%  (q10={pf['q10_2h_pct']:+.3f}%, q90={pf['q90_2h_pct']:+.3f}%)")
        print(f"  VaR 90%:   {pf['var90_2h_pct']:.3f}%   |  CVaR 90%: {pf['cvar90_2h_pct']:.3f}%  |  P(Loss): {pf['prob_loss_pct']:.1f}%")

    print("\nNote: Research & non-commercial scenario simulations only — not financial or investment advice.")


if __name__ == "__main__":
    main()
