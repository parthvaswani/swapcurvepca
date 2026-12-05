"""Command line entry point: ``python -m swapspread_rv``."""
from __future__ import annotations

import argparse
import logging

from .backtest import run_backtest
from .data import load_market_data
from .pca import fit_pca
from .report import save_charts, text_report
from .trades import evaluate, recommend


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="PCA relative value on the USD swap spread curve")
    p.add_argument("--source", choices=["yfinance", "mock"], default="yfinance",
                   help="Treasury data source (falls back to mock if yfinance fails)")
    p.add_argument("--swap-csv", help="CSV of real par swap rates (%%), columns like 2Y,5Y,10Y")
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--window", type=int, default=504, help="PCA lookback in trading days")
    p.add_argument("--factors", type=int, default=3)
    p.add_argument("--min-z", type=float, default=1.5)
    p.add_argument("--max-half-life", type=float, default=60.0)
    p.add_argument("--dv01", type=float, default=10_000.0, help="$ per bp on the largest leg")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--seed", type=int, default=42, help="seed for simulated spreads")
    p.add_argument("--no-backtest", action="store_true")
    p.add_argument("--out", default="output", help="directory for charts")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    md = load_market_data(args.source, args.start, args.end, args.swap_csv, seed=args.seed)
    if len(md.spreads) <= args.window + 20:
        p.error(f"only {len(md.spreads)} days of data; need more than --window={args.window}")

    window = md.spreads.iloc[-args.window:]
    fit = fit_pca(window, args.factors)
    ideas = evaluate(fit, md.spreads, md.swaps.iloc[-1], md.treasury.iloc[-1], args.dv01)
    rec = recommend(ideas, args.min_z, args.max_half_life)

    bt = None
    if not args.no_backtest:
        bt = run_backtest(md.spreads, window=args.window, n_factors=args.factors, min_z=args.min_z)

    print(text_report(md, fit, ideas, rec, bt.summary() if bt else None, args.top))
    paths = save_charts(md, fit, rec, ideas, args.out, bt.pnl if bt else None)
    print("Charts: " + ", ".join(paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
