"""Text report + charts."""
from __future__ import annotations

import os
from typing import List, Optional

import numpy as np
import pandas as pd

from .data import MarketData, tenor_label
from .pca import PCAFit
from .trades import HORIZON_DAYS, TradeIdea, ideas_table


def _labels(idx) -> List[str]:
    return [tenor_label(t) for t in idx]


def text_report(md: MarketData, fit: PCAFit, ideas: List[TradeIdea],
                rec: Optional[TradeIdea], bt_summary: Optional[dict] = None,
                top: int = 10) -> str:
    asof = md.spreads.index[-1].date()
    L = []
    L.append("=" * 78)
    L.append(f" SWAP SPREAD RELATIVE VALUE  |  as of {asof}")
    L.append(f" Treasuries: {md.treasury_source}   Swap spreads: {md.spread_source}")
    if md.spread_source == "simulated":
        L.append(" NOTE: yfinance has no swap rates; spreads are simulated on top of the")
        L.append("       real Treasury curve. Pass --swap-csv for real swap data.")
    L.append("=" * 78)

    today = pd.DataFrame({
        "UST %": md.treasury.iloc[-1].round(3),
        "Swap %": md.swaps.iloc[-1].round(3),
        "Spread bp": md.spreads.iloc[-1].round(1),
        "PCA fair bp": fit.fitted.iloc[-1].round(1),
        "Resid bp": fit.residuals.iloc[-1].round(2),
        "Resid z": (fit.residuals.iloc[-1] / fit.residuals.std()).round(2),
    })
    today.index = _labels(today.index)
    L.append("\nCurve today")
    L.append(today.to_string())

    evr = fit.explained_variance_ratio
    L.append(f"\nPCA ({fit.n_factors} factors, {len(fit.residuals)}-day window): "
             + ", ".join(f"{k} {v:.1%}" for k, v in evr.iloc[:fit.n_factors].items())
             + f"  (total {evr.iloc[:fit.n_factors].sum():.1%})")
    ld = fit.factor_loadings.copy().round(3)
    ld.index = _labels(ld.index)
    L.append(ld.T.to_string())

    L.append(f"\nTop {top} trade ideas (ranked by expected {HORIZON_DAYS}d reversion / risk)")
    L.append(ideas_table(ideas, top).to_string(index=False))

    L.append("\n" + "-" * 78)
    if rec is None:
        L.append(" RECOMMENDATION: NO TRADE. Nothing clears the z-score / half-life filters.")
        L.append(f" Closest candidate: {ideas[0].name} (z={ideas[0].zscore:+.2f})")
    else:
        L.append(f" RECOMMENDATION: {'LONG' if rec.direction > 0 else 'SHORT'} {rec.name}")
        L.append(f"   Structure is {rec.view}")
        L.append(f"   Residual {rec.signal_bp:+.2f}bp, z={rec.zscore:+.2f}, half-life {rec.half_life:.1f}d, "
                 f"vol {rec.daily_vol_bp:.2f}bp/d")
        L.append(f"   Expected reversion over {HORIZON_DAYS}d: {rec.expected_bp:.2f}bp  "
                 f"(score {rec.score:.2f})")
        ex = rec.exposures.round(3).to_dict()
        L.append(f"   Factor exposure of weights: {ex}")
        L.append("   Legs:")
        for leg in rec.legs:
            L.append("     " + leg.describe())
        L.append(f"   Exit: residual back inside +/-0.25 sd, or stop at {abs(rec.zscore) + 1.5:.1f} sd, "
                 f"or {int(2 * HORIZON_DAYS)}d time stop.")
    if bt_summary:
        L.append("\n Walk-forward backtest of this strategy (bp of spread DV01, after costs):")
        L.append("   " + ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in bt_summary.items()))
    L.append("-" * 78)
    return "\n".join(L)


def save_charts(md: MarketData, fit: PCAFit, rec: Optional[TradeIdea], ideas: List[TradeIdea],
                out_dir: str, bt_pnl: Optional[pd.Series] = None) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    paths = []
    labels = _labels(md.tenors)
    x = np.arange(len(labels))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    ax = axes[0, 0]
    ax.plot(x, md.spreads.iloc[-1].values, "o-", label="Actual")
    ax.plot(x, fit.fitted.iloc[-1].values, "s--", label="PCA fair value")
    ax.set_xticks(x, labels)
    ax.set_title("Swap spread curve today (bp)")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for c in fit.factor_loadings.columns:
        ax.plot(x, fit.factor_loadings[c].values, "o-",
                label=f"{c} ({fit.explained_variance_ratio[c]:.0%})")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, labels)
    ax.set_title("PCA loadings")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    z = fit.residuals / fit.residuals.std()
    ax.bar(x, z.iloc[-1].values, color=["#c0392b" if v > 0 else "#2471a3" for v in z.iloc[-1].values])
    ax.axhline(1.5, ls=":", color="k")
    ax.axhline(-1.5, ls=":", color="k")
    ax.set_xticks(x, labels)
    ax.set_title("Residual z-score by tenor (+ = rich/too wide)")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    idea = rec or ideas[0]
    s = idea.signal_history / idea.signal_history.std()
    ax.plot(s.index, s.values, lw=1)
    ax.axhline(0, color="k", lw=0.6)
    for lvl in (1.5, -1.5):
        ax.axhline(lvl, ls=":", color="k")
    ax.set_title(f"{idea.name}: residual z-score history")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    p = os.path.join(out_dir, "dashboard.png")
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    if bt_pnl is not None and len(bt_pnl):
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(bt_pnl.index, bt_pnl.cumsum().values)
        ax.set_title("Walk-forward backtest: cumulative P&L (bp of spread DV01, after costs)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = os.path.join(out_dir, "backtest.png")
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths
