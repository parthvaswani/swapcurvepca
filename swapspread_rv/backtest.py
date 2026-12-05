"""Walk-forward backtest of the full strategy (no look-ahead).

On each rebalance day: refit PCA on the trailing window, and if flat, enter the
top recommended structure. While in a trade, the residual is recomputed
out-of-sample each day; exit when it has reverted (|z| < exit_z), flipped sign,
the residual extends a further ``stop_z`` sd (stop loss), or the max
holding period is hit. P&L is in bp of spread-DV01 (multiply by the
DV01 unit for dollars). Transaction costs are charged per leg on entry + exit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .pca import fit_pca
from .trades import evaluate, recommend


@dataclass
class BacktestResult:
    pnl: pd.Series          # daily P&L, bp
    trades: pd.DataFrame

    def summary(self) -> dict:
        p = self.pnl
        ann = np.sqrt(252)
        n = len(self.trades)
        return {
            "trades": n,
            "hit_rate": float((self.trades["pnl_bp"] > 0).mean()) if n else float("nan"),
            "avg_pnl_bp": float(self.trades["pnl_bp"].mean()) if n else float("nan"),
            "avg_hold_d": float(self.trades["days"].mean()) if n else float("nan"),
            "total_pnl_bp": float(p.sum()),
            "sharpe": float(p.mean() / p.std() * ann) if p.std() > 0 else float("nan"),
            "max_drawdown_bp": float((p.cumsum() - p.cumsum().cummax()).min()),
        }


def run_backtest(spreads: pd.DataFrame, window: int = 504, n_factors: int = 3,
                 refit_every: int = 5, min_z: float = 1.5, exit_z: float = 0.25,
                 max_hold: int = 40, stop_z: float = 1.5,
                 cost_bp_per_leg: float = 0.25) -> BacktestResult:
    dates = spreads.index
    pnl = pd.Series(0.0, index=dates[window:])
    trades = []
    fit = None
    pos = None
    entry = None
    dummy = pd.Series(4.0, index=spreads.columns)

    for k in range(window, len(dates)):
        t = dates[k]
        if pos is not None:
            pnl[t] += float(pos @ (spreads.iloc[k] - spreads.iloc[k - 1]))

        if (k - window) % refit_every == 0 or fit is None:
            fit = fit_pca(spreads.iloc[k - window: k + 1], n_factors)

        if pos is not None:
            x = spreads.iloc[k] - fit.mean
            V = fit.factor_loadings.to_numpy()
            resid = x - V @ (V.T @ x.to_numpy())
            sig = float(resid @ entry["w"])
            z = sig / entry["sd"]
            held = k - entry["k"]
            stopped = abs(z) > abs(entry["z"]) + stop_z
            if abs(z) < exit_z or np.sign(z) != np.sign(entry["z"]) or held >= max_hold or stopped:
                legs = int((pos.abs() > 1e-9).sum())
                cost = cost_bp_per_leg * legs * 2
                pnl[t] -= cost
                # entry day carries no position P&L (we enter at its close)
                trade_pnl = float(pnl.loc[entry["date"]:t].iloc[1:].sum())
                trades.append({"entry": entry["date"], "exit": t, "structure": entry["name"],
                               "entry_z": entry["z"], "days": held, "pnl_bp": trade_pnl})
                pos = None
            continue

        if (k - window) % refit_every == 0:
            ideas = evaluate(fit, spreads.iloc[k - window: k + 1], dummy, dummy)
            pick = recommend(ideas, min_z=min_z)
            if pick is not None:
                pos = pick.position
                entry = {"date": t, "k": k, "name": pick.name, "w": pick.weights,
                         "z": pick.zscore, "sd": float(pick.signal_history.std())}

    return BacktestResult(pnl=pnl, trades=pd.DataFrame(
        trades, columns=["entry", "exit", "structure", "entry_z", "days", "pnl_bp"]))
