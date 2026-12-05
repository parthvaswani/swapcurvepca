"""Turn PCA residuals into concrete swap spread trades and rank them.

Trade universe
--------------
* Outright  : one tenor's swap spread (exposed to all factors)
* Curve     : two tenors, weighted to be neutral to PC1 (spread level)
* Butterfly : three tenors, weighted to be neutral to PC1 and PC2

Every structure is a vector ``w`` of spread-DV01 weights per tenor. Its signal is
``w . residual`` -- how far the structure sits from PCA fair value, in bp.

Leg convention
--------------
Swap spread = SOFR swap rate - Treasury yield.
* Long spread  (profits if it widens)  = pay fixed on the swap + buy the Treasury
* Short spread (profits if it narrows) = receive fixed on the swap + sell the Treasury
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import List, Optional

import numpy as np
import pandas as pd

from .data import tenor_label
from .pca import PCAFit, half_life

HORIZON_DAYS = 20  # evaluation horizon for expected P&L / risk


@dataclass
class Leg:
    tenor: float
    weight: float           # signed spread-DV01 weight (+ = long spread)
    dv01: float             # $ per bp
    swap_notional: float
    tsy_notional: float

    @property
    def side(self) -> str:
        return "LONG" if self.weight > 0 else "SHORT"

    def describe(self) -> str:
        t = tenor_label(self.tenor)
        if self.weight > 0:
            action = f"PAY fixed {t} SOFR swap ${self.swap_notional/1e6:,.1f}mm / BUY {t} UST ${self.tsy_notional/1e6:,.1f}mm"
        else:
            action = f"RECEIVE fixed {t} SOFR swap ${self.swap_notional/1e6:,.1f}mm / SELL {t} UST ${self.tsy_notional/1e6:,.1f}mm"
        return f"{self.side:5s} {t:>3s} spread  (${abs(self.dv01):,.0f}/bp): {action}"


@dataclass
class TradeIdea:
    kind: str
    name: str
    weights: pd.Series          # structure weights (before direction)
    signal_bp: float            # w . residual today
    zscore: float
    half_life: float
    daily_vol_bp: float
    expected_bp: float          # expected reversion over HORIZON_DAYS
    score: float                # expected_bp / (vol * sqrt(horizon))
    exposures: pd.Series
    signal_history: pd.Series = field(repr=False)
    legs: List[Leg] = field(default_factory=list)

    @property
    def direction(self) -> int:
        """+1 = long the structure (expect it to widen), -1 = short."""
        return -1 if self.signal_bp > 0 else 1

    @property
    def position(self) -> pd.Series:
        return self.weights * self.direction

    @property
    def view(self) -> str:
        return ("rich (too wide) -> expect narrowing" if self.signal_bp > 0
                else "cheap (too narrow) -> expect widening")


# --------------------------------------------------------------------------- #
# Structure construction
# --------------------------------------------------------------------------- #
def _normalise(w: pd.Series) -> pd.Series:
    return w / w.abs().max()


def build_structures(fit: PCAFit) -> List[tuple]:
    tenors = list(fit.loadings.index)
    v1 = fit.loadings["PC1"]
    v2 = fit.loadings["PC2"]
    out = []
    for t in tenors:
        w = pd.Series(0.0, index=tenors)
        w[t] = 1.0
        out.append(("outright", f"{tenor_label(t)} spread", w))
    for a, b in combinations(tenors, 2):
        w = pd.Series(0.0, index=tenors)
        w[b] = 1.0
        w[a] = -v1[b] / v1[a]
        out.append(("curve", f"{tenor_label(a)}s{tenor_label(b)}s spread curve", _normalise(w)))
    for a, b, c in combinations(tenors, 3):
        w = pd.Series(0.0, index=tenors)
        w[b] = 1.0
        A = np.array([[v1[a], v1[c]], [v2[a], v2[c]]])
        if abs(np.linalg.det(A)) < 1e-8:
            continue
        wa, wc = np.linalg.solve(A, -np.array([v1[b], v2[b]]))
        w[a], w[c] = wa, wc
        out.append(("butterfly",
                    f"{tenor_label(a)}/{tenor_label(b)}/{tenor_label(c)} spread fly",
                    _normalise(w)))
    return out


# --------------------------------------------------------------------------- #
# Sizing
# --------------------------------------------------------------------------- #
def _annuity(rate_pct: float, years: float) -> float:
    r = max(rate_pct / 100.0, 1e-6)
    return (1 - (1 + r) ** -years) / r


def size_legs(position: pd.Series, swaps: pd.Series, tsy: pd.Series,
              dv01_unit: float) -> List[Leg]:
    legs = []
    for t, w in position.items():
        if abs(w) < 1e-9:
            continue
        dv01 = w * dv01_unit
        legs.append(Leg(
            tenor=t, weight=w, dv01=dv01,
            swap_notional=abs(dv01) / (_annuity(swaps[t], t) * 1e-4),
            tsy_notional=abs(dv01) / (_annuity(tsy[t], t) * 1e-4),
        ))
    return legs


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def evaluate(fit: PCAFit, spreads: pd.DataFrame, swaps_today: pd.Series,
             tsy_today: pd.Series, dv01_unit: float = 10_000.0) -> List[TradeIdea]:
    ideas = []
    window = spreads.loc[fit.residuals.index]
    for kind, name, w in build_structures(fit):
        sig = fit.residuals @ w
        level = window @ w
        s_t = float(sig.iloc[-1])
        sd = float(sig.std())
        hl = half_life(sig)
        vol = float(level.diff().std())
        decay = 1 - 0.5 ** (HORIZON_DAYS / hl) if np.isfinite(hl) else 0.0
        expected = abs(s_t) * decay
        score = expected / (vol * np.sqrt(HORIZON_DAYS)) if vol > 0 else 0.0
        idea = TradeIdea(
            kind=kind, name=name, weights=w, signal_bp=s_t,
            zscore=s_t / sd if sd > 0 else 0.0, half_life=hl,
            daily_vol_bp=vol, expected_bp=expected, score=score,
            exposures=fit.exposures(w), signal_history=sig,
        )
        idea.legs = size_legs(idea.position, swaps_today, tsy_today, dv01_unit)
        ideas.append(idea)
    return sorted(ideas, key=lambda i: i.score, reverse=True)


def recommend(ideas: List[TradeIdea], min_z: float = 1.5,
              max_half_life: float = 60.0) -> Optional[TradeIdea]:
    for idea in ideas:
        if abs(idea.zscore) >= min_z and idea.half_life <= max_half_life:
            return idea
    return None


def ideas_table(ideas: List[TradeIdea], top: int = 10) -> pd.DataFrame:
    rows = []
    for i in ideas[:top]:
        rows.append({
            "structure": i.name,
            "type": i.kind,
            "direction": "LONG" if i.direction > 0 else "SHORT",
            "resid_bp": round(i.signal_bp, 2),
            "z": round(i.zscore, 2),
            "half_life_d": round(i.half_life, 1) if np.isfinite(i.half_life) else np.inf,
            "vol_bp/d": round(i.daily_vol_bp, 2),
            f"exp_{HORIZON_DAYS}d_bp": round(i.expected_bp, 2),
            "score": round(i.score, 3),
        })
    return pd.DataFrame(rows)
