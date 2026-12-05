"""Market data: US Treasury yields (yfinance) and SOFR swap spreads.

yfinance carries CBOE Treasury yield indices (^IRX 13w, ^FVX 5y, ^TNX 10y,
^TYX 30y) but no swap rates. So the default pipeline is:

* Treasury curve  -> real data from yfinance, interpolated to the model tenors
* Swap spreads    -> simulated with a realistic factor + mean-reverting structure,
                     unless you pass a CSV of real swap rates (``swap_csv``).

If yfinance is unreachable, Treasuries are simulated too (``source="mock"``).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TENORS: tuple = (2, 5, 7, 10, 20, 30)

# yfinance ticker -> maturity in years. Quotes are in percent.
YF_TREASURY_TICKERS = {"^IRX": 0.25, "^FVX": 5.0, "^TNX": 10.0, "^TYX": 30.0}

# Rough SOFR swap spread curve (swap - UST, bp) in the post-2023 regime.
BASE_SPREADS_BP = {2: -18.0, 5: -28.0, 7: -34.0, 10: -42.0, 20: -72.0, 30: -80.0}


@dataclass
class MarketData:
    treasury: pd.DataFrame  # % yields, columns = tenors (years)
    swaps: pd.DataFrame     # % par swap rates, columns = tenors
    spreads: pd.DataFrame   # bp, swap - treasury
    treasury_source: str
    spread_source: str

    @property
    def tenors(self) -> list:
        return list(self.spreads.columns)


def tenor_label(t) -> str:
    return f"{int(t)}Y"


# --------------------------------------------------------------------------- #
# Treasuries
# --------------------------------------------------------------------------- #
def interpolate_curve(anchors: pd.DataFrame, tenors: Sequence[float]) -> pd.DataFrame:
    """Linear interpolation in log-maturity from anchor tenors to target tenors."""
    x = np.log(np.asarray(anchors.columns, dtype=float))
    xt = np.log(np.asarray(tenors, dtype=float))
    vals = np.vstack([np.interp(xt, x, row) for row in anchors.to_numpy()])
    return pd.DataFrame(vals, index=anchors.index, columns=list(tenors))


def fetch_treasuries_yf(start: str, end: Optional[str] = None,
                        tenors: Sequence[float] = TENORS) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(list(YF_TREASURY_TICKERS), start=start, end=end,
                      progress=False, auto_adjust=False)
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    close = close[list(YF_TREASURY_TICKERS)].rename(columns=YF_TREASURY_TICKERS)
    close = close.sort_index(axis=1).dropna(how="any")
    if len(close) < 300:
        raise RuntimeError(f"only {len(close)} clean rows from yfinance")
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return interpolate_curve(close, tenors)


def simulate_treasuries(dates: pd.DatetimeIndex, tenors: Sequence[float] = TENORS,
                        seed: int = 7) -> pd.DataFrame:
    """Three-factor (level/slope/curvature) mean-reverting Treasury curve, in %."""
    rng = np.random.default_rng(seed)
    n = len(dates)
    t = np.asarray(tenors, dtype=float)
    lvl = _ou(n, x0=4.2, mu=4.2, kappa=0.002, sigma=0.055, rng=rng)
    slp = _ou(n, x0=0.4, mu=0.4, kappa=0.004, sigma=0.03, rng=rng)
    crv = _ou(n, x0=0.0, mu=0.0, kappa=0.01, sigma=0.015, rng=rng)
    slope_load = (1 - np.exp(-t / 3.0)) / (t / 3.0)
    curv_load = slope_load - np.exp(-t / 3.0)
    y = lvl[:, None] - slp[:, None] * slope_load + crv[:, None] * curv_load * 3
    return pd.DataFrame(y, index=dates, columns=list(tenors))


# --------------------------------------------------------------------------- #
# Swap spreads
# --------------------------------------------------------------------------- #
def _ou(n, x0, mu, kappa, sigma, rng):
    x = np.empty(n)
    x[0] = x0
    eps = rng.standard_normal(n)
    for i in range(1, n):
        x[i] = x[i - 1] + kappa * (mu - x[i - 1]) + sigma * eps[i]
    return x


def simulate_swap_spreads(treasury: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Swap spreads (bp) = base curve + common factors + idiosyncratic OU noise.

    * Level / slope / curvature factors are slow-moving (persistent regimes).
    * Each tenor carries an idiosyncratic OU residual with a ~2-3 week half-life,
      which is exactly the dislocation a PCA RV model is designed to find.
    * Spreads tighten modestly when Treasury yields rise (supply / balance-sheet
      effect), so they are linked to the real Treasury path.
    """
    rng = np.random.default_rng(seed)
    tenors = np.asarray(treasury.columns, dtype=float)
    n = len(treasury)

    base = np.array([BASE_SPREADS_BP.get(int(t), np.interp(t, list(BASE_SPREADS_BP), list(BASE_SPREADS_BP.values())))
                     for t in tenors])
    lvl = _ou(n, 0.0, 0.0, 0.006, 1.1, rng)
    slp = _ou(n, 0.0, 0.0, 0.008, 0.7, rng)
    crv = _ou(n, 0.0, 0.0, 0.02, 0.45, rng)

    z = (np.log(tenors) - np.log(tenors).mean()) / np.log(tenors).std()
    slope_load = z
    curv_load = 1.0 - 1.5 * z ** 2 / (z ** 2).max()

    y10 = treasury.iloc[:, int(np.argmin(abs(tenors - 10)))].to_numpy()
    yield_beta = -0.06 * (y10 - y10.mean()) * 100  # bp of spread per bp of 10y yield

    idio = np.column_stack([
        _ou(n, 0.0, 0.0, kappa=rng.uniform(0.03, 0.06), sigma=rng.uniform(0.5, 0.9), rng=rng)
        for _ in tenors
    ])

    spreads = (base[None, :] + lvl[:, None] + slope_load[None, :] * slp[:, None]
               + curv_load[None, :] * crv[:, None] + yield_beta[:, None] * (0.6 + 0.4 * tenors / tenors.max())
               + idio)
    return pd.DataFrame(spreads, index=treasury.index, columns=list(treasury.columns))


def load_swap_csv(path: str, treasury: pd.DataFrame) -> pd.DataFrame:
    """CSV with a date column/index and one column per tenor (e.g. ``2Y,5Y,10Y``),
    values = par swap rates in %. Returns spreads in bp vs the Treasury curve."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [float(str(c).upper().rstrip("Y")) for c in df.columns]
    common = [t for t in treasury.columns if t in df.columns]
    if len(common) < 4:
        raise ValueError(f"need >=4 tenors overlapping {list(treasury.columns)}, got {list(df.columns)}")
    joined = df[common].join(treasury[common], lsuffix="_swap", how="inner").dropna()
    sw = joined.iloc[:, : len(common)]
    ty = joined.iloc[:, len(common):]
    sw.columns = ty.columns = common
    return (sw - ty) * 100


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def load_market_data(source: str = "yfinance", start: str = "2019-01-01",
                     end: Optional[str] = None, swap_csv: Optional[str] = None,
                     tenors: Sequence[float] = TENORS, seed: int = 42) -> MarketData:
    tenors = [float(t) for t in tenors]
    treasury, tsy_src = None, "mock"
    if source == "yfinance":
        try:
            treasury = fetch_treasuries_yf(start, end, tenors)
            tsy_src = "yfinance"
        except Exception as exc:  # network, rate limit, schema change...
            log.warning("yfinance failed (%s); falling back to simulated Treasuries", exc)
    if treasury is None:
        dates = pd.bdate_range(start=start, end=end or pd.Timestamp.today().normalize())
        treasury = simulate_treasuries(dates, tenors, seed=seed + 1)

    if swap_csv:
        spreads = load_swap_csv(swap_csv, treasury)
        treasury = treasury.loc[spreads.index, spreads.columns]
        spr_src = f"csv:{swap_csv}"
    else:
        spreads = simulate_swap_spreads(treasury, seed=seed)
        spr_src = "simulated"

    swaps = treasury + spreads / 100
    return MarketData(treasury=treasury, swaps=swaps, spreads=spreads,
                      treasury_source=tsy_src, spread_source=spr_src)
