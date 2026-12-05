# swapspread-rv

PCA relative-value screener for the USD SOFR swap spread curve. It finds tenors
(or combinations of tenors) where the swap spread has drifted away from what the
curve's main factors imply, ranks the trades, and recommends one with sized legs.

![dashboard](docs/dashboard.png)

## How it works

1. **Data.** Treasury yields come from yfinance (`^IRX`, `^FVX`, `^TNX`, `^TYX`),
   interpolated in log-maturity to 2Y/5Y/7Y/10Y/20Y/30Y. yfinance has **no swap
   rates**, so swap spreads are simulated on top of the real Treasury path:
   a realistic base curve, slow level/slope/curvature factors, a small link to
   yield levels, and a mean-reverting idiosyncratic piece per tenor. Plug in real
   swap rates with `--swap-csv`. If yfinance is down, Treasuries are simulated too.
2. **PCA.** Fit on the trailing window (default 504 days) of spread levels.
   The first 3 PCs (level, slope, curvature) usually explain ~97%+ of variance
   and define the *fair* curve. Residual = actual − fair.
3. **Trade universe.** Each structure is a vector of spread-DV01 weights:
   - *Outright*: one tenor's spread.
   - *Curve*: two tenors, weighted to be **PC1-neutral**.
   - *Butterfly*: three tenors, weighted to be **PC1- and PC2-neutral**.
4. **Scoring.** For each structure: residual today (bp), z-score, mean-reversion
   half-life (AR(1)), daily vol. Score = expected reversion over 20 days ÷
   (vol × √20), i.e. a Sharpe-like number for the trade.
5. **Recommendation.** Highest score with |z| ≥ 1.5 and half-life ≤ 60 days,
   translated into swap + Treasury legs with DV01 and notionals.
6. **Backtest.** Walk-forward, no look-ahead: refit weekly, enter the
   recommendation when flat, exit on reversion (|z| < 0.25), sign flip,
   stop loss (+1.5 sd), or a 40-day time stop. 0.25bp cost per leg each way.

### Leg convention

Swap spread = SOFR swap rate − Treasury yield.

| Position | Legs | Makes money when |
|---|---|---|
| Long spread | Pay fixed swap + buy Treasury | spread widens |
| Short spread | Receive fixed swap + sell Treasury | spread narrows |

## Interactive UI

```bash
streamlit run app.py
```

Sidebar controls for data source, history, swap-rate CSV upload, PCA window and
factor count, structure types, z / half-life filters, DV01 and backtest. Tabs:
recommendation with sized legs, curve vs PCA fair value, factor loadings and
scores, a sortable explorer for every structure, backtest, and raw data download.

## Usage

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m swapspread_rv                      # yfinance Treasuries + simulated spreads
python -m swapspread_rv --source mock        # fully offline
python -m swapspread_rv --swap-csv swaps.csv # real swap rates (%), columns 2Y,5Y,7Y,10Y,20Y,30Y
python -m swapspread_rv --window 252 --min-z 2 --dv01 25000 --no-backtest
pytest
```

Charts are written to `output/`.

### Example output (abridged)

```
RECOMMENDATION: LONG 2Y/10Y/30Y spread fly
  Structure is cheap (too narrow) -> expect widening
  Residual -5.85bp, z=-1.94, half-life 9.0d, vol 1.18bp/d
  Expected reversion over 20d: 4.59bp  (score 0.87)
  Legs:
    SHORT  2Y spread  ($6,380/bp): RECEIVE fixed 2Y SOFR swap $33.9mm / SELL 2Y UST $34.1mm
    LONG  10Y spread  ($10,000/bp): PAY fixed 10Y SOFR swap $12.4mm / BUY 10Y UST $13.0mm
    SHORT 30Y spread  ($3,727/bp): RECEIVE fixed 30Y SOFR swap $2.2mm / SELL 30Y UST $2.5mm
```

## Caveats

- With simulated spreads, the signals and backtest show the **method** working,
  not a real market view. The simulation builds in mean-reverting residuals, so
  the backtest is optimistic by design.
- The 2Y Treasury is interpolated between the 13-week bill and the 5Y; 7Y/20Y are
  interpolated too. Real on-the-run yields (FRED `DGS2`, `DGS7`, `DGS20`) would be better.
- Not modelled: carry/roll-down, repo / funding, on-the-run vs off-the-run,
  bond-vs-swap duration mismatch, bid/offer by tenor.

## Layout

```
swapspread_rv/
  data.py      yfinance Treasuries, spread simulation, CSV loader
  pca.py       PCA fit, residuals, half-life
  trades.py    structures (outright / curve / fly), scoring, sizing
  backtest.py  walk-forward backtest
  report.py    text report + charts
  cli.py       command line entry point
tests/         pytest suite (runs offline on mock data)
```

Not investment advice.
