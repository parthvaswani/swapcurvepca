"""Interactive UI:  streamlit run app.py"""
from __future__ import annotations

import os
import tempfile
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from swapspread_rv.backtest import run_backtest
from swapspread_rv.data import load_market_data, tenor_label
from swapspread_rv.pca import fit_pca, half_life
from swapspread_rv.trades import HORIZON_DAYS, evaluate, ideas_table, recommend

# ---- palette (validated reference palette, light mode) -------------------- #
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"
RED, NEUTRAL = "#e34948", "#c3c2b7"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"

st.set_page_config(page_title="Swap Spread RV", layout="wide")


def style(fig: go.Figure, title: str = "", height: int = 340, yaxis: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=INK), x=0, xanchor="left"),
        height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=40),
        paper_bgcolor="#fcfcfb", plot_bgcolor="#fcfcfb",
        font=dict(color=INK2, size=12), hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0, font=dict(color=INK2)),
        bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=AXIS, title_text=yaxis, title_font=dict(size=11))
    return fig


def zbands(fig: go.Figure, z: float):
    for lvl in (z, -z):
        fig.add_hline(y=lvl, line=dict(color=INK2, width=1, dash="dot"))
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))


# ---- cached computation ---------------------------------------------------- #
@st.cache_data(show_spinner="Loading market data…")
def get_data(source, start, csv_bytes, seed):
    path = None
    if csv_bytes:
        fd, path = tempfile.mkstemp(suffix=".csv")
        with os.fdopen(fd, "wb") as f:
            f.write(csv_bytes)
    try:
        md = load_market_data(source, str(start), None, path, seed=seed)
    finally:
        if path:
            os.remove(path)
    if csv_bytes:
        md.spread_source = "uploaded CSV"
    return md


@st.cache_data(show_spinner="Running walk-forward backtest…")
def get_backtest(spreads, window, factors, min_z):
    return run_backtest(spreads, window=window, n_factors=factors, min_z=min_z)


# ---- sidebar --------------------------------------------------------------- #
with st.sidebar:
    st.header("Data")
    source = st.radio("Treasury source", ["yfinance", "mock"], horizontal=True)
    start = st.date_input("History start", date(2019, 1, 1), min_value=date(2005, 1, 1))
    upload = st.file_uploader("Real swap rates CSV (optional)", type="csv",
                              help="Date index + columns 2Y,5Y,7Y,10Y,20Y,30Y, par swap rates in %")
    seed = st.number_input("Simulation seed", 0, 10_000, 42,
                           help="Changes the simulated swap spread path (ignored with a CSV)")

    st.header("Model")
    window = st.slider("PCA window (trading days)", 126, 1008, 504, 21)
    factors = st.slider("PCA factors", 1, 4, 3)
    kinds = st.multiselect("Structures", ["outright", "curve", "butterfly"],
                           ["outright", "curve", "butterfly"])

    st.header("Trade filters")
    min_z = st.slider("Min |z| to trade", 0.5, 3.0, 1.5, 0.1)
    max_hl = st.slider("Max half-life (days)", 5, 120, 60, 5)
    dv01 = st.number_input("DV01 on largest leg ($/bp)", 1_000, 1_000_000, 10_000, 1_000)

    st.header("Backtest")
    do_bt = st.checkbox("Run walk-forward backtest", value=False,
                        help="Takes ~30s; result is cached per setting")

md = get_data(source, start, upload.getvalue() if upload else None, int(seed))
if len(md.spreads) <= window + 20:
    st.error(f"Only {len(md.spreads)} days of data. Move the start date back or shrink the window.")
    st.stop()
if not kinds:
    st.warning("Pick at least one structure type.")
    st.stop()

fit = fit_pca(md.spreads.iloc[-window:], factors)
all_ideas = evaluate(fit, md.spreads, md.swaps.iloc[-1], md.treasury.iloc[-1], float(dv01))
ideas = [i for i in all_ideas if i.kind in kinds]
rec = recommend(ideas, min_z, max_hl)
labels = [tenor_label(t) for t in md.tenors]

# ---- header ---------------------------------------------------------------- #
st.title("Swap Spread Relative Value")
st.caption(f"As of **{md.spreads.index[-1]:%d %b %Y}** · Treasuries: **{md.treasury_source}** · "
           f"Swap spreads: **{md.spread_source}** · {window}-day PCA, {factors} factors")
if md.spread_source == "simulated":
    st.info("yfinance has no swap rates, so swap spreads are **simulated** on top of the real Treasury "
            "curve. Signals show the method, not a live market view. Upload real swap rates in the sidebar.",
            icon="ℹ️")
if md.treasury_source == "mock" and source == "yfinance":
    st.warning("yfinance request failed. Treasuries are simulated.")

if rec:
    st.success(f"**Recommended: {'LONG' if rec.direction > 0 else 'SHORT'} {rec.name}** · {rec.view}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Residual", f"{rec.signal_bp:+.2f}bp")
    c2.metric("z-score", f"{rec.zscore:+.2f}")
    c3.metric("Half-life", f"{rec.half_life:.1f}d")
    c4.metric(f"Exp. {HORIZON_DAYS}d reversion", f"{rec.expected_bp:.2f}bp")
else:
    st.warning(f"**No trade.** Nothing clears |z| ≥ {min_z} with half-life ≤ {max_hl}d. "
               f"Closest: {ideas[0].name} (z = {ideas[0].zscore:+.2f}).")
    c1, c2 = st.columns(2)
    c1.metric("Best |z|", f"{max(abs(i.zscore) for i in ideas):.2f}")
    c2.metric("Structures screened", len(ideas))

tab_rec, tab_curve, tab_pca, tab_explore, tab_bt, tab_data = st.tabs(
    ["Recommendation", "Curve & residuals", "PCA factors", "Trade explorer", "Backtest", "Data"])


def show_trade(idea, key):
    st.markdown(f"**{'LONG' if idea.direction > 0 else 'SHORT'} {idea.name}** · structure is {idea.view}.")
    legs = pd.DataFrame([{
        "Tenor": tenor_label(l.tenor),
        "Spread": l.side,
        "Swap": ("PAY fixed" if l.weight > 0 else "RECEIVE fixed"),
        "Swap notional ($mm)": round(l.swap_notional / 1e6, 1),
        "Treasury": ("BUY" if l.weight > 0 else "SELL"),
        "UST notional ($mm)": round(l.tsy_notional / 1e6, 1),
        "DV01 ($/bp)": round(l.dv01),
    } for l in idea.legs])
    st.dataframe(legs, hide_index=True, width="stretch")
    stats = pd.DataFrame({
        "Residual (bp)": [idea.signal_bp], "z-score": [idea.zscore],
        "Half-life (d)": [idea.half_life], "Vol (bp/day)": [idea.daily_vol_bp],
        f"Exp. {HORIZON_DAYS}d (bp)": [idea.expected_bp], "Score": [idea.score],
    }).round(2)
    st.dataframe(stats, hide_index=True, width="stretch")
    ex = idea.exposures.where(idea.exposures.abs() > 5e-4, 0.0)
    st.caption("Factor exposure of the weights: " + ", ".join(f"{k} {v:+.3f}" for k, v in ex.items())
               + f" · Exit: back inside ±0.25 sd, stop at {abs(idea.zscore) + 1.5:.1f} sd, "
               f"or {2 * HORIZON_DAYS}-day time stop.")
    z = idea.signal_history / idea.signal_history.std()
    fig = go.Figure(go.Scatter(x=z.index, y=z.values, mode="lines", line=dict(color=BLUE, width=2),
                               name="Residual z", hovertemplate="%{y:+.2f}σ<extra></extra>"))
    zbands(fig, min_z)
    fig.add_trace(go.Scatter(x=[z.index[-1]], y=[z.iloc[-1]], mode="markers", name="Today",
                             marker=dict(color=BLUE, size=10, line=dict(color="#fcfcfb", width=2)),
                             hovertemplate="Today %{y:+.2f}σ<extra></extra>"))
    st.plotly_chart(style(fig, f"{idea.name}: residual z-score (dotted = entry threshold)", 340, "z"),
                    width="stretch", key=f"z_{key}")


# ---- tabs ------------------------------------------------------------------ #
with tab_rec:
    if rec:
        show_trade(rec, "rec")
    else:
        st.write(f"Nothing clears |z| ≥ {min_z} with half-life ≤ {max_hl}d. Closest candidate:")
        show_trade(ideas[0], "closest")

with tab_curve:
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=labels, y=md.spreads.iloc[-1], mode="lines+markers", name="Actual",
                                 line=dict(color=BLUE, width=2), marker=dict(size=9),
                                 hovertemplate="%{y:.1f}bp"))
        fig.add_trace(go.Scatter(x=labels, y=fit.fitted.iloc[-1], mode="lines+markers", name="PCA fair",
                                 line=dict(color=ORANGE, width=2, dash="dash"), marker=dict(size=9, symbol="square"),
                                 hovertemplate="%{y:.1f}bp"))
        st.plotly_chart(style(fig, "Swap spread curve today", yaxis="bp"), width="stretch")
    with b:
        rz = fit.residuals.iloc[-1] / fit.residuals.std()
        fig = go.Figure(go.Bar(
            x=labels, y=rz.values, marker_color=[RED if v > 0 else BLUE for v in rz.values],
            text=[f"{v:+.2f}" for v in rz.values], textposition="outside", textfont=dict(color=INK2),
            customdata=fit.residuals.iloc[-1].values,
            hovertemplate="z %{y:+.2f}<br>%{customdata:+.2f}bp<extra></extra>"))
        zbands(fig, min_z)
        style(fig, "Residual z-score by tenor", yaxis="z")
        fig.update_traces(cliponaxis=False)
        fig.update_yaxes(range=[min(-2.5, rz.min() - 0.6), max(2.5, rz.max() + 0.6)])
        fig.update_layout(hovermode="closest")
        st.plotly_chart(fig, width="stretch")
        st.caption("Red = rich (too wide, expect narrowing) · Blue = cheap (too narrow, expect widening)")

    today = pd.DataFrame({
        "UST %": md.treasury.iloc[-1], "Swap %": md.swaps.iloc[-1], "Spread bp": md.spreads.iloc[-1],
        "PCA fair bp": fit.fitted.iloc[-1], "Residual bp": fit.residuals.iloc[-1],
        "Residual z": fit.residuals.iloc[-1] / fit.residuals.std(),
        "Half-life d": [half_life(fit.residuals[c]) for c in md.tenors],
    }).round(3)
    today.index = labels
    st.dataframe(today, width="stretch")

    tenor = st.selectbox("Residual history for tenor", labels, index=labels.index("10Y") if "10Y" in labels else 0)
    t = md.tenors[labels.index(tenor)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=md.spreads.index[-window:], y=md.spreads[t].iloc[-window:], name="Actual",
                             line=dict(color=BLUE, width=2), hovertemplate="%{y:.1f}bp"))
    fig.add_trace(go.Scatter(x=fit.fitted.index, y=fit.fitted[t], name="PCA fair",
                             line=dict(color=ORANGE, width=2), hovertemplate="%{y:.1f}bp"))
    st.plotly_chart(style(fig, f"{tenor} spread vs PCA fair value", 300, "bp"), width="stretch")

with tab_pca:
    evr = fit.explained_variance_ratio
    m = st.columns(factors)
    for j in range(factors):
        m[j].metric(f"PC{j + 1} variance explained", f"{evr.iloc[j]:.1%}")
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        for j, c in enumerate(fit.factor_loadings.columns):
            fig.add_trace(go.Scatter(x=labels, y=fit.factor_loadings[c], mode="lines+markers", name=c,
                                     line=dict(color=SERIES[j], width=2), marker=dict(size=8),
                                     hovertemplate="%{y:+.3f}"))
        fig.add_hline(y=0, line=dict(color=AXIS, width=1))
        st.plotly_chart(style(fig, "Loadings (PC1 level · PC2 slope · PC3 curvature)"), width="stretch")
    with b:
        fig = go.Figure()
        for j, c in enumerate(fit.scores.columns):
            fig.add_trace(go.Scatter(x=fit.scores.index, y=fit.scores[c], name=c,
                                     line=dict(color=SERIES[j], width=2), hovertemplate="%{y:+.1f}"))
        st.plotly_chart(style(fig, "Factor scores over the window", yaxis="bp"), width="stretch")
    st.caption("Curve and butterfly trades are weighted to have zero exposure to PC1 (curves) "
               "or PC1 and PC2 (flies), so they isolate the residual instead of betting on spread level.")

with tab_explore:
    tbl = ideas_table(ideas, top=len(ideas))
    tbl["passes"] = (tbl["z"].abs() >= min_z) & (tbl["half_life_d"] <= max_hl)
    st.caption(f"{len(ideas)} structures, ranked by expected {HORIZON_DAYS}-day reversion ÷ risk. "
               f"{int(tbl['passes'].sum())} pass the current filters. Click a column header to sort.")
    st.dataframe(tbl, hide_index=True, width="stretch", height=320)
    pick = st.selectbox("Inspect a structure", [i.name for i in ideas])
    show_trade(next(i for i in ideas if i.name == pick), "explore")

with tab_bt:
    if not do_bt:
        st.write("Tick **Run walk-forward backtest** in the sidebar. It refits PCA weekly using only past data, "
                 "enters the top recommendation when flat, and exits on reversion, sign flip, stop, or time stop. "
                 "Costs: 0.25bp per leg each way. Uses all structure types.")
    else:
        bt = get_backtest(md.spreads, window, factors, min_z)
        s = bt.summary()
        k = st.columns(3)
        k[0].metric("Trades", s["trades"])
        k[1].metric("Hit rate", f"{s['hit_rate']:.0%}")
        k[2].metric("Sharpe", f"{s['sharpe']:.2f}")
        k = st.columns(3)
        k[0].metric("Avg P&L / trade", f"{s['avg_pnl_bp']:.2f}bp")
        k[1].metric("Total P&L", f"{s['total_pnl_bp']:.1f}bp")
        k[2].metric("Max drawdown", f"{s['max_drawdown_bp']:.1f}bp")
        cum = bt.pnl.cumsum()
        fig = go.Figure(go.Scatter(x=cum.index, y=cum.values, line=dict(color=BLUE, width=2),
                                   name="Cumulative P&L", hovertemplate="%{y:.1f}bp<extra></extra>"))
        st.plotly_chart(style(fig, "Cumulative P&L (bp of spread DV01, after costs)", 320, "bp"),
                        width="stretch")
        st.caption(f"In dollars at the current DV01: total ≈ ${s['total_pnl_bp'] * dv01:,.0f}. "
                   "With simulated spreads this is optimistic: the simulation builds in mean reversion.")
        st.dataframe(bt.trades.round(2), hide_index=True, width="stretch")

with tab_data:
    which = st.radio("Series", ["Swap spreads (bp)", "Treasury yields (%)", "Swap rates (%)"], horizontal=True)
    df = {"Swap spreads (bp)": md.spreads, "Treasury yields (%)": md.treasury, "Swap rates (%)": md.swaps}[which]
    fig = go.Figure()
    for j, c in enumerate(df.columns):
        fig.add_trace(go.Scatter(x=df.index, y=df[c], name=tenor_label(c),
                                 line=dict(color=SERIES[j % len(SERIES)], width=1.5)))
    st.plotly_chart(style(fig, which, 380), width="stretch")
    out = df.copy()
    out.columns = labels
    st.download_button("Download CSV", out.to_csv().encode(), file_name=f"{which.split(' (')[0].lower().replace(' ', '_')}.csv")
