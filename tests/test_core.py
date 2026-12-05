import numpy as np
import pandas as pd
import pytest

from swapspread_rv.backtest import run_backtest
from swapspread_rv.data import interpolate_curve, load_market_data, load_swap_csv
from swapspread_rv.pca import fit_pca, half_life
from swapspread_rv.trades import build_structures, evaluate, recommend


@pytest.fixture(scope="module")
def md():
    return load_market_data("mock", start="2021-01-01", end="2024-12-31", seed=1)


def test_mock_data_shapes(md):
    assert md.treasury.shape == md.spreads.shape == md.swaps.shape
    assert not md.spreads.isna().any().any()
    np.testing.assert_allclose(md.swaps - md.treasury, md.spreads / 100, atol=1e-12)
    # spreads in a sane negative range for the SOFR era
    assert md.spreads.iloc[-1].between(-200, 50).all()


def test_interpolation_hits_anchors():
    anchors = pd.DataFrame([[4.0, 4.5, 5.0]], columns=[0.25, 5.0, 10.0])
    out = interpolate_curve(anchors, [5.0, 10.0, 7.0])
    assert out.iloc[0, 0] == pytest.approx(4.5)
    assert out.iloc[0, 1] == pytest.approx(5.0)
    assert 4.5 < out.iloc[0, 2] < 5.0


def test_pca_reconstruction(md):
    fit = fit_pca(md.spreads.iloc[-504:], 3)
    np.testing.assert_allclose(fit.fitted + fit.residuals, md.spreads.iloc[-504:], atol=1e-9)
    # loadings orthonormal
    V = fit.loadings.to_numpy()
    np.testing.assert_allclose(V.T @ V, np.eye(V.shape[1]), atol=1e-9)
    # residuals orthogonal to retained factors
    assert np.abs(fit.residuals.to_numpy() @ fit.factor_loadings.to_numpy()).max() < 1e-8
    assert fit.explained_variance_ratio.iloc[:3].sum() > 0.8


def test_structures_are_factor_neutral(md):
    fit = fit_pca(md.spreads.iloc[-504:], 3)
    for kind, _, w in build_structures(fit):
        ex = fit.exposures(w)
        if kind == "curve":
            assert abs(ex["PC1"]) < 1e-10
        if kind == "butterfly":
            assert abs(ex["PC1"]) < 1e-10 and abs(ex["PC2"]) < 1e-10


def test_half_life_recovers_ar1():
    rng = np.random.default_rng(0)
    b = 0.5 ** (1 / 10)  # true half-life 10d
    x = np.zeros(20_000)
    for i in range(1, len(x)):
        x[i] = b * x[i - 1] + rng.standard_normal()
    assert half_life(pd.Series(x)) == pytest.approx(10, rel=0.1)
    assert half_life(pd.Series(np.cumsum(rng.standard_normal(5000)))) > 200


def test_recommendation_direction_and_legs(md):
    spreads = md.spreads.copy()
    # inject a 10bp cheapening of the 10Y spread on the last day
    spreads.iloc[-1, spreads.columns.get_loc(10.0)] -= 10
    fit = fit_pca(spreads.iloc[-504:], 3)
    ideas = evaluate(fit, spreads, md.swaps.iloc[-1], md.treasury.iloc[-1], 10_000)
    rec = recommend(ideas, min_z=1.5)
    assert rec is not None
    assert 10.0 in [leg.tenor for leg in rec.legs]
    leg10 = next(l for l in rec.legs if l.tenor == 10.0)
    assert leg10.weight > 0, "cheap 10Y spread should be bought (pay fixed / buy UST)"
    assert max(abs(l.dv01) for l in rec.legs) == pytest.approx(10_000)


def test_swap_csv_roundtrip(md, tmp_path):
    path = tmp_path / "swaps.csv"
    sw = md.swaps.copy()
    sw.columns = [f"{int(c)}Y" for c in sw.columns]
    sw.to_csv(path)
    spreads = load_swap_csv(str(path), md.treasury)
    np.testing.assert_allclose(spreads.to_numpy(), md.spreads.to_numpy(), atol=1e-9)


def test_backtest_runs(md):
    res = run_backtest(md.spreads, window=252, refit_every=10)
    s = res.summary()
    assert s["trades"] > 0
    assert len(res.pnl) == len(md.spreads) - 252
