"""PCA on the swap spread curve.

The first ``k`` principal components of spread *levels* (level / slope /
curvature) define the "fair" curve. Whatever the factors can't explain is the
residual: a tenor-specific dislocation that should mean-revert.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PCAFit:
    mean: pd.Series                 # bp, per tenor
    loadings: pd.DataFrame          # index = tenors, columns = PC1..PCn (unit vectors)
    eigenvalues: pd.Series
    n_factors: int
    scores: pd.DataFrame            # factor scores over the fit window
    fitted: pd.DataFrame            # factor-implied spreads (bp)
    residuals: pd.DataFrame         # actual - fitted (bp)

    @property
    def explained_variance_ratio(self) -> pd.Series:
        return self.eigenvalues / self.eigenvalues.sum()

    @property
    def factor_loadings(self) -> pd.DataFrame:
        return self.loadings.iloc[:, : self.n_factors]

    def exposures(self, weights: pd.Series) -> pd.Series:
        """Exposure of a spread portfolio (bp-weights per tenor) to each retained PC."""
        w = weights.reindex(self.loadings.index).fillna(0.0)
        return self.factor_loadings.T @ w


def fit_pca(spreads: pd.DataFrame, n_factors: int = 3) -> PCAFit:
    X = spreads.dropna()
    mu = X.mean()
    Xc = X - mu
    cov = np.cov(Xc.to_numpy(), rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]

    # Sign convention: PC1 positive on average (level), PC2 rising with tenor (slope),
    # PC3 positive in the belly (curvature).
    for j in range(evecs.shape[1]):
        v = evecs[:, j]
        if j == 0:
            flip = v.sum() < 0
        elif j == 1:
            flip = v[-1] - v[0] < 0
        else:
            mid = len(v) // 2
            flip = v[mid] < 0
        if flip:
            evecs[:, j] = -v

    cols = [f"PC{i + 1}" for i in range(len(evals))]
    loadings = pd.DataFrame(evecs, index=X.columns, columns=cols)
    V = evecs[:, :n_factors]
    scores = Xc.to_numpy() @ V
    fitted = pd.DataFrame(scores @ V.T, index=X.index, columns=X.columns) + mu
    return PCAFit(
        mean=mu,
        loadings=loadings,
        eigenvalues=pd.Series(evals, index=cols),
        n_factors=n_factors,
        scores=pd.DataFrame(scores, index=X.index, columns=cols[:n_factors]),
        fitted=fitted,
        residuals=X - fitted,
    )


def half_life(series: pd.Series) -> float:
    """Mean-reversion half-life (days) from an AR(1) fit; inf if not mean-reverting."""
    s = series.dropna().to_numpy()
    if len(s) < 20:
        return float("inf")
    x, y = s[:-1], s[1:]
    x_c = x - x.mean()
    b = (x_c @ (y - y.mean())) / (x_c @ x_c)
    if not 0 < b < 1:
        return float("inf")
    return float(-np.log(2) / np.log(b))
