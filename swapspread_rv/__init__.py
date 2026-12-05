"""PCA-based relative value on the USD swap spread curve."""
from .data import MarketData, load_market_data
from .pca import PCAFit, fit_pca, half_life
from .trades import TradeIdea, evaluate, recommend

__all__ = ["MarketData", "load_market_data", "PCAFit", "fit_pca", "half_life",
           "TradeIdea", "evaluate", "recommend"]
__version__ = "0.1.0"
