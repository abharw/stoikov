"""
Volatility estimation for the Avellaneda-Stoikov model.

Supports:
- Rolling standard deviation (historical vol)
- Exponentially weighted moving average (EWM) volatility
- Parkinson (high-low) estimator
"""

from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np
import pandas as pd


def rolling_volatility(
    returns: Union[pd.Series, np.ndarray],
    window: int = 20,
    annualization_factor: float = np.sqrt(252),
) -> pd.Series:
    """
    Rolling standard deviation of returns (historical volatility).

    Args:
        returns: Log or simple returns.
        window: Rolling window size.
        annualization_factor: Scale to annualized vol (sqrt(252) for daily).

    Returns:
        Rolling volatility series.
    """
    if isinstance(returns, np.ndarray):
        returns = pd.Series(returns)

    vol = returns.rolling(window=window, min_periods=1).std()
    return vol * annualization_factor


def ewm_volatility(
    returns: Union[pd.Series, np.ndarray],
    span: int = 20,
    annualization_factor: float = np.sqrt(252),
) -> pd.Series:
    """
    Exponentially weighted moving volatility.

    More responsive to recent volatility changes than rolling vol.

    Args:
        returns: Log or simple returns.
        span: EWM span (similar to window for weight decay).
        annualization_factor: Scale to annualized vol.

    Returns:
        EWM volatility series.
    """
    if isinstance(returns, np.ndarray):
        returns = pd.Series(returns)

    vol = returns.ewm(span=span, adjust=False).std()
    return vol * annualization_factor


def parkinson_volatility(
    high: Union[pd.Series, np.ndarray],
    low: Union[pd.Series, np.ndarray],
    annualization_factor: float = np.sqrt(252),
) -> pd.Series:
    """
    Parkinson volatility estimator using high-low range.

    More efficient than close-to-close when high/low available.

    σ² = (1 / (4 ln 2)) * (ln(H/L))²

    Args:
        high: High prices.
        low: Low prices.
        annualization_factor: Scale to annualized vol.

    Returns:
        Parkinson volatility series.
    """
    if isinstance(high, np.ndarray):
        high = pd.Series(high)
        low = pd.Series(low)

    log_hl = np.log(high / low)
    var = (log_hl ** 2) / (4.0 * math.log(2))
    vol = np.sqrt(var)
    return vol * annualization_factor


def estimate_volatility(
    prices: Union[pd.Series, np.ndarray],
    method: str = "ewm",
    **kwargs,
) -> pd.Series:
    """
    Estimate volatility from price series.

    Args:
        prices: Price series (e.g., mid or close).
        method: "ewm" | "rolling" | "parkinson" (needs high/low).
        **kwargs: Passed to the specific estimator.

    Returns:
        Volatility series (annualized).
    """
    if isinstance(prices, np.ndarray):
        prices = pd.Series(prices)

    returns = np.log(prices / prices.shift(1)).dropna()

    if method == "ewm":
        return ewm_volatility(returns, **kwargs)
    elif method == "rolling":
        return rolling_volatility(returns, **kwargs)
    else:
        raise ValueError(f"Unknown method: {method}")


def compute_returns(prices: pd.Series) -> pd.Series:
    """Log returns from price series."""
    return np.log(prices / prices.shift(1)).dropna()
