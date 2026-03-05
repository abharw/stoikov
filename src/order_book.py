"""
Order book simulation for Avellaneda-Stoikov backtesting.

Simulates when market orders hit our limit quotes using Poisson arrival intensity:
  λ(δ) = A * exp(-k * δ)

where δ is the distance from mid-price to our quote.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Trade:
    """Simulated fill."""

    timestamp: int
    price: float
    side: str  # "bid" or "ask"
    quantity: int  # Always 1 for simplicity
    mid_price: float


def _order_arrival_probability(
    delta: float,
    k: float,
    A: float,
    dt: float,
) -> float:
    """
    Probability of order arrival in time step dt.

    Intensity: λ(δ) = A * exp(-k * δ)
    P(arrival in dt) ≈ 1 - exp(-λ * dt)

    Args:
        delta: Distance from mid to our quote (positive).
        k: Order intensity decay.
        A: Base intensity.
        dt: Time step.

    Returns:
        Probability of fill in this step.
    """
    intensity = A * math.exp(-k * delta)
    return 1.0 - math.exp(-intensity * dt)


def simulate_fills(
    bid: float,
    ask: float,
    mid_price: float,
    k: float,
    dt: float,
    rng: Optional[random.Random] = None,
) -> tuple[int, int]:
    """
    Simulate bid and ask fills for one time step.

    Uses Poisson arrival: orders more likely to hit quotes closer to mid.

    Args:
        bid: Our bid price.
        ask: Our ask price.
        mid_price: Current mid price.
        k: Order intensity parameter.
        dt: Time step.
        rng: Random number generator for reproducibility.

    Returns:
        (dNb, dNa) - number of bid fills, number of ask fills.
    """
    if rng is None:
        rng = random

    # Distance from mid to our quotes (in "ticks" or % of price)
    # Normalize by mid to get scale-invariant delta
    delta_bid = abs(mid_price - bid) / mid_price if mid_price > 0 else 0
    delta_ask = abs(ask - mid_price) / mid_price if mid_price > 0 else 0

    # Base intensity: higher A = more fills. Tuned for ~30-50% fill prob when at mid
    M = 0.006  # half-spread in % (our spread ~1.3%, so half ~0.65%)
    A = 2.0 / (dt * math.exp(k * M / 2))

    prob_bid = _order_arrival_probability(delta_bid, k, A, dt)
    prob_ask = _order_arrival_probability(delta_ask, k, A, dt)

    dNb = 1 if rng.random() < prob_bid else 0
    dNa = 1 if rng.random() < prob_ask else 0

    return dNb, dNa


def simulate_fills_numpy(
    bid: np.ndarray,
    ask: np.ndarray,
    mid_price: np.ndarray,
    k: float,
    dt: float,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized fill simulation for backtesting.

    Args:
        bid, ask, mid_price: Arrays of quotes/prices.
        k, dt: Model parameters.
        seed: For reproducibility.

    Returns:
        (dNb_arr, dNa_arr): Arrays of fill counts per step.
    """
    n = len(mid_price)
    if seed is not None:
        np.random.seed(seed)

    delta_bid = np.abs(mid_price - bid) / np.maximum(mid_price, 1e-10)
    delta_ask = np.abs(ask - mid_price) / np.maximum(mid_price, 1e-10)

    M = 0.006
    A = 2.0 / (dt * math.exp(k * M / 2))

    lambda_bid = A * np.exp(-k * delta_bid)
    lambda_ask = A * np.exp(-k * delta_ask)

    prob_bid = 1.0 - np.exp(-lambda_bid * dt)
    prob_ask = 1.0 - np.exp(-lambda_ask * dt)

    dNb = (np.random.random(n) < prob_bid).astype(int)
    dNa = (np.random.random(n) < prob_ask).astype(int)

    return dNb, dNa
