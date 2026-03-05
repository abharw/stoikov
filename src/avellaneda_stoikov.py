"""
Avellaneda-Stoikov Market-Making Model

Implements inventory-aware pricing and optimal bid/ask spread from:
"High-Frequency Trading in a Limit Order Book" - Avellaneda & Stoikov (2008)

Key formulas:
- Reservation price: r = s - q * gamma * sigma^2 * (T - t)
- Optimal spread: (2/gamma) * ln(1 + gamma/k)
- Optimal quotes: bid = r - spread/2, ask = r + spread/2
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class Quote:
    """Bid/ask quote from the AS model."""

    bid: float
    ask: float
    reservation_price: float
    spread: float
    mid_price: float
    inventory: float


class AvellanedaStoikov:
    """
    Avellaneda-Stoikov market-making model.

    Computes optimal bid and ask quotes given:
    - Mid price (s)
    - Current inventory (q)
    - Volatility (sigma)
    - Time remaining (T - t)
    - Risk aversion (gamma)
    - Order intensity parameter (k)
    """

    def __init__(
        self,
        gamma: float = 0.1,
        k: float = 1.5,
        sigma: float = 0.02,
        T: float = 1.0,
        dt: float = 1.0 / 252.0,  # One day in years
        limit_horizon: bool = True,
    ):
        """
        Initialize the AS model.

        Args:
            gamma: Risk aversion coefficient. Higher = more conservative, wider spreads.
            k: Order arrival intensity parameter. Higher = more liquid market.
            sigma: Volatility (annualized). Can be updated per-step.
            T: Total time horizon (e.g., 1 day = 1.0).
            dt: Time step size.
            limit_horizon: If True, use finite-horizon formulas.
        """
        self.gamma = gamma
        self.k = k
        self.sigma = sigma
        self.T = T
        self.dt = dt
        self.limit_horizon = limit_horizon

    def reservation_price(
        self,
        mid_price: float,
        inventory: float,
        time_remaining: Optional[float] = None,
    ) -> float:
        """
        Compute reservation price (indifference price).

        r = s - q * gamma * sigma^2 * (T - t)

        When long (q > 0), reservation price is below mid to incentivize selling.
        When short (q < 0), reservation price is above mid to incentivize buying.

        Args:
            mid_price: Current mid-market price.
            inventory: Current position (positive = long).
            time_remaining: Time left in horizon. Defaults to T - t from last step.

        Returns:
            Reservation price.
        """
        if time_remaining is None:
            time_remaining = self.T

        r = mid_price - inventory * self.gamma * (self.sigma ** 2) * time_remaining
        return r

    def optimal_spread(self, mid_price: float = 1.0) -> float:
        """
        Compute optimal bid-ask spread (finite horizon, simplified).

        spread = (2 / gamma) * ln(1 + gamma / k)
        Returns spread in same units as mid_price.
        For scale-invariant assets (crypto), we apply as % of mid.
        """
        if self.limit_horizon:
            spread_pct = (2.0 / self.gamma) * math.log(1.0 + self.gamma / self.k)
        else:
            spread_pct = (
                self.gamma * (self.sigma ** 2) * self.T
                + (2.0 / self.gamma) * math.log(1.0 + self.gamma / self.k)
            )
        # Scale by mid: base spread_pct ~1.28 -> 1.28% of mid for crypto (reasonable bid-ask)
        return mid_price * spread_pct * 0.01  # ~1.3% spread for gamma=0.1, k=1.5

    def get_quotes(
        self,
        mid_price: float,
        inventory: float,
        sigma: Optional[float] = None,
        time_remaining: Optional[float] = None,
    ) -> Quote:
        """
        Compute optimal bid and ask quotes.

        Args:
            mid_price: Current mid-market price.
            inventory: Current position.
            sigma: Override volatility for this step (optional).
            time_remaining: Override time remaining (optional).

        Returns:
            Quote with bid, ask, reservation price, and spread.
        """
        if sigma is not None:
            self.sigma = sigma

        r = self.reservation_price(mid_price, inventory, time_remaining)
        spread = self.optimal_spread(mid_price)

        bid = r - spread / 2.0
        ask = r + spread / 2.0

        return Quote(
            bid=bid,
            ask=ask,
            reservation_price=r,
            spread=spread,
            mid_price=mid_price,
            inventory=inventory,
        )
