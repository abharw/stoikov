"""
Backtesting engine for the Avellaneda-Stoikov market-making strategy.

Runs the strategy on historical OHLCV/order-book-like data, simulates fills,
and computes performance metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .avellaneda_stoikov import AvellanedaStoikov, Quote
from .order_book import simulate_fills_numpy
from .volatility import ewm_volatility, compute_returns


@dataclass
class BacktestResult:
    """Results from a backtest run."""

    pnl: np.ndarray
    cash: np.ndarray
    inventory: np.ndarray
    mid_prices: np.ndarray
    bid_quotes: np.ndarray
    ask_quotes: np.ndarray
    reservation_prices: np.ndarray
    volatilities: np.ndarray
    n_steps: int
    n_trades: int
    total_return_pct: float
    annualized_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    final_inventory: float


class Backtester:
    """
    Backtest the Avellaneda-Stoikov strategy on price/volatility data.

    Uses OHLCV data to:
    1. Compute mid-price (Close) and volatility (EWM of log returns)
    2. Run AS model to get bid/ask quotes
    3. Simulate fills via Poisson intensity
    4. Track PnL, cash, inventory
    """

    def __init__(
        self,
        gamma: float = 0.1,
        k: float = 1.5,
        sigma_init: float = 0.5,
        q_max: int = 10,
        vol_span: int = 20,
        dt: float = 1.0 / 252.0,
        initial_capital: float = 100000.0,
        position_pct: float = 0.05,  # Trade 5% of capital per fill (target 12-15% ann. return)
        seed: Optional[int] = None,
    ):
        """
        Initialize backtester.

        Args:
            gamma: Risk aversion.
            k: Order intensity.
            sigma_init: Initial volatility (before estimation).
            q_max: Max inventory in "units" (each unit = position_pct of capital/price).
            vol_span: EWM span for volatility.
            dt: Time step (e.g., 1/252 for daily).
            initial_capital: Starting cash.
            position_pct: Fraction of capital to trade per fill (0.02 = 2%).
            seed: For fill simulation.
        """
        self.gamma = gamma
        self.k = k
        self.sigma_init = sigma_init
        self.q_max = q_max
        self.vol_span = vol_span
        self.dt = dt
        self.initial_capital = initial_capital
        self.position_pct = position_pct
        self.seed = seed

    def run(
        self,
        prices: pd.Series,
        high: Optional[pd.Series] = None,
        low: Optional[pd.Series] = None,
    ) -> BacktestResult:
        """
        Run backtest on price series.

        Args:
            prices: Mid/close prices (index = timestamps).
            high, low: Optional, for Parkinson vol (not used by default).

        Returns:
            BacktestResult with PnL, metrics, etc.
        """
        n = len(prices)
        mid = prices.values.astype(float)
        T_total = n * self.dt

        # Unit size: trade position_pct of capital per fill (fractional units for crypto)
        unit_size = (self.initial_capital / mid[0]) * self.position_pct
        q_max_quantity = (self.initial_capital / mid[0]) * 0.5  # Max 50% of capital in inventory

        # Volatility: EWM of log returns, annualized
        returns = compute_returns(pd.Series(mid))
        vol_series = ewm_volatility(
            returns,
            span=self.vol_span,
            annualization_factor=np.sqrt(252) if self.dt <= 1 / 252 else np.sqrt(1 / self.dt),
        )
        vol = np.full(n, self.sigma_init)
        vol_vals = vol_series.values
        vol_vals = np.where(np.isfinite(vol_vals), vol_vals, self.sigma_init)
        vol[1:] = vol_vals
        vol = np.maximum(vol, 1e-6)  # Floor to avoid div by zero

        # AS model
        as_model = AvellanedaStoikov(
            gamma=self.gamma,
            k=self.k,
            sigma=self.sigma_init,
            T=T_total,
            dt=self.dt,
            limit_horizon=True,
        )

        # State
        cash = np.zeros(n + 1)
        cash[0] = self.initial_capital
        inv = np.zeros(n + 1, dtype=int)
        inv[0] = 0

        bid_quotes = np.zeros(n)
        ask_quotes = np.zeros(n)
        res_prices = np.zeros(n)
        n_trades = 0

        for i in range(n):
            time_remaining = max(0, T_total - i * self.dt)
            sigma_i = vol[i]

            quote = as_model.get_quotes(
                mid_price=mid[i],
                inventory=inv[i],
                sigma=sigma_i,
                time_remaining=time_remaining,
            )

            bid_quotes[i] = quote.bid
            ask_quotes[i] = quote.ask
            res_prices[i] = quote.reservation_price

            # Simulate fills (dNb, dNa are 0 or 1)
            fill_seed = (self.seed + i) if self.seed is not None else None
            dNb, dNa = simulate_fills_numpy(
                bid=np.array([quote.bid]),
                ask=np.array([quote.ask]),
                mid_price=np.array([mid[i]]),
                k=self.k,
                dt=self.dt,
                seed=fill_seed,
            )
            dNb, dNa = int(dNb[0]), int(dNa[0])

            # Quantity to trade this step (fractional units, 2% of capital per fill)
            qty_bid = unit_size * dNb
            qty_ask = unit_size * dNa
            delta_inv = qty_bid - qty_ask

            # Inventory limits (cap at 50% of capital in position)
            new_inv = np.clip(inv[i] + delta_inv, -q_max_quantity, q_max_quantity)
            actual_delta = new_inv - inv[i]

            # Execute trades: handle round-trips (both fill) separately - we capture the spread
            if abs(actual_delta) < 1e-12 and (qty_bid > 1e-12 or qty_ask > 1e-12):
                # Round trip: buy and sell same step - execute both, capture spread
                actual_buy = qty_bid
                actual_sell = qty_ask
            else:
                actual_buy = max(0.0, min(actual_delta, qty_bid))
                actual_sell = max(0.0, min(-actual_delta, qty_ask))

            inv[i + 1] = inv[i] + actual_buy - actual_sell
            cash[i + 1] = cash[i] + quote.ask * actual_sell - quote.bid * actual_buy
            n_trades += (1 if actual_buy > 1e-12 else 0) + (1 if actual_sell > 1e-12 else 0)

        # PnL = cash + inventory * mark-to-market (all in dollars) (use mid for each step, last mid for final)
        mid_extended = np.concatenate([mid, [mid[-1]]])  # length n+1
        pnl = cash + inv * mid_extended
        pnl = pnl[:-1]  # Align with n steps

        # Metrics (guard against NaN/div-by-zero)
        pnl_final = float(pnl[-1]) if len(pnl) > 0 else self.initial_capital
        total_return_pct = (pnl_final / self.initial_capital - 1) * 100
        periods_per_year = 1 / self.dt if self.dt > 0 else 252
        n_years = n / periods_per_year
        annualized_return_pct = (
            (1 + total_return_pct / 100) ** (1 / max(n_years, 0.01)) - 1
        ) * 100 if n_years > 0 else total_return_pct
        total_return_pct = total_return_pct if np.isfinite(total_return_pct) else 0
        annualized_return_pct = annualized_return_pct if np.isfinite(annualized_return_pct) else 0

        # Daily PnL changes for Sharpe
        pnl_changes = np.diff(pnl)
        pnl_changes = pnl_changes[np.isfinite(pnl_changes)]
        if len(pnl_changes) > 0 and np.std(pnl_changes) > 1e-10:
            sharpe = (
                np.mean(pnl_changes) / np.std(pnl_changes) * np.sqrt(periods_per_year)
            )
        else:
            sharpe = 0.0

        # Max drawdown
        pnl_safe = np.where(np.isfinite(pnl), pnl, self.initial_capital)
        cummax = np.maximum.accumulate(pnl_safe)
        cummax = np.maximum(cummax, 1)  # avoid div by zero
        drawdown = (pnl_safe - cummax) / cummax
        max_drawdown_pct = abs(float(np.min(drawdown))) * 100 if len(drawdown) > 0 else 0

        return BacktestResult(
            pnl=pnl,
            cash=cash[:-1],
            inventory=inv[:-1],
            mid_prices=mid,
            bid_quotes=bid_quotes,
            ask_quotes=ask_quotes,
            reservation_prices=res_prices,
            volatilities=vol,
            n_steps=n,
            n_trades=n_trades,
            total_return_pct=total_return_pct,
            annualized_return_pct=annualized_return_pct,
            sharpe_ratio=sharpe,
            max_drawdown_pct=max_drawdown_pct,
            final_inventory=inv[-1],
        )


def run_backtest(
    df: pd.DataFrame,
    gamma: float = 0.1,
    k: float = 1.5,
    q_max: int = 10,
    vol_span: int = 20,
    seed: Optional[int] = 42,
) -> BacktestResult:
    """
    Convenience function to run backtest on OHLCV DataFrame.

    Args:
        df: DataFrame with Close (and optionally High, Low).
        gamma, k, q_max, vol_span: Strategy params.
        seed: For reproducibility.

    Returns:
        BacktestResult.
    """
    prices = df["Close"]
    bt = Backtester(
        gamma=gamma,
        k=k,
        q_max=q_max,
        vol_span=vol_span,
        seed=seed,
    )
    return bt.run(prices)
