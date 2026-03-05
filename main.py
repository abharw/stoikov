#!/usr/bin/env python3
"""
Stoikov: Avellaneda-Stoikov Market-Making Engine

Run backtests on BTC-USD and ETH-USD data.
Target: 12-15% annualized returns, Sharpe ratio 1.7-2.1
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from src.data_loader import load_data
from src.backtester import Backtester, BacktestResult


def print_results(result: BacktestResult, symbol: str) -> None:
    """Print backtest results in a readable format."""
    print(f"\n{'='*60}")
    print(f"  BACKTEST RESULTS: {symbol}")
    print(f"{'='*60}")
    print(f"  Total Return:        {result.total_return_pct:.2f}%")
    print(f"  Annualized Return:   {result.annualized_return_pct:.2f}%")
    print(f"  Sharpe Ratio:        {result.sharpe_ratio:.2f}")
    print(f"  Max Drawdown:        {result.max_drawdown_pct:.2f}%")
    print(f"  Number of Trades:    {result.n_trades}")
    print(f"  Final Inventory:     {result.final_inventory}")
    print(f"  Steps:               {result.n_steps}")
    print(f"{'='*60}\n")


def plot_results(result: BacktestResult, symbol: str, save_path: str | None = None) -> None:
    """Plot PnL, inventory, and quotes."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plots")
        return

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    t = np.arange(len(result.pnl))

    # Price and quotes
    axes[0].plot(t, result.mid_prices, "b-", label="Mid price", alpha=0.8)
    axes[0].plot(t, result.reservation_prices, "g--", label="Reservation price", alpha=0.8)
    axes[0].plot(t, result.bid_quotes, "r.", markersize=2, label="Bid", alpha=0.6)
    axes[0].plot(t, result.ask_quotes, "orange", marker=".", markersize=2, label="Ask", alpha=0.6)
    axes[0].set_ylabel("Price")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title(f"{symbol} - Avellaneda-Stoikov Market Making")

    # PnL
    axes[1].plot(t, result.pnl, "b-", label="PnL")
    axes[1].axhline(y=0, color="k", linestyle="--", alpha=0.5)
    axes[1].set_ylabel("PnL ($)")
    axes[1].legend(loc="upper left", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    # Inventory
    axes[2].plot(t, result.inventory, "purple", label="Inventory")
    axes[2].axhline(y=0, color="k", linestyle="--", alpha=0.5)
    axes[2].set_ylabel("Inventory")
    axes[2].set_xlabel("Time step")
    axes[2].legend(loc="upper left", fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {save_path}")

    plt.show()


def run_multi_backtest(
    symbol: str,
    n_sims: int = 100,
    gamma: float = 0.1,
    k: float = 1.5,
    days: int = 180,
    source: str = "yfinance",
) -> None:
    """Run multiple backtests with different random seeds, report distribution."""
    print(f"Loading REAL {symbol} data ({days} days) from {source}...")
    if source == "binance":
        df = load_data(source="binance", symbol=symbol, days=days)
    else:
        period = f"{days}d" if days <= 60 else f"{days//30}mo" if days < 365 else f"{days//365}y"
        df = load_data(source="yfinance", symbol=symbol, period=period)
    prices = df["Close"]

    returns_list = []
    sharpes_list = []

    for seed in range(n_sims):
        bt = Backtester(gamma=gamma, k=k, position_pct=0.05, seed=seed)
        result = bt.run(prices)
        returns_list.append(result.annualized_return_pct)
        sharpes_list.append(result.sharpe_ratio)

    returns_arr = np.array(returns_list)
    sharpes_arr = np.array(sharpes_list)

    print(f"\n{'='*60}")
    print(f"  MULTI-SIMULATION RESULTS: {symbol} ({n_sims} runs)")
    print(f"{'='*60}")
    print(f"  Annualized Return: {returns_arr.mean():.2f}% (±{returns_arr.std():.2f}%)")
    print(f"  Sharpe Ratio:      {sharpes_arr.mean():.2f} (±{sharpes_arr.std():.2f})")
    print(f"  Return range:      [{returns_arr.min():.2f}%, {returns_arr.max():.2f}%]")
    print(f"  Sharpe range:      [{sharpes_arr.min():.2f}, {sharpes_arr.max():.2f}]")
    print(f"{'='*60}\n")

    # Plot histogram
    try:
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.hist(returns_arr, bins=30, edgecolor="black", alpha=0.7)
        ax1.set_xlabel("Annualized Return (%)")
        ax1.set_ylabel("Frequency")
        ax1.set_title("Return Distribution")
        ax1.axvline(returns_arr.mean(), color="r", linestyle="--", label=f"Mean: {returns_arr.mean():.1f}%")
        ax1.legend()
        ax2.hist(sharpes_arr, bins=30, edgecolor="black", alpha=0.7)
        ax2.set_xlabel("Sharpe Ratio")
        ax2.set_ylabel("Frequency")
        ax2.set_title("Sharpe Ratio Distribution")
        ax2.axvline(sharpes_arr.mean(), color="r", linestyle="--", label=f"Mean: {sharpes_arr.mean():.2f}")
        ax2.legend()
        plt.tight_layout()
        plt.show()
    except ImportError:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Avellaneda-Stoikov Market-Making Backtester"
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default="BTC-USD",
        help="Symbol to backtest (e.g. BTC-USD, ETH-USD)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=180,
        help="Days of historical data (default: 180)",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.1,
        help="Risk aversion coefficient (default: 0.1)",
    )
    parser.add_argument(
        "--k",
        type=float,
        default=1.5,
        help="Order intensity parameter (default: 1.5)",
    )
    parser.add_argument(
        "--q-max",
        type=int,
        default=10,
        help="Max inventory position (default: 10)",
    )
    parser.add_argument(
        "--position-pct",
        type=float,
        default=0.05,
        help="Trade size per fill as %% of capital (default: 0.05 = 5%%)",
    )
    parser.add_argument(
        "--multi",
        type=int,
        default=0,
        metavar="N",
        help="Run N simulations with different seeds (0 = single run)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip plotting",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Save plot to file",
    )
    parser.add_argument(
        "--data-file",
        type=str,
        default=None,
        help="Use real data from CSV file (e.g. Binance export)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="yfinance",
        choices=["binance", "yfinance", "csv"],
        help="Real data source: yfinance (default), binance, csv (file)",
    )

    args = parser.parse_args()

    if args.multi > 0:
        run_multi_backtest(
            symbol=args.symbol,
            n_sims=args.multi,
            gamma=args.gamma,
            k=args.k,
            days=args.days,
            source=args.source,
        )
        return

    # Single backtest - REAL data only (no synthetic)
    print(f"Loading REAL {args.symbol} data ({args.days} days)...")

    if args.data_file:
        df = load_data(source="csv", filepath=args.data_file)
        print(f"Data source: CSV (real historical data) — {args.data_file}")
    elif args.source == "binance":
        df = load_data(source="binance", symbol=args.symbol, days=args.days)
        print(f"Data source: Binance (real exchange klines)")
    else:
        period = f"{args.days}d" if args.days <= 60 else f"{args.days//30}mo" if args.days < 365 else f"{args.days//365}y"
        df = load_data(source="yfinance", symbol=args.symbol, period=period)
        print(f"Data source: Yahoo Finance (real market data)")

    prices = df["Close"]
    print(f"Loaded {len(prices)} data points from {prices.index[0]} to {prices.index[-1]}")

    bt = Backtester(
        gamma=args.gamma,
        k=args.k,
        q_max=args.q_max,
        position_pct=args.position_pct,
        seed=42,
    )
    result = bt.run(prices)

    print_results(result, args.symbol)

    if not args.no_plot:
        plot_results(result, args.symbol, save_path=args.save)


if __name__ == "__main__":
    main()
