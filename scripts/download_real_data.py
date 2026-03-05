#!/usr/bin/env python3
"""
Download REAL historical market data for backtesting.

Sources:
- yfinance: Yahoo Finance (BTC-USD, ETH-USD, etc.) - free, no API key
- Data is live historical OHLCV from real exchanges
"""

import argparse
from pathlib import Path

import pandas as pd

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_from_yfinance


def main():
    parser = argparse.ArgumentParser(description="Download real market data for backtesting")
    parser.add_argument("--symbol", default="BTC-USD", help="e.g. BTC-USD, ETH-USD")
    parser.add_argument("--period", default="1y", help="1mo, 3mo, 6mo, 1y, 2y")
    parser.add_argument("--output", "-o", default=None, help="Output CSV path")
    parser.add_argument("--list", action="store_true", help="Show supported symbols")
    args = parser.parse_args()

    if args.list:
        print("Supported symbols (Yahoo Finance): BTC-USD, ETH-USD, SOL-USD, etc.")
        return

    print(f"Downloading REAL data for {args.symbol} (period={args.period})...")
    df = load_from_yfinance(symbol=args.symbol, period=args.period)
    # DataFrame has DatetimeIndex from load_from_yfinance

    out_path = args.output or Path("data") / f"{args.symbol.replace('-', '_')}_real.csv"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path)
    print(f"Saved {len(df)} rows of REAL data to {out_path}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")


if __name__ == "__main__":
    main()
