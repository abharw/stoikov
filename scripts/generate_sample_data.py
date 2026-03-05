#!/usr/bin/env python3
"""
Generate synthetic order-book-like data for backtesting when real data is unavailable.

Uses geometric Brownian motion to simulate price paths.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_gbm_prices(
    S0: float = 100.0,
    mu: float = 0.0003,
    sigma: float = 0.02,
    n_days: int = 180,
    seed: int | None = 42,
) -> pd.DataFrame:
    """
    Generate OHLCV data using Geometric Brownian Motion.

    dS = mu*S*dt + sigma*S*dW
    """
    if seed is not None:
        np.random.seed(seed)

    dt = 1 / 252
    n = n_days

    # Daily returns
    z = np.random.standard_normal(n)
    returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z

    close = S0 * np.exp(np.cumsum(returns))
    close = np.concatenate([[S0], close])

    # Simple OHLC from close (approximation)
    open_ = close[:-1]
    high = close[1:] * (1 + np.abs(np.random.standard_normal(n) * 0.005))
    low = close[1:] * (1 - np.abs(np.random.standard_normal(n) * 0.005))
    high = np.maximum(high, np.maximum(open_, close[1:]))
    low = np.minimum(low, np.minimum(open_, close[1:]))
    close_final = close[1:]

    volume = np.random.lognormal(10, 1, n).astype(int)

    dates = pd.date_range(end=pd.Timestamp.today(), periods=n, freq="D")
    df = pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close_final,
            "Volume": volume,
        },
        index=dates,
    )
    df.index.name = "Date"
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", "-o", default="data/sample_btc.csv")
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--btc", action="store_true", help="Use BTC-like params (~40000)")
    args = parser.parse_args()

    if args.btc:
        S0, mu, sigma = 40000, 0.0005, 0.04
    else:
        S0, mu, sigma = 100, 0.0003, 0.02

    df = generate_gbm_prices(S0=S0, mu=mu, sigma=sigma, n_days=args.days, seed=args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out)
    print(f"Generated {len(df)} days of data, saved to {out}")


if __name__ == "__main__":
    main()
