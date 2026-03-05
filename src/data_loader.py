"""
Data loading for backtesting.

Real data sources (no synthetic data):
- yfinance: Download BTC-USD, ETH-USD OHLCV from Yahoo Finance (real market data)
- binance: Download BTCUSDT, ETHUSDT klines from Binance REST API (real exchange data)
- csv: Load from file (Binance, CryptoDataDownload exports - must be real historical data)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Union

import pandas as pd


def load_from_yfinance(
    symbol: str = "BTC-USD",
    period: str = "6mo",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Load OHLCV data from Yahoo Finance via yfinance.

    Args:
        symbol: e.g. "BTC-USD", "ETH-USD".
        period: "1mo", "3mo", "6mo", "1y", "2y".
        interval: "1d", "1h", "30m" (max 60d for 1h).

    Returns:
        DataFrame with columns: Open, High, Low, Close, Volume.
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("yfinance required. pip install yfinance")

    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval)

    if df.empty:
        raise ValueError(f"No data returned for {symbol}. Check symbol and period.")

    df = df.reset_index()
    df.columns = [str(c).replace(" ", "_") for c in df.columns]
    # yfinance: Date (from index), Open, High, Low, Close (or Adj_Close), Volume
    if "Close" not in df.columns and "Adj_Close" in df.columns:
        df["Close"] = df["Adj_Close"]
    if "Volume" not in df.columns:
        df["Volume"] = 0
    # Preserve date as index (first col from reset_index is the datetime)
    date_col = next((c for c in df.columns if "date" in str(c).lower() or "time" in str(c).lower()), df.columns[0])
    df = df.set_index(pd.to_datetime(df[date_col]))[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return df


def load_from_binance(
    symbol: str = "BTCUSDT",
    interval: str = "1d",
    days: int = 180,
) -> pd.DataFrame:
    """
    Load REAL OHLCV data from Binance public API (no API key required).

    Uses live exchange data from Binance spot market.
    Symbol mapping: BTC-USD -> BTCUSDT, ETH-USD -> ETHUSDT

    Args:
        symbol: Binance symbol (e.g. BTCUSDT, ETHUSDT).
        interval: 1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h, 1d, 3d, 1w, 1M.
        days: Number of days of historical data.

    Returns:
        DataFrame with columns: Open, High, Low, Close, Volume.
    """
    try:
        from urllib.request import urlopen
        from urllib.parse import urlencode
        import json
    except ImportError:
        raise ImportError("urllib is required (stdlib)")

    base_url = "https://api.binance.com/api/v3/klines"
    limit_per_request = 1000
    all_klines = []
    end_time = None

    # Binance returns max 1000 rows per request; paginate for more days
    while True:
        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": limit_per_request,
        }
        if end_time is not None:
            params["endTime"] = end_time

        url = f"{base_url}?{urlencode(params)}"
        try:
            with urlopen(url) as resp:
                data = json.loads(resp.read().decode())
        except Exception as e:
            raise ConnectionError(f"Binance API error: {e}") from e

        if not data:
            break

        all_klines = data + all_klines
        end_time = data[0][0] - 1

        # Stop when we have enough (1d -> days rows, 1h -> days*24)
        target = days if interval == "1d" else (days * 24 if interval == "1h" else days * 30)  # cap for other intervals
        if len(all_klines) >= target or len(data) < limit_per_request:
            break

        time.sleep(0.2)  # Rate limit

    if not all_klines:
        raise ValueError(f"No data returned for {symbol} from Binance")

    # Binance format: [open_time, open, high, low, close, volume, close_time, ...]
    df = pd.DataFrame(all_klines, columns=[f"_{i}" for i in range(12)])
    df["Date"] = pd.to_datetime(df["_0"], unit="ms")
    df = df.rename(columns={"_1": "Open", "_2": "High", "_3": "Low", "_4": "Close", "_5": "Volume"})
    df = df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]]
    df = df.astype(float).iloc[-days:].dropna()
    return df


def load_from_csv(
    filepath: Union[str, Path],
    date_col: Optional[str] = None,
    open_col: str = "Open",
    high_col: str = "High",
    low_col: str = "Low",
    close_col: str = "Close",
    volume_col: str = "Volume",
) -> pd.DataFrame:
    """
    Load OHLCV data from CSV.

    Handles common formats:
    - CryptoDataDownload: unix, symbol, open, high, low, close, Volume
    - Binance: open_time, open, high, low, close, volume
    - Generic: Date, Open, High, Low, Close, Volume

    Args:
        filepath: Path to CSV.
        date_col: Date column (auto-detected if None).
        open_col, high_col, etc.: Column names.

    Returns:
        DataFrame with datetime index and OHLCV columns.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    df = pd.read_csv(path)

    # Normalize column names (case-insensitive)
    cols = {c.lower(): c for c in df.columns}
    df.columns = [c.lower() for c in df.columns]

    # Detect date column
    date_candidates = ["date", "datetime", "timestamp", "open_time", "unix", "time"]
    if date_col:
        date_col_lower = date_col.lower()
        if date_col_lower in df.columns:
            date_series = df[date_col_lower]
        else:
            raise ValueError(f"Date column '{date_col}' not found")
    else:
        for dc in date_candidates:
            if dc in df.columns:
                date_series = df[dc]
                break
        else:
            date_series = df.iloc[:, 0]  # First column

    # Parse dates
    if date_series.dtype in ("int64", "float64"):
        # Unix timestamp (seconds or ms)
        if date_series.iloc[0] > 1e12:
            date_series = pd.to_datetime(date_series, unit="ms")
        else:
            date_series = pd.to_datetime(date_series, unit="s")
    else:
        date_series = pd.to_datetime(date_series)

    df = df.copy()
    df["Date"] = date_series
    df = df.set_index("Date")

    # Map OHLCV
    mapping = {
        "open": open_col.lower(),
        "high": high_col.lower(),
        "low": low_col.lower(),
        "close": close_col.lower(),
        "volume": volume_col.lower(),
    }

    rename = {}
    for standard, provided in mapping.items():
        if provided in df.columns:
            rename[provided] = standard.capitalize()
        elif standard in df.columns:
            rename[standard] = standard.capitalize()

    df = df.rename(columns=rename)

    required = ["Open", "High", "Low", "Close"]
    for r in required:
        if r not in df.columns:
            raise ValueError(f"Missing required column: {r}")

    if "Volume" not in df.columns:
        df["Volume"] = 0

    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def _symbol_to_binance(symbol: str) -> str:
    """Convert BTC-USD -> BTCUSDT, ETH-USD -> ETHUSDT."""
    s = symbol.replace("-", "").replace("USD", "USDT").upper()
    return s if "USDT" in s else s + "USDT"


def load_data(
    source: str = "yfinance",
    symbol: str = "BTC-USD",
    filepath: Optional[Union[str, Path]] = None,
    period: str = "6mo",
    days: Optional[int] = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Load REAL market data from specified source.

    Real data sources (no synthetic data):
    - yfinance: Yahoo Finance (default) - BTC-USD, ETH-USD
    - binance: Binance exchange klines - BTCUSDT, ETHUSDT (blocked in some regions)
    - csv: Your own historical CSV (must be real data)

    Args:
        source: "yfinance" | "binance" | "csv".
        symbol: e.g. BTC-USD, ETH-USD (auto-converted for Binance).
        filepath: For csv source.
        period: For yfinance (6mo, 1y).
        days: For binance (default 180).
        **kwargs: Passed to loader.

    Returns:
        OHLCV DataFrame with datetime index.
    """
    if source == "binance":
        binance_symbol = _symbol_to_binance(symbol)
        d = int(period.replace("mo", "")) * 30 if "mo" in period else (int(period.replace("y", "")) * 365 if "y" in period else 180)
        if days is not None:
            d = days
        return load_from_binance(symbol=binance_symbol, days=d, **kwargs)
    elif source == "yfinance":
        return load_from_yfinance(symbol=symbol, period=period, **kwargs)
    elif source == "csv":
        if filepath is None:
            raise ValueError("filepath required for csv source")
        return load_from_csv(filepath, **kwargs)
    else:
        raise ValueError(f"Unknown source: {source}. Use: binance | yfinance | csv")
