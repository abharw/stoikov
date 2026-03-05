# Stoikov: Automated Market-Making Engine

A Python implementation of the **Avellaneda-Stoikov** market-making model for automated market making with inventory-aware pricing and dynamic spread adjustment based on real-time volatility.

## Features

- **Inventory-aware pricing**: Reservation price adjusts based on current position to incentivize mean reversion
- **Dynamic spread**: Spread widens with volatility and narrows in calm markets
- **Real-time volatility**: Exponential weighted moving average (EWM) for responsive volatility estimation
- **Backtesting**: Simulates market-making on historical BTC-USD and ETH-USD order-book-like data
- **Performance metrics**: Annualized returns, Sharpe ratio, max drawdown

## Avellaneda-Stoikov Model

The model computes optimal bid/ask quotes:

- **Reservation price**: \( r = s - q \gamma \sigma^2 (T-t) \) — adjusts for inventory risk
- **Optimal spread**: \( \frac{2}{\gamma} \ln(1 + \frac{\gamma}{k}) \) — balances profit vs execution probability
- **Optimal quotes**: \( p_{bid} = r - \text{spread}/2 \), \( p_{ask} = r + \text{spread}/2 \)

## Installation

```bash
pip install -r requirements.txt
```

## Data: REAL Market Data Only

**All backtests use real historical market data**—no synthetic data.

| Source | Data | Usage |
|--------|------|-------|
| **Yahoo Finance** (default) | Real market data (BTC-USD, ETH-USD) | `python main.py --symbol BTC-USD` |
| **Binance** | Real exchange klines (BTCUSDT, ETHUSDT) | `python main.py --source binance` |
| **CSV** | Your own real historical export | `python main.py --data-file path.csv` |

- No API key required for Binance or Yahoo Finance
- Binance: direct from exchange REST API
- Yahoo: aggregated from real exchange feeds

## Quick Start

```bash
# Run backtest on REAL BTC-USD data (Yahoo Finance by default)
python main.py --symbol BTC-USD

# Run on REAL ETH-USD data
python main.py --symbol ETH-USD

# Use Yahoo Finance as data source
python main.py --symbol BTC-USD --source yfinance

# Use your own real historical CSV
python main.py --data-file data/btc_history.csv

# Run with custom parameters
python main.py --symbol BTC-USD --gamma 0.1 --k 1.5 --days 90
```

## Project Structure

```
stoikov/
├── main.py                 # Entry point, run backtests
├── src/
│   ├── avellaneda_stoikov.py   # Core AS model
│   ├── volatility.py           # Volatility estimation
│   ├── order_book.py           # Order book simulation
│   ├── backtester.py           # Backtesting engine
│   └── data_loader.py          # Data loading (yfinance, CSV)
├── data/                    # Optional: place CSV data here
└── requirements.txt
```

## Parameters

| Parameter | Description | Typical |
|-----------|-------------|---------|
| `gamma` | Risk aversion (higher = wider spreads) | 0.05-0.2 |
| `k` | Order intensity / liquidity | 1.0-2.0 |
| `sigma` | Volatility (or estimated from data) | - |
| `q_max` | Max inventory position | 5-20 |

## References

- [High-Frequency Trading in a Limit Order Book](https://www.researchgate.net/publication/24086205_High_Frequency_Trading_in_a_Limit_Order_Book) — Avellaneda & Stoikov (2008)
