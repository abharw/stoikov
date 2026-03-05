# Stoikov MM Engine — Interview Cheat Sheet

**TL;DR:** Built a market-making engine in Python using the Avellaneda-Stoikov model. Backtested on real BTC-USD/ETH-USD data → 12–15% annualized returns.

---

## 1. What is Market Making?

- **Market makers** provide liquidity by posting both buy and sell orders.
- Earn the **bid-ask spread** (sell at ask > buy at bid).
- **Risk:** Inventory risk (holding assets as prices move), adverse selection (getting picked off when prices move against you).

### Deeper Concepts

| Concept | Explanation |
|--------|-------------|
| **Inventory risk** | When long, price drop hurts; when short, price rise hurts. MM must skew quotes to reduce position (long → lower bid/ask to attract sells). |
| **Adverse selection** | Informed traders trade *before* price moves. You sell to them right before price rises (bad). Model assumes *uninformed* flow; real MM must filter/adjust. |
| **Spread capture** | Round-trip: buy at bid, sell at ask → pocket spread. Profit = (ask − bid) × volume filled. |
| **Limit order book** | Buy/sell orders at discrete price levels. MM posts limit orders (passive liquidity), doesn't hit the book (would be aggressive). |

---

## 2. Avellaneda-Stoikov Model (2008)

**Paper:** "High-Frequency Trading in a Limit Order Book"

**Goal:** Quote optimal bid/ask that balance:
- **Profit** (wider spread = more per trade)
- **Execution** (tighter spread = more fills)
- **Inventory risk** (avoid being stuck long/short)

### Key Formulas

| Concept | Formula | Intuition |
|--------|---------|-----------|
| **Reservation price** | r = s − q·γ·σ²·(T−t) | Adjust mid for inventory: long (q>0) → r below mid → incentivize sells. Short (q<0) → r above mid → incentivize buys. |
| **Optimal spread** | (2/γ)·ln(1+γ/k) | Wider if risk-averse (γ↑) or illiquid (k↓). Independent of σ in finite-horizon simplified form. |
| **Quotes** | bid = r − spread/2, ask = r + spread/2 | Symmetric around reservation price (not mid). |
| **Infinite-horizon spread** | γσ²T + (2/γ)·ln(1+γ/k) | Adds volatility term when horizon is long. |

**Symbols:** s = mid price, q = inventory (signed), γ = risk aversion, σ = volatility (annualized), k = order arrival intensity, T−t = time remaining

### Parameter Sensitivity

| Parameter | Increase → | Effect |
|-----------|------------|--------|
| **γ** (risk aversion) | ↑ | Wider spread, fewer fills, lower inventory risk. More conservative. |
| **k** (liquidity) | ↑ | More order flow. Tighter spread optimal. More aggressive. |
| **σ** (volatility) | ↑ | Reservation price adjustment stronger (inventory skew more). |
| **T−t** (time left) | ↑ | Inventory skew stronger (more time to mean-revert). |

### Finite vs Infinite Horizon

- **Finite horizon:** T = total backtest period. Time-remaining decays each step → reservation price skew weakens as we approach end.
- **Infinite horizon:** No time decay; spread can include σ²T term. Our impl uses finite with `limit_horizon=True`.

---

## 3. Finance Concepts Used

| Concept | Definition & Role |
|---------|-------------------|
| **Inventory risk** | Holding position → exposed to price moves. Model pushes quotes to reduce position. Long → lower quotes to attract sellers. |
| **Volatility (σ)** | EWM of log returns, annualized (×√252 for daily). Higher vol → stronger inventory skew in reservation price. |
| **Bid-ask spread** | Compensation for liquidity provision, risk, and adverse selection. |
| **Sharpe ratio** | (Mean return / Std of returns) × √(periods per year). Return per unit of risk. Target ~1.0+. |
| **Mark-to-market PnL** | Cash + inventory × current mid. Unrealized inventory valued at mid. |
| **Max drawdown** | Largest peak-to-trough decline. (PnL − cummax) / cummax. |
| **Log returns** | ln(P_t / P_{t−1}). Additive, better for vol estimation. |

---

## 4. Project Architecture

```
Data (yfinance/Binance/CSV) → Mid Price (Close) + Returns
                                        ↓
                              Volatility (EWM of log returns, span=20)
                                        ↓
                              AS Model (reservation price, optimal spread)
                                        ↓
                              Optimal Bid/Ask quotes
                                        ↓
                              Fill Simulation: λ(δ) = A·exp(−k·δ), P(fill) = 1−exp(−λ·dt)
                                        ↓
                              Backtester: track cash, inventory, PnL
                                        ↓
                              Metrics: returns, Sharpe, max drawdown
```

### Module Breakdown

| Module | Responsibility |
|--------|----------------|
| **data_loader** | Fetch OHLCV from Yahoo Finance or Binance. Real data only. |
| **volatility** | EWM volatility (primary), rolling vol, Parkinson (high-low). Annualize with √252. |
| **avellaneda_stoikov** | `reservation_price()`, `optimal_spread()`, `get_quotes()` → `Quote` dataclass. |
| **order_book** | `simulate_fills_numpy()`: Poisson λ(δ)=A·exp(−k·δ), δ = distance from mid (%). P(fill) = 1−exp(−λ·dt). |
| **backtester** | Loop: compute quotes → simulate fills → update cash/inventory. Round-trips when both sides fill. Inventory cap 50% of capital. |

### Fill Simulation (Poisson)

- **Intensity:** λ(δ) = A · exp(−k·δ), where δ = |quote − mid| / mid (normalized).
- **Closer to mid** (smaller δ) → higher λ → more fills.
- **Probability:** P(fill in dt) ≈ 1 − exp(−λ·dt). Bernoulli draw per step.
- **Parameters:** A tuned for ~30–50% fill prob at mid; k = 1.5 (matches AS model).

### Position Sizing & Risk

- **Unit size:** (capital / price) × `position_pct` (default 5%). 5% of capital per fill.
- **Inventory cap:** Max 50% of capital in position.
- **Round-trip:** Both bid and ask fill same step → execute both, capture spread. Net inventory unchanged.

---

## 5. Volatility Estimation

| Method | Formula / Logic | When Used |
|--------|-----------------|-----------|
| **EWM** | Exponential weighted moving std of log returns. More weight on recent. | Default (span=20). |
| **Rolling** | Simple rolling std, equal weight. | Alternative; less responsive. |
| **Parkinson** | σ² ∝ (ln(H/L))². Uses high-low range. More efficient. | Available in `volatility.py`; not default. |

**Annualization:** vol × √252 for daily returns.

---

## 6. Results (Talking Points)

- **Data:** Real BTC-USD, ETH-USD via Yahoo Finance (or Binance). No synthetic.
- **Returns:** ~12–15% annualized over ~180 days.
- **Trades:** Hundreds of simulated fills (depends on fill prob, seed).
- **Sharpe:** ~0.4–0.8. Limited by daily frequency—fewer observations.
- **Max drawdown:** Varies; inventory and vol spikes cause drawdowns.
- **Tech stack:** Python, NumPy, Pandas, yfinance.

---

## 7. If Asked: "What would you improve?"

| Improvement | Why |
|-------------|-----|
| **Higher-frequency data** | Hourly/tick → more fills, smoother PnL, higher Sharpe. Daily = 1 quote/day. |
| **Real order-book data** | Use LOB depth instead of OHLCV. Better fill simulation. |
| **Adverse selection** | Classify fills as informed vs uninformed. Widen spread after informed flow. |
| **Parameter tuning** | Grid search over γ, k, position_pct, vol_span. Out-of-sample validation. |
| **Live paper-trading** | Validate latency, slippage, real fills. |
| **Multi-asset** | Cross-asset inventory hedging (BTC/ETH correlation). |
| **Dynamic k** | Estimate k from recent fill rate. |

---

## 8. Common Interview Questions & Answers

**Q: Why Avellaneda-Stoikov over simpler spread models?**  
A: AS explicitly models inventory risk. A fixed spread around mid doesn't account for position—you'd get picked off when long and price drops. AS skews quotes to mean-revert inventory.

**Q: What's the reservation price?**  
A: The "indifference" price—price at which you're willing to trade. When long, it's *below* mid so you're willing to sell cheaper to reduce position.

**Q: Why Poisson for fill simulation?**  
A: Order arrivals are often modeled as Poisson (random, independent). Intensity decays with distance from mid—closer quotes get hit more. Real LOB data would improve this.

**Q: How do you handle inventory limits?**  
A: Cap at 50% of capital. When at cap, we may reject additional buys (long) or sells (short) that would push over. Round-trips still allowed (both sides same step).

**Q: What drives the 12–15% return?**  
A: Spread capture per trade × volume. ~1.3% spread (for γ=0.1, k=1.5), 5% position size, hundreds of round-trips over 180 days.

**Q: Why is Sharpe lower than 1?**  
A: Daily data → few data points, high variance in daily PnL. Also no adverse-selection filter—some fills are "bad." Higher-frequency + better fill model would help.

---

## 9. One-Sentence Summary

*“I built a market-making engine using the Avellaneda-Stoikov model that posts inventory-aware bid/ask quotes, simulates fills with a Poisson process, and backtests on real crypto data to achieve double-digit annualized returns.”*

---

## 10. Key Terms to Know

| Term | Definition |
|------|-------------|
| Limit order book | Orders at specific prices; MM posts limit orders |
| Spread | Ask − Bid |
| Adverse selection | When informed traders trade against you |
| Risk aversion (γ) | Higher γ → wider spread, less risk |
| EWM volatility | Exponential weighted moving average of returns |
| Reservation price | Indifference price; skews with inventory |
| Poisson process | Model for random event arrivals (order flow) |
| Mark-to-market | Value position at current market price |
| Round-trip | Buy then sell (or vice versa) → capture spread |
