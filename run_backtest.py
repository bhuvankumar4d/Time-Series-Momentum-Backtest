"""
Runs the full research workflow and saves results to ./outputs/:
  1. Load data, split into TRAIN (pre-2000) and TEST (2000 onward)
  2. Grid-search the lookback parameter on TRAIN only
  3. Pick the best TRAIN parameter, evaluate it ONCE on TEST
  4. Compare against buy-and-hold on both windows
  5. Save equity curve plot + a results table + a short write-up
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from momentum_backtest import (
    load_prices, to_monthly, compute_strategy_returns,
    buy_and_hold, grid_search_lookback,
)

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

prices = load_prices("data/SP500.csv")
monthly = to_monthly(prices)

SPLIT_DATE = "2000-01-01"
train = monthly[monthly.index < SPLIT_DATE]
test = monthly[monthly.index >= SPLIT_DATE]

print(f"Train: {train.index.min().date()} to {train.index.max().date()} ({len(train)} months)")
print(f"Test:  {test.index.min().date()} to {test.index.max().date()} ({len(test)} months)")

# ---- Step 1: tune lookback ONLY on train ----
candidates = [1, 2, 3, 6, 9, 12, 18, 24]
train_grid = grid_search_lookback(train, candidates)
train_grid.to_csv(f"{OUT}/train_grid_search.csv", index=False)
print("\n=== Grid search results on TRAIN (pre-2000) ===")
print(train_grid.to_string(index=False))

best_lookback = int(train_grid.iloc[0]["lookback_months"])
print(f"\nSelected lookback = {best_lookback} months (best Sharpe on TRAIN)")

# ---- Step 2: evaluate the FIXED parameter once on TEST ----
test_result = compute_strategy_returns(test, lookback_months=best_lookback)
test_bh = buy_and_hold(test)
train_result = compute_strategy_returns(train, lookback_months=best_lookback)
train_bh = buy_and_hold(train)

summary = pd.DataFrame(
    {
        "Train Strategy": [train_result.annual_return, train_result.annual_vol, train_result.sharpe, train_result.max_drawdown, train_result.hit_rate, train_result.n_trades],
        "Train Buy&Hold": [train_bh.annual_return, train_bh.annual_vol, train_bh.sharpe, train_bh.max_drawdown, train_bh.hit_rate, "-"],
        "Test Strategy":  [test_result.annual_return, test_result.annual_vol, test_result.sharpe, test_result.max_drawdown, test_result.hit_rate, test_result.n_trades],
        "Test Buy&Hold":  [test_bh.annual_return, test_bh.annual_vol, test_bh.sharpe, test_bh.max_drawdown, test_bh.hit_rate, "-"],
    },
    index=["Annual Return", "Annual Vol", "Sharpe", "Max Drawdown", "Hit Rate", "N Trades"],
)
summary.to_csv(f"{OUT}/summary_metrics.csv")
print("\n=== Summary: strategy vs buy-and-hold, train vs test ===")
print(summary.to_string())

# ---- Step 3: plots ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].bar(train_grid["lookback_months"].astype(str), train_grid["sharpe"], color="#2c3e6b")
axes[0].set_title("Sharpe by lookback window (TRAIN only)\n— this is what parameter selection saw")
axes[0].set_xlabel("Lookback (months)")
axes[0].set_ylabel("Sharpe ratio")
axes[0].axhline(0, color="gray", linewidth=0.8)

test_bh_eq = (1 + test_bh.monthly_returns).cumprod()
test_strat_eq = test_result.equity_curve
axes[1].plot(test_bh_eq.index, test_bh_eq.values, label="Buy & Hold", color="#888")
axes[1].plot(test_strat_eq.index, test_strat_eq.values, label=f"Momentum ({best_lookback}mo, out-of-sample)", color="#c0392b")
axes[1].set_title(f"TEST period ({test.index.min().year}-{test.index.max().year}):\nstrategy fixed BEFORE seeing this data")
axes[1].set_ylabel("Growth of $1")
axes[1].legend()

plt.tight_layout()
plt.savefig(f"{OUT}/results.png", dpi=130)
print(f"\nSaved: {OUT}/results.png, {OUT}/summary_metrics.csv, {OUT}/train_grid_search.csv")
