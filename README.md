# Time-Series Momentum Backtest — S&P 500

A single-asset implementation of classic time-series momentum
(Moskowitz, Ooi & Pedersen, 2012), built to demonstrate a *research
process*, not just a trading rule: parameter selection is done
strictly in-sample, then evaluated exactly once out-of-sample, with
transaction costs and volatility scaling included throughout.

## Strategy

At the end of each month, take a position in the S&P 500 index sized
by:

```
position = sign(12-month trailing return) * (target_vol / trailing_realized_vol)
```

capped at 2x leverage, applied to *next* month's return (so there's no
look-ahead), with a flat 5bps cost charged on every position change.

## Methodology — how overfitting/data-snooping is handled

This is the part of the JD ("critically evaluate results for
overfitting, data-snooping bias, and regime dependence") the project
is actually built to demonstrate:

1. **Split first, tune second.** Data is split at 2000-01-01 into
   TRAIN (1928–1999, 72 years) and TEST (2000–2019, 20 years) *before*
   any parameter is chosen.
2. **Grid search only touches TRAIN.** 8 candidate lookback windows
   (1–24 months) are evaluated purely on the training window; the best
   Sharpe there (12 months) is the only parameter carried forward.
3. **TEST is touched exactly once.** No re-tuning, no "let's also try
   9 months on test to see" — that would be the data-snooping this
   exercise is meant to avoid.
4. **Regime check, not just a single split.** TRAIN spans the Great
   Depression, WWII, the 1970s stagflation, and the 1990s bull market.
   TEST spans the dot-com crash, 2008 GFC, and the 2010s bull market —
   two very different regimes, on purpose.

## Results

| | Train (1928-1999) | Test (2000-2019, out-of-sample) |
|---|---|---|
| Strategy Sharpe | 0.36 | **0.56** |
| Buy & Hold Sharpe | 0.32 | 0.30 |
| Strategy Max Drawdown | -34% | **-24%** |
| Buy & Hold Max Drawdown | -86% | -53% |

The strategy's edge shows up mainly as **drawdown control**, not raw
return — it underperforms buy-and-hold on train, and only modestly
outperforms on test. That's a more honest (and more defensible in an
interview) story than "look, it beats the market."

See `outputs/results.png` for the parameter-selection chart and the
out-of-sample equity curve.

## Explicit limitations (don't skip these in an interview)

- **Single asset.** This is a directional trend-following sleeve, not
  a cross-sectional or relative-value strategy — a narrower claim than
  "systematic signal for derivatives markets" but an honest one.
- **Price return, not total return.** The data source doesn't carry a
  verified dividend adjustment, so buy-and-hold's real historical
  return is understated here (dividends were ~2-4%/year for most of
  this sample) — a caveat worth stating unprompted.
- **One train/test split, not walk-forward.** A single split is
  simpler to reason about but weaker evidence than rolling/expanding
  walk-forward validation — a natural "what would you do next" answer.
- **Transaction cost is a flat assumption**, not modeled from a real
  order book or slippage curve.

## Files

- `momentum_backtest.py` — strategy + backtest engine
- `run_backtest.py` — the train/test/grid-search workflow
- `data/SP500.csv` — daily S&P 500 OHLCV, 1927–2019
- `outputs/` — generated metrics (CSV) and chart (PNG)

## Possible next steps

- Walk-forward (rolling re-optimization) instead of a single split
- Add a second, uncorrelated instrument to test cross-sectional
  momentum rather than single-asset trend-following
- Compare against a simple moving-average crossover as an alternative
  rule, to check the result isn't an artifact of this one signal
  formulation
