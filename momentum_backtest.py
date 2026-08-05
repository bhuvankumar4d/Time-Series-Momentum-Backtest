"""
Time-Series Momentum Backtest on S&P 500
==========================================

Implements a simplified version of the classic "Time Series Momentum"
strategy (Moskowitz, Ooi & Pedersen, 2012): each month, take a long or
short position in the index sized by the sign of its trailing return
over a lookback window, scaled to a target volatility.

Design choices made deliberately to avoid the most common backtesting
mistakes:

1. LOOKBACK WINDOW IS TUNED ON THE TRAIN SET ONLY.
   The test set is touched exactly once, after the parameter is fixed,
   to get a single honest out-of-sample number. This is the single
   biggest lever against overfitting in a "grid-search a parameter"
   style project.

2. MONTHLY REBALANCING, NOT DAILY SIGNAL RECOMPUTATION ON THE SAME BAR.
   The position decided at the end of month t is only applied to
   returns in month t+1 -- there is no use of same-day information the
   strategy would not have had in real time (no look-ahead bias).

3. TRANSACTION COSTS ARE CHARGED ON EVERY POSITION CHANGE.
   A flat cost in basis points is subtracted whenever the position
   flips, to avoid the classic mistake of reporting a "frictionless"
   Sharpe ratio.

4. VOLATILITY SCALING USES TRAILING (NOT FULL-SAMPLE) VOLATILITY.
   Position size = target_vol / trailing_realized_vol, floored/capped,
   so the strategy doesn't use information from the future to size a
   position taken today.

Limitations (stated explicitly, not hidden):
- Single asset (index level), so this is closer to a directional
  trend-following sleeve than a real cross-sectional strategy.
- Data has no confirmed dividend adjustment, so returns are price-only,
  not total return -- this understates buy-and-hold's real return.
- Regime dependence is checked only by train/test split across decades,
  not by formal regime-switching statistics.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    monthly_returns: pd.Series
    equity_curve: pd.Series
    annual_return: float
    annual_vol: float
    sharpe: float
    max_drawdown: float
    hit_rate: float
    n_trades: int


def load_prices(path: str) -> pd.Series:
    """Load daily close prices indexed by date."""
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").drop_duplicates("Date").set_index("Date")
    return df["Close"]


def to_monthly(prices: pd.Series) -> pd.Series:
    """Resample daily closes to month-end closes."""
    return prices.resample("ME").last()


def compute_strategy_returns(
    monthly_prices: pd.Series,
    lookback_months: int,
    vol_lookback_months: int = 12,
    target_vol_annual: float = 0.10,
    cost_bps: float = 5.0,
    max_leverage: float = 2.0,
) -> BacktestResult:
    """
    Run the time-series momentum strategy on monthly closes.

    Signal at end of month t: sign(price[t] / price[t - lookback] - 1)
    Position applied to month t+1 return, scaled by target vol / trailing vol.
    """
    monthly_ret = monthly_prices.pct_change()

    # trailing momentum signal, computed with data available at time t
    mom_ret = monthly_prices.pct_change(lookback_months)
    signal = np.sign(mom_ret)

    # trailing realized vol (annualized), available at time t
    trailing_vol = monthly_ret.rolling(vol_lookback_months).std() * np.sqrt(12)
    vol_scalar = (target_vol_annual / trailing_vol).clip(upper=max_leverage)

    position = (signal * vol_scalar).shift(1)  # decided at t, applied to t+1 return
    position = position.fillna(0.0)

    strat_ret = position * monthly_ret

    # transaction costs: charged on |change in position| at each rebalance
    position_change = position.diff().abs().fillna(0.0)
    costs = position_change * (cost_bps / 10_000)
    strat_ret_net = strat_ret - costs

    strat_ret_net = strat_ret_net.dropna()
    equity = (1 + strat_ret_net).cumprod()

    n_years = len(strat_ret_net) / 12
    annual_return = equity.iloc[-1] ** (1 / n_years) - 1 if n_years > 0 else np.nan
    annual_vol = strat_ret_net.std() * np.sqrt(12)
    sharpe = annual_return / annual_vol if annual_vol > 0 else np.nan

    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    max_dd = drawdown.min()

    hit_rate = (strat_ret_net > 0).mean()
    # "trades" = months where the strategy actually flips direction (long<->short<->flat),
    # not every small vol-scalar resize -- more meaningful for a resume/interview number
    direction = np.sign(position).fillna(0.0)
    n_trades = int((direction.diff().fillna(0.0) != 0).sum())

    return BacktestResult(
        monthly_returns=strat_ret_net,
        equity_curve=equity,
        annual_return=annual_return,
        annual_vol=annual_vol,
        sharpe=sharpe,
        max_drawdown=max_dd,
        hit_rate=hit_rate,
        n_trades=n_trades,
    )


def buy_and_hold(monthly_prices: pd.Series) -> BacktestResult:
    """Benchmark: simple buy-and-hold of the index."""
    ret = monthly_prices.pct_change().dropna()
    equity = (1 + ret).cumprod()
    n_years = len(ret) / 12
    annual_return = equity.iloc[-1] ** (1 / n_years) - 1
    annual_vol = ret.std() * np.sqrt(12)
    sharpe = annual_return / annual_vol
    running_max = equity.cummax()
    max_dd = (equity / running_max - 1).min()
    hit_rate = (ret > 0).mean()
    return BacktestResult(ret, equity, annual_return, annual_vol, sharpe, max_dd, hit_rate, 0)


def grid_search_lookback(
    monthly_prices: pd.Series, candidate_lookbacks: list[int]
) -> pd.DataFrame:
    """Evaluate a grid of lookback windows on whatever slice of data is passed in."""
    rows = []
    for lb in candidate_lookbacks:
        res = compute_strategy_returns(monthly_prices, lookback_months=lb)
        rows.append(
            {
                "lookback_months": lb,
                "annual_return": res.annual_return,
                "annual_vol": res.annual_vol,
                "sharpe": res.sharpe,
                "max_drawdown": res.max_drawdown,
                "hit_rate": res.hit_rate,
                "n_trades": res.n_trades,
            }
        )
    return pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)
