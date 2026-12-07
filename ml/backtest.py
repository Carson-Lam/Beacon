"""
Vectorised daily long/flat backtester for one symbol or symbol universe

Timing contract:
    signal computed from data at close t -> position held from open t+1 -> return
    realised open t+1 to open t+2

Inputs: 
    one row per ticker per trading day with ticker
    trade_date
    open
    signal (1 = long, 0 = flat)

Conventions:
  - Costs: basis points per side charged on every position change
  - Buy-and-hold: long from the first day the strategy could hold a position
  - Universe: equal-weight sleeve per symbol averaged daily
  - Sharpe: annualised with no risk-free rate
  - win rate: share of in-market days with a positive net return
  - turnover: one-way position changes per year
  - exposure: average share of capital in the market
"""

import numpy as np
import pandas as pd

DEFAULT_COST_BPS = 5.0
TRADING_DAYS = 252


def daily_returns(bars: pd.DataFrame, cost_bps: float = DEFAULT_COST_BPS) -> pd.DataFrame:
    if not bars.signal.isin([0, 1]).all():
        raise ValueError("signal must be 0 (flat) or 1 (long) on every row")
    b = bars.sort_values(["ticker", "trade_date"]).reset_index(drop=True)
    by_ticker = b.groupby("ticker", sort=False)

    # Return from holding between this open and the next one
    open_to_open = by_ticker.open.shift(-1) / b.open - 1
    position = by_ticker.signal.shift(1)
    first_day = position.isna()  
    position = position.fillna(0.0)
    turnover = (position - position.groupby(b.ticker).shift(1).fillna(0.0)).abs()
    cost = cost_bps / 1e4

    out = pd.DataFrame({
        "ticker": b.ticker, "trade_date": b.trade_date, "position": position, "turnover": turnover,
        "strategy": position * open_to_open - cost * turnover,
        "market": open_to_open,
    })
    keep = ~first_day & open_to_open.notna()
    out = out[keep].copy()
    # Buy-and-hold pays one entry, on its first held day per ticker
    entry = ~out.ticker.duplicated()
    out["buy_and_hold"] = out.market - cost * entry
    return out


def report(returns: pd.Series, position: pd.Series, turnover: pd.Series) -> dict:
    """Summary metrics for a daily net-return series indexed by trade_date"""
    equity = (1 + returns).cumprod()
    years = len(returns) / TRADING_DAYS
    total = float(equity.iloc[-1] - 1)
    std = returns.std(ddof=1)
    in_market = position > 0
    return {
        "total_return": total,
        "cagr": float((1 + total) ** (1 / years) - 1),
        "sharpe": float(returns.mean() / std * np.sqrt(TRADING_DAYS)) if std > 0 else None,
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
        "win_rate": float((returns[in_market] > 0).mean()) if in_market.any() else None,
        "turnover": float(turnover.sum() / years),
        "exposure": float(position.mean()),
        "start_date": str(pd.Timestamp(returns.index.min()).date()),
        "end_date": str(pd.Timestamp(returns.index.max()).date()),
        "n_days": int(len(returns)),
    }


def backtest(bars: pd.DataFrame, cost_bps: float = DEFAULT_COST_BPS) -> dict:
    """
    Strategy and buy-and-hold reports over identical days plus both equity curves
    """
    d = daily_returns(bars, cost_bps)
    if d.empty:
        raise ValueError("no tradable days: each ticker needs at least three consecutive opens")
    daily = d.groupby("trade_date").agg(
        strategy=("strategy", "mean"), buy_and_hold=("buy_and_hold", "mean"),
        position=("position", "mean"), turnover=("turnover", "mean"),
    )
    entries = d.assign(entry=~d.ticker.duplicated()).groupby("trade_date").entry.mean()
    return {
        "cost_bps": cost_bps,
        "strategy": report(daily.strategy, daily.position, daily.turnover),
        "buy_and_hold": report(daily.buy_and_hold, pd.Series(1.0, index=daily.index), entries),
        "equity": pd.DataFrame({
            "trade_date": daily.index,
            "strategy": (1 + daily.strategy).cumprod().to_numpy(),
            "buy_and_hold": (1 + daily.buy_and_hold).cumprod().to_numpy(),
        }),
    }