"""
tests for ml/backtest.py
"""

import numpy as np
import pandas as pd
import pytest

from ml.backtest import backtest, daily_returns

OPENS = [100.0, 102, 101, 105, 104, 106, 108, 107, 110, 111]
DATES = pd.bdate_range("2024-01-02", periods=len(OPENS))


def one_ticker(signal, opens=OPENS):
    return pd.DataFrame({"ticker": "AAA", "trade_date": DATES[:len(opens)], "open": opens, "signal": signal})


def random_walk_universe(n_tickers=20, n_days=2500, seed=3):
    """
    Zero-drift random walk with separate overnight and intraday moves
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2010-01-04", periods=n_days)
    frames = []
    for i in range(n_tickers):
        gap, intraday = 1 + rng.normal(0, 0.006, n_days), 1 + rng.normal(0, 0.012, n_days)
        close = 100 * np.cumprod(gap * intraday)
        open_ = close / intraday
        frames.append(pd.DataFrame({"ticker": f"T{i:02d}", "trade_date": days, "open": open_, "close": close}))
    return pd.concat(frames, ignore_index=True)


def test_flat_signal_returns_exactly_zero():
    r = backtest(one_ticker([0] * 10), cost_bps=0)
    assert r["strategy"]["total_return"] == 0.0
    assert r["strategy"]["exposure"] == 0.0


def test_always_long_without_costs_equals_buy_and_hold_exactly():
    r = backtest(one_ticker([1] * 10), cost_bps=0)
    expected = OPENS[-1] / OPENS[1] - 1
    assert r["strategy"]["total_return"] == pytest.approx(expected, abs=1e-12)
    assert r["buy_and_hold"]["total_return"] == pytest.approx(expected, abs=1e-12)


def test_hand_computed_ten_bars():
    signal = [1, 1, 0, 0, 1, 1, 1, 0, 1, 0]
    # Held open-to-open on days 1, 2 (signals of days 0, 1) and 5, 6, 7 (signals of days 4, 5, 6):
    # (101/102)(105/101) * (108/106)(107/108)(110/107) = (105/102)(110/106)
    assert backtest(one_ticker(signal), cost_bps=0)["strategy"]["total_return"] == \
        pytest.approx(105 / 102 * 110 / 106 - 1, abs=1e-12)

    # entries on days 1 and 5, exits on days 3 and 8, each subtracted from that day's return
    c = 0.001
    expected = ((101 / 102 - c) * (105 / 101) * (1 - c) * 1 * (108 / 106 - c) * (107 / 108) * (110 / 107) * (1 - c)) - 1
    assert backtest(one_ticker(signal), cost_bps=10)["strategy"]["total_return"] == pytest.approx(expected, abs=1e-12)


def test_costs_reduce_returns_and_scale_with_turnover():
    rng = np.random.default_rng(0)
    bars = random_walk_universe(n_tickers=1, n_days=500)
    slow = bars.assign(signal=(np.arange(len(bars)) // 50) % 2)        # changes every 50 days
    fast = bars.assign(signal=rng.integers(0, 2, len(bars)))           # changes every other day
    for b in (slow, fast):
        free, costly = backtest(b, cost_bps=0), backtest(b, cost_bps=5)
        assert costly["strategy"]["total_return"] < free["strategy"]["total_return"]

    def drag(b):  
        return np.log1p(backtest(b, 0)["strategy"]["total_return"]) - np.log1p(backtest(b, 5)["strategy"]["total_return"])

    assert backtest(fast)["strategy"]["turnover"] > 10 * backtest(slow)["strategy"]["turnover"]
    assert drag(fast) > 10 * drag(slow)


def test_cheating_signal_is_useless_with_correct_timing():
    bars = random_walk_universe()
    cc = bars.groupby("ticker").close.pct_change()
    bars = bars.assign(signal=(cc > 0).astype(int))
    held = daily_returns(bars, cost_bps=0).query("position == 1").strategy
    t = held.mean() / held.std(ddof=1) * np.sqrt(len(held))
    assert abs(t) < 4, f"t = {t:.1f} on a same-day signal: the engine is leaking day t into day t"
    assert abs((held > 0).mean() - 0.5) < 0.02


def test_rejects_signals_that_are_not_zero_or_one():
    with pytest.raises(ValueError):
        backtest(one_ticker([0.7] * 10))