"""Tests for spark/common/unusual.py"""

import numpy as np
import pandas as pd

from common.unusual import flag_unusual

NY = "America/New_York"


def session_bars(day, rng, volume_scale=1.0, symbol="AAA", start_price=100.0):
    """One regular session of 1-min bars with U-shaped volume"""
    local = pd.date_range(f"{day} 09:30", f"{day} 15:59", freq="1min", tz=NY)
    m = np.arange(len(local))
    u_shape = 1 + 4 * np.exp(-m / 20) + 2 * np.exp(-(len(m) - 1 - m) / 20)  
    volume = 10_000 * u_shape * volume_scale * rng.lognormal(0, 0.15, len(m))
    close = start_price * np.exp(np.cumsum(rng.normal(0, 0.0005, len(m))))
    return pd.DataFrame({"symbol": symbol, "window_start": local.tz_convert("UTC").tz_localize(None),
                         "close": close, "volume": volume})


def history_and_day(days, rng):
    sessions = [session_bars(d, rng) for d in days]
    return pd.concat(sessions[:-1], ignore_index=True), sessions[-1]


def test_normal_open_does_not_flag():
    rng = np.random.default_rng(0)
    history, today = history_and_day(pd.bdate_range("2026-10-01", periods=11).date, rng)
    flags = flag_unusual(today.head(30), history, "equities")
    assert flags.empty, flags


def test_trailing_window_flagged_open():
    # Test if open is several times the midday volume
    rng = np.random.default_rng(0)
    history, today = history_and_day(pd.bdate_range("2026-10-01", periods=11).date, rng)
    midday = history.volume.iloc[-200:-60]
    assert (today.volume.iloc[0] - midday.mean()) / midday.std() > 3


def test_volume_spike_flags():
    rng = np.random.default_rng(1)
    history, today = history_and_day(pd.bdate_range("2026-10-01", periods=11).date, rng)
    today.loc[120, "volume"] *= 8                                   # 11:30 ET
    flags = flag_unusual(today, history, "equities")
    assert today.window_start[120] in set(flags.window_start)
    assert "volume" in flags.set_index("window_start").reasons[today.window_start[120]]


def test_intraday_move_flags_overnight_gap():
    rng = np.random.default_rng(2)
    days = pd.bdate_range("2026-10-01", periods=11).date
    history, today = history_and_day(days, rng)
    today["close"] *= 1.08                                          # gaps up 8% overnight
    today.loc[200:, "close"] *= 1.02                               
    flags = flag_unusual(today, history, "equities")
    assert today.window_start[0] not in set(flags.window_start)
    assert flags.set_index("window_start").reasons[today.window_start[200]] in ("move", "volume,move")


def test_no_volume_score_without_five_prior_sessions():
    rng = np.random.default_rng(3)
    history, today = history_and_day(pd.bdate_range("2026-10-01", periods=4).date, rng)
    today["volume"] *= 10
    assert flag_unusual(today.head(10), history, "equities").empty


def test_open_across_daylight_saving():
    # US clocks fall back on 2026-11-01 and the 9:30 ET open moves from 13:30 to 14:30 UTC
    rng = np.random.default_rng(4)
    days = pd.bdate_range("2026-10-20", "2026-11-04").date
    history, today = history_and_day(days, rng)
    assert today.window_start.iloc[0].hour == 14 and history.window_start.iloc[0].hour == 13
    assert flag_unusual(today.head(30), history, "equities").empty