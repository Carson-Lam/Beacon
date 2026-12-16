"""
Intraday unusual-activity flags using pandas

Functions for each new 1-min bar:

  volume_z  volume against the SAME minute of the session over the prior 5-10 sessions.

  move_z    the bar's log return against the standard deviation of up to 60 earlier
            returns from the same session. 

A bar is flagged when volume_z >= VOLUME_Z or |move_z| >= MOVE_Z.

Dates are in the exchanges time zone and in UTC the open moves an hour for daylight savings so 
the open would then be compared against a quiet minute for a week.
"""

import numpy as np
import pandas as pd

MIN_SESSIONS = 5
MAX_SESSIONS = 10
MOVE_WINDOW = 60
MIN_MOVE_RETURNS = 15
VOLUME_Z = 3.0
MOVE_Z = 4.0
SESSION_TZ = {"equities": "America/New_York", "crypto": "UTC"}


def _local(bars: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Adds session (local date) and minute (local HH:MM)"""
    local = pd.to_datetime(bars["window_start"]).dt.tz_localize("UTC").dt.tz_convert(tz)
    return bars.assign(session=local.dt.date, minute=local.dt.strftime("%H:%M"))


def _volume_z(new: pd.DataFrame, bars: pd.DataFrame) -> pd.Series:
    prior = new[["symbol", "window_start", "session", "minute", "volume"]].merge(
        bars[["symbol", "session", "minute", "volume"]], on=["symbol", "minute"], suffixes=("", "_prior"))
    prior = prior[prior.session_prior < prior.session]
    prior = prior.sort_values("session_prior").groupby(["symbol", "window_start"]).tail(MAX_SESSIONS)
    stats = prior.groupby(["symbol", "window_start"]).volume_prior.agg(["mean", "std", "count"])
    stats = new[["symbol", "window_start"]].merge(stats, 
                                                  left_on=["symbol", "window_start"],
                                                  right_index=True, how="left")
    z = (new.volume.to_numpy() - stats["mean"].to_numpy()) / stats["std"].to_numpy()
    enough = (stats["count"].to_numpy() >= MIN_SESSIONS) & (stats["std"].to_numpy() > 0)
    return pd.Series(np.where(enough, z, np.nan), index=new.index)


def _move_z(bars: pd.DataFrame) -> pd.DataFrame:
    """move_z for every bar calculated from returns within the same session only."""
    b = bars.sort_values(["symbol", "window_start"]).copy()
    by_session = b.groupby(["symbol", "session"], sort=False)
    b["ret"] = np.log(b.close) - np.log(by_session.close.shift(1))
    vol = by_session.ret.transform(
        lambda r: r.shift(1).rolling(MOVE_WINDOW, min_periods=MIN_MOVE_RETURNS).std())
    b["move_z"] = (b.ret / vol).where(vol > 0)
    return b[["symbol", "window_start", "move_z"]]


def flag_unusual(new: pd.DataFrame, history: pd.DataFrame, asset: str) -> pd.DataFrame:
    """
    new:     the batch's completed bars (symbol, window_start, close, volume)
    
    history: earlier bars of the same symbols, enough for MAX_SESSIONS sessions at the
             new bars' minutes plus the current session 

    Returns: flagged new bars with symbol, window_start, close, volume, volume_z,
    move_z, reasons.
    """
    tz = SESSION_TZ[asset]
    cols = ["symbol", "window_start", "close", "volume"]
    bars = pd.concat([history[cols], new[cols]], ignore_index=True)
    bars = _local(bars.drop_duplicates(["symbol", "window_start"], keep="last"), tz)
    n = _local(new[cols].reset_index(drop=True), tz)

    n["volume_z"] = _volume_z(n, bars)
    n = n.merge(_move_z(bars), on=["symbol", "window_start"], how="left")
    by_volume = n.volume_z >= VOLUME_Z
    by_move = n.move_z.abs() >= MOVE_Z
    n["reasons"] = np.select([by_volume & by_move, by_volume, by_move], ["volume,move", "volume", "move"], "")
    return n.loc[by_volume | by_move, cols + ["volume_z", "move_z", "reasons"]].reset_index(drop=True)