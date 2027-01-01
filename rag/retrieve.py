"""
Function toolbox for point-in-time retrieval for the research graph 
that turns a natural language question, parses it, gathers relevant sources, and writes a note.

Search can only go back as far as as_of
"""

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from rag import store

MARKET_TZ = ZoneInfo("America/New_York")

CAPS = {"filing": 4, "news": 4, "post": 2} 

# How far back each source is searched
LOOKBACK_DAYS = {"filing": 400, "news": 14, "post": 3}  # 400 days always covers the latest yearly 10-K
MOVE_LOOKBACK_DAYS = {**LOOKBACK_DAYS, "news": 3}       # why_moved questions


def resolve_as_of(value: str | None = None) -> datetime:
    """
    Turns date given by caller to UTC moment
    """
    now = datetime.now(timezone.utc)
    if value is None: # no date, use everything up to now
        return now
    if len(value) == 10:
        as_of = datetime.combine(date.fromisoformat(value), time.max)
    else:
        as_of = datetime.fromisoformat(value)
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=MARKET_TZ)
    return min(as_of.astimezone(timezone.utc), now) # assume New York if no timezone


def retrieve(conn, question: str, ticker: str, source: str, as_of: datetime, days: int) -> list[dict]:
    """Closest chunks from one source published in the days before as_of"""
    return store.search(conn, question, ticker, source, CAPS[source],
                        since=as_of - timedelta(days=days), as_of=as_of)