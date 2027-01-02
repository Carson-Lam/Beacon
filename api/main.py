"""
Beacon read API

Phase 5 MCP tools: 
    "fetch latest signals" -> /signals,
    "query feature store" -> /features, 
    "run backtest" -> POST /backtest) 
    
Phase 6:   
    Dashboard reads the same endpoints

Storage access (API doesnt contends with dbt_transform):
  - Requests use an in-memory DuckDB connection.

  - Gold Parquet is read with read_parquet. 

  - Silver Delta (predictions) is read with the deltalake library with each read as a 
    committed snapshot to avoid mid-write MERGE errors.

"""

import os
import time
from datetime import date, datetime, timedelta, timezone
from typing import Literal

import duckdb
import pandas as pd
from deltalake import DeltaTable
from fastapi import FastAPI, HTTPException, Query
from pydantic import AwareDatetime, BaseModel, Field

from config.universe import load_universe
from ml.backtest import DEFAULT_COST_BPS, backtest

MODEL_NAME = "beacon-direction"
EXPERIMENT = "beacon-direction"
UNIVERSE = "UNIVERSE"
NOT_FEATURES = {"ticker", "trade_date"}

app = FastAPI(title="Beacon API", version="0.4.0",
              description="Read layer over Beacon's gold and silver tables and model registry. ")


def gold_dir() -> str:
    return os.environ.get("BEACON_GOLD_DIR", "/app/data/gold")


def silver_dir() -> str:
    return os.environ.get("BEACON_SILVER_DIR", "/app/data/silver")

# Bugfix 1/1/27: The unusual-activity table is only written when a bar is flagged, so it may not exist yet
def has_table(path: str) -> bool:
    return os.path.isdir(f"{path}/_delta_log")

def query_gold(sql: str, params: list | None = None) -> pd.DataFrame:
    """In-memory DuckDB over gold Parquet, retried once in case dbt is rewriting the file."""
    for attempt in (1, 2):
        try:
            return duckdb.connect().execute(sql.format(gold=gold_dir()), params or []).df()
        except duckdb.IOException:
            if attempt == 2:
                raise HTTPException(503, "Gold table unavailable (missing or mid-rewrite); retry shortly")
            time.sleep(0.5)


def clean(value):
    """NaN, NaT and numpy scalars -> JSON-friendly Python values."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return value.item() if hasattr(value, "item") else value


# ---- /signals ---------------------------------------------------------------------------

class Signal(BaseModel):
    symbol: str
    trade_date: date = Field(description="Session close the features are from")
    signal: Literal["above_base_rate", "below_base_rate", "no_model_edge"] = Field(
        description="How the champion's probability compares with the recent base rate. "
                    "no_model_edge: the champion is the always-up baseline and makes no per-stock call")
    probability: float | None = Field(description="P(5-day forward return > 0)")
    base_rate: float = Field(description="Up-rate of the last year of training data")
    model_version: int
    model_kind: str
    scored_at: datetime


@app.get("/signals/{symbol}", response_model=Signal, tags=["signals"])
def get_signal(symbol: str, as_of: AwareDatetime | None = None):
    """Latest prediction model_inference wrote for one equity or the latest known at as_of."""
    symbol = symbol.upper()
    path = f"{silver_dir()}/predictions"
    if not has_table(path):
        raise HTTPException(404, "No predictions yet: model_inference has not run")
    rows = DeltaTable(path).to_pyarrow_table(filters=[("symbol", "=", symbol)]).to_pandas()
    if as_of:
        rows = rows[rows.scored_at <= as_of]
    if rows.empty:
        raise HTTPException(404, f"No prediction for {symbol} ")
    r = rows.sort_values(["trade_date", "scored_at"]).iloc[-1]
    no_edge = pd.isna(r.label)
    return Signal(
        symbol=symbol, trade_date=r.trade_date,
        signal="no_model_edge" if no_edge else ("above_base_rate" if r.label == 1 else "below_base_rate"),
        probability=None if no_edge else float(r.probability), base_rate=float(r.threshold),
        model_version=int(r.model_version), model_kind=str(r.model_kind), scored_at=r.scored_at,
    )

# ---- /unusual-activity and /sentiment ----------------------------------------------------

class UnusualBar(BaseModel):
    window_start: datetime = Field(description="Start of the flagged 1-minute bar, UTC")
    close: float
    volume: float
    volume_z: float | None = Field(description="Volume against the same minute of prior sessions")
    move_z: float | None = Field(description="Log return against earlier returns in the same session")
    reasons: str = Field(description="volume, move or both")


class UnusualActivity(BaseModel):
    symbol: str
    since: datetime
    as_of: datetime
    bars: list[UnusualBar]


@app.get("/unusual-activity/{symbol}", response_model=UnusualActivity, tags=["signals"])
def get_unusual_activity(symbol: str, as_of: AwareDatetime | None = None, days: int = Query(1, ge=1, le=30)):
    """1-minute bars flagged in the days before as_of w the newest first"""
    symbol = symbol.upper()
    row = next((r for r in load_universe(live=True) if r["ticker"] == symbol), None)
    if row is None:
        raise HTTPException(404, f"{symbol} is not streamed")
    as_of = (as_of or datetime.now(timezone.utc)).astimezone(timezone.utc)
    since = as_of - timedelta(days=days)
    asset = "crypto" if row["asset_class"] == "crypto" else "equities"
    path = f"{silver_dir()}/unusual_activity/{asset}"
    if not has_table(path):
        return UnusualActivity(symbol=symbol, since=since, as_of=as_of, bars=[])
    df = DeltaTable(path).to_pyarrow_table(filters=[
        ("symbol", "=", row["alpaca_symbol"].replace("/", "-")), 
        ("window_date", ">=", since.date())]).to_pandas()
    start = pd.to_datetime(df.window_start, utc=True)
    known = (start > since) & (start + pd.Timedelta(minutes=1) <= as_of)  # a bar is known once it closes
    df = df.assign(window_start=start)[known].sort_values("window_start", ascending=False)
    return UnusualActivity(symbol=symbol, since=since, as_of=as_of, bars=[
        UnusualBar(**{c: clean(r[c]) for c in UnusualBar.model_fields}) for _, r in df.iterrows()])


class Sentiment(BaseModel):
    symbol: str
    computed_at: datetime
    mention_count_24h: int
    bullish_ratio: float | None = Field(description="positive / (positive + negative) FinBERT labels")
    velocity_1h_vs_24h_avg: float | None


@app.get("/sentiment/{symbol}", response_model=Sentiment, tags=["signals"])
def get_sentiment(symbol: str, as_of: AwareDatetime | None = None):
    """Latest rolling 24h aggregate in the day before as_of"""
    symbol = symbol.upper()
    as_of = (as_of or datetime.now(timezone.utc)).astimezone(timezone.utc)
    path = f"{silver_dir()}/sentiment/aggregates"
    if not has_table(path):
        raise HTTPException(404, "No sentiment aggregates yet")
    df = DeltaTable(path).to_pyarrow_table(filters=[
        ("ticker", "=", symbol), ("computed_at", ">", as_of - timedelta(days=1)),
        ("computed_at", "<=", as_of)]).to_pandas()
    if df.empty:
        raise HTTPException(404, f"No sentiment for {symbol} in the 24h before {as_of:%Y-%m-%d %H:%M} UTC")
    r = df.sort_values("computed_at").iloc[-1]
    return Sentiment(symbol=symbol, **{c: clean(r[c]) for c in Sentiment.model_fields if c != "symbol"})


# ---- /features --------------------------------------------------------------------------

class Features(BaseModel):
    symbol: str
    trade_date: date
    features: dict[str, float | None] = Field(description="Scale-invariant features from mart_model_features")


@app.get("/features/{symbol}", response_model=Features, tags=["features"])
def get_features(symbol: str):
    """Latest feature-store row for one equity."""
    symbol = symbol.upper()
    df = query_gold("select * from read_parquet('{gold}/mart_model_features.parquet') "
                    "where ticker = ? order by trade_date desc limit 1", [symbol])
    if df.empty:
        raise HTTPException(404, f"No feature row for {symbol}")
    r = df.iloc[0]
    return Features(symbol=symbol, trade_date=r.trade_date,
                    features={c: clean(r[c]) for c in df.columns if c not in NOT_FEATURES})


# ---- /backtest --------------------------------------------------------------------------

class Report(BaseModel):
    total_return: float
    cagr: float
    sharpe: float | None
    max_drawdown: float
    win_rate: float | None
    turnover: float
    exposure: float


class EquityPoint(BaseModel):
    trade_date: date
    strategy: float
    buy_and_hold: float


class Backtest(BaseModel):
    scope: str = Field(description="A symbol or UNIVERSE for the equal-weight portfolio")
    cost_bps: float
    start_date: date
    end_date: date
    n_days: int
    strategy: Report
    buy_and_hold: Report
    equity: list[EquityPoint]


class StoredBacktest(Backtest):
    model_version: int
    model_kind: str
    computed_at: datetime


class BacktestRequest(BaseModel):
    symbol: str = Field(UNIVERSE, description="A symbol or UNIVERSE for every symbol equal-weighted")
    threshold: float | None = Field(None, ge=0, le=1, description=(
        "Go long when probability >= this. Omit to use each fold's own base rate"))
    cost_bps: float = Field(DEFAULT_COST_BPS, ge=0, le=200, description="Cost per side, basis points")
    start_date: date | None = None
    end_date: date | None = None


REPORT_FIELDS = list(Report.model_fields)


def equity_points(df: pd.DataFrame) -> list[EquityPoint]:
    return [EquityPoint(trade_date=pd.Timestamp(r.trade_date).date(), strategy=r.strategy,
                        buy_and_hold=r.buy_and_hold) for r in df.itertuples()]


@app.get("/backtest/{symbol}", response_model=StoredBacktest, tags=["backtest"])
def get_backtest(symbol: str):
    """The champion's stored walk-forward backtest with buy-and-hold over the same days."""
    scope = symbol.upper()
    summary = query_gold("select * from read_parquet('{gold}/backtest_summary.parquet') where scope = ?", [scope])
    if summary.empty:
        raise HTTPException(404, f"No stored backtest for {scope}")
    s = summary.iloc[0]
    equity = query_gold("select trade_date, strategy, buy_and_hold from read_parquet("
                        "'{gold}/backtest_equity.parquet') where scope = ? order by trade_date", [scope])
    return StoredBacktest(
        scope=scope, cost_bps=s.cost_bps, start_date=s.start_date, end_date=s.end_date, n_days=int(s.n_days),
        strategy=Report(**{k: clean(s[f"strategy_{k}"]) for k in REPORT_FIELDS}),
        buy_and_hold=Report(**{k: clean(s[f"buy_and_hold_{k}"]) for k in REPORT_FIELDS}),
        equity=equity_points(equity), model_version=int(s.model_version), model_kind=str(s.model_kind),
        computed_at=s.computed_at,
    )


@app.post("/backtest", response_model=Backtest, tags=["backtest"])
def run_backtest(req: BacktestRequest):
    """On-demand rerun of the champion's walk-forward signals with other settings"""
    scope = req.symbol.upper()
    where, params = ["true"], []
    if scope != UNIVERSE:
        where.append("ticker = ?")
        params.append(scope)
    if req.start_date:
        where.append("trade_date >= ?")
        params.append(req.start_date)
    if req.end_date:
        where.append("trade_date <= ?")
        params.append(req.end_date)
    bars = query_gold("select ticker, trade_date, open, prob, threshold from read_parquet("
                      "'{gold}/backtest_signals.parquet') where " + " and ".join(where), params)
    if bars.empty:
        raise HTTPException(404, f"No backtest signals for {scope} in that range")
    line = bars.threshold if req.threshold is None else req.threshold
    bars["signal"] = (bars.prob >= line).astype(int)
    try:
        r = backtest(bars, req.cost_bps)
    except ValueError as e:  # fewer than three opens in range
        raise HTTPException(422, str(e))
    s = r["strategy"]
    return Backtest(
        scope=scope, cost_bps=req.cost_bps, start_date=s["start_date"], end_date=s["end_date"],
        n_days=s["n_days"], strategy=Report(**{k: s[k] for k in REPORT_FIELDS}),
        buy_and_hold=Report(**{k: r["buy_and_hold"][k] for k in REPORT_FIELDS}), equity=equity_points(r["equity"]),
    )


# ---- /model -----------------------------------------------------------------------------

class FoldMetrics(BaseModel):
    test_year: int
    log_loss: float
    always_up_log_loss: float
    roc_auc: float | None
    base_rate: float | None


class ModelInfo(BaseModel):
    version: int
    kind: Literal["baseline", "xgb_cal"]
    has_edge: bool = Field(description="False when the champion is the always-up baseline")
    variant: str | None
    features: list[str]
    trained_at: datetime = Field(description="When the champion version was registered")
    last_retrain_at: datetime | None = Field(description="Start of the latest training run, promoted or not")
    decision: str | None = Field(description="The promotion gate's decision and reason for this version")
    gate_log_loss: float | None = Field(description="Mean walk-forward log loss the gate scored it on")
    always_up_log_loss: float | None
    latest_fold: FoldMetrics | None = Field(description="Most recent walk-forward test year")


def mlflow_client():
    from mlflow import MlflowClient  # imported here so the other endpoints dont need MLflow
    return MlflowClient()


def ms_to_datetime(ms) -> datetime:
    return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc)


def latest_fold(client, run_id: str) -> FoldMetrics | None:
    def last(key):
        history = client.get_metric_history(run_id, key)
        return max(history, key=lambda m: m.step) if history else None
    ll, au = last("xgb_cal_log_loss"), last("always_up_log_loss")
    if ll is None or au is None:
        return None
    auc, base = last("xgb_cal_roc_auc"), last("base_rate")
    return FoldMetrics(test_year=ll.step, log_loss=ll.value, always_up_log_loss=au.value,
                       roc_auc=auc.value if auc else None, base_rate=base.value if base else None)


@app.get("/model", response_model=ModelInfo, tags=["model"])
def get_model():
    """Champion version, when it was trained, its latest walk-forward fold."""
    try:
        client = mlflow_client()
        champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
        experiment = client.get_experiment_by_name(EXPERIMENT)
        runs = client.search_runs([experiment.experiment_id], filter_string="attributes.run_name = 'train'",
                                  order_by=["attributes.start_time DESC"], max_results=1) if experiment else []
        tags = champion.tags
        kind = tags.get("kind", "xgb_cal")
        fold = latest_fold(client, champion.run_id) if kind != "baseline" else None
    except Exception as e: 
        raise HTTPException(503, f"Model registry unavailable: {e.__class__.__name__}")
    number = lambda k: float(tags[k]) if k in tags else None  # noqa: E731
    return ModelInfo(
        version=int(champion.version), kind=kind, has_edge=kind != "baseline", variant=tags.get("variant"),
        features=tags.get("features", "").split(",") if tags.get("features") else [],
        trained_at=ms_to_datetime(champion.creation_timestamp),
        last_retrain_at=ms_to_datetime(runs[0].info.start_time) if runs else None,
        decision=tags.get("decision"), gate_log_loss=number("gate_log_loss"),
        always_up_log_loss=number("always_up_log_loss"), latest_fold=fold,
    )