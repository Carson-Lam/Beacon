"""
Contract tests for api/main.py against fixed gold Parquet and a fixed silver Delta table
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from deltalake import DeltaTable, write_deltalake
from fastapi.testclient import TestClient

import api.main as api
from ml.backtest import backtest

DAYS = pd.bdate_range("2026-01-02", periods=40)
SCORED = datetime(2026, 2, 27, 0, 30, tzinfo=timezone.utc)


def predictions(rows):
    df = pd.DataFrame(rows, columns=["symbol", "trade_date", "probability", "label", "threshold",
                                     "model_version", "model_kind"])
    df["trade_date"] = pd.to_datetime(df.trade_date).dt.date
    df["label"] = df.label.astype("Int64")
    df["scored_at"] = pd.Series(pd.Timestamp(SCORED), index=df.index).astype("datetime64[us, UTC]")
    return pa.Table.from_pandas(df, preserve_index=False)


def write_parquet(df, path):
    duckdb.connect().execute(f"copy (select * from df) to '{path}' (format parquet)")


@pytest.fixture
def client(tmp_path, monkeypatch):
    gold, silver = tmp_path / "gold", tmp_path / "silver"
    gold.mkdir()
    silver.mkdir()
    monkeypatch.setenv("BEACON_GOLD_DIR", str(gold))
    monkeypatch.setenv("BEACON_SILVER_DIR", str(silver))

    write_deltalake(str(silver / "predictions"), predictions([
        ("AAPL", "2026-02-25", 0.51, 0, 0.53, 2, "xgb_cal"),
        ("AAPL", "2026-02-26", 0.57, 1, 0.53, 2, "xgb_cal"),   # latest for AAPL
        ("MSFT", "2026-02-26", 0.53, None, 0.53, 1, "baseline"),
    ]))

    write_parquet(pd.DataFrame({"ticker": ["AAPL", "AAPL"], "trade_date": [DAYS[-2].date(), DAYS[-1].date()],
                                "ret_5d": [0.01, 0.02], "rsi_14": [55.0, 61.0], "mention_count": [np.nan, np.nan]}),
                  gold / "mart_model_features.parquet")

    rng = np.random.default_rng(0)
    signals = pd.concat([pd.DataFrame({
        "ticker": t, "trade_date": DAYS, "test_year": 2026,
        "open": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(DAYS)))),
        "prob": rng.uniform(0.45, 0.6, len(DAYS)), "threshold": 0.53,
    }) for t in ("AAPL", "MSFT")], ignore_index=True)
    write_parquet(signals, gold / "backtest_signals.parquet")

    summary, equity = [], []
    for scope, bars in (("UNIVERSE", signals), ("AAPL", signals[signals.ticker == "AAPL"])):
        r = backtest(bars.assign(signal=(bars.prob >= bars.threshold).astype(int)))
        s = r["strategy"]
        summary.append({"scope": scope, "model_version": 2, "model_kind": "xgb_cal", "cost_bps": 5.0,
                        "start_date": s["start_date"], "end_date": s["end_date"], "n_days": s["n_days"],
                        **{f"strategy_{k}": v for k, v in s.items() if k not in ("start_date", "end_date", "n_days")},
                        **{f"buy_and_hold_{k}": v for k, v in r["buy_and_hold"].items()
                           if k not in ("start_date", "end_date", "n_days")},
                        "computed_at": SCORED.isoformat()})
        equity.append(r["equity"].assign(scope=scope))
    write_parquet(pd.DataFrame(summary), gold / "backtest_summary.parquet")
    write_parquet(pd.concat(equity, ignore_index=True), gold / "backtest_equity.parquet")

    return TestClient(api.app)


def test_latest_prediction(client):
    body = client.get("/signals/aapl").json()
    assert body["symbol"] == "AAPL" and body["trade_date"] == "2026-02-26"
    assert body["signal"] == "above_base_rate" and body["probability"] == 0.57
    assert body["base_rate"] == 0.53 and body["model_version"] == 2


def test_baseline_champion_no_model(client):
    body = client.get("/signals/MSFT").json()
    assert body["signal"] == "no_model_edge" and body["probability"] is None and body["model_kind"] == "baseline"


def test_deleted_prediction_404(client, tmp_path):
    assert client.get("/signals/MSFT").status_code == 200
    DeltaTable(str(tmp_path / "silver" / "predictions")).delete("symbol = 'MSFT'")
    assert client.get("/signals/MSFT").status_code == 404
    assert client.get("/signals/BTC").status_code == 404


def test_signals_before_inference(client, tmp_path, monkeypatch):
    monkeypatch.setenv("BEACON_SILVER_DIR", str(tmp_path / "empty"))
    r = client.get("/signals/AAPL")
    assert r.status_code == 404 and "not run" in r.json()["detail"]

def test_signal_as_of(client):
    before = {"as_of": (SCORED - timedelta(minutes=1)).isoformat()}
    assert client.get("/signals/AAPL", params={"as_of": SCORED.isoformat()}).status_code == 200
    assert client.get("/signals/AAPL", params=before).status_code == 404
    assert client.get("/signals/AAPL", params={"as_of": "2026-02-26T12:00:00"}).status_code == 422  

def utc(df, col):
    return df.assign(**{col: pd.to_datetime(df[col], utc=True).astype("datetime64[us, UTC]")})

def test_unusual_activity_asof(client, tmp_path):
    assert client.get("/unusual-activity/TSLA").json()["bars"] == []  # nothing flagged yet
    starts = ["2026-02-24T15:00", "2026-02-26T15:30", "2026-02-26T15:31"]
    df = pd.DataFrame({"symbol": "TSLA", "window_start": starts, "close": 400.0, "volume": 1e5,
                       "volume_z": [3.5, 6.273, np.nan], "move_z": [np.nan, -4.418, 5.0],
                       "reasons": ["volume", "volume,move", "move"],
                       "window_date": [pd.Timestamp(s).date() for s in starts]})
    write_deltalake(str(tmp_path / "silver/unusual_activity/equities"),
                    pa.Table.from_pandas(utc(df, "window_start"), preserve_index=False),
                    partition_by=["symbol", "window_date"])

    def bars(as_of, **params):
        return client.get("/unusual-activity/tsla", params={"as_of": as_of, **params}).json()["bars"]

    assert [(b["volume_z"], b["move_z"]) for b in bars("2026-02-26T15:31:30Z")] == [(6.273, -4.418)]
    assert [b["reasons"] for b in bars("2026-02-26T15:32:00Z", days=4)] == ["move", "volume,move", "volume"]
    assert client.get("/unusual-activity/GOOGL").status_code == 404  # in the universe but not streamed


def test_sentiment_asof(client, tmp_path):
    assert client.get("/sentiment/BTC").status_code == 404
    df = pd.DataFrame({"ticker": "BTC", "computed_at": ["2026-02-26T15:00", "2026-02-26T16:00"],
                       "mention_count_24h": [100, 140], "bullish_ratio": [np.nan, 0.6],
                       "velocity_1h_vs_24h_avg": [1.0, 2.0]})
    write_deltalake(str(tmp_path / "silver/sentiment/aggregates"),
                    pa.Table.from_pandas(utc(df, "computed_at"), preserve_index=False), partition_by=["ticker"])

    first = client.get("/sentiment/btc", params={"as_of": "2026-02-26T15:30:00Z"}).json()
    assert first["mention_count_24h"] == 100 and first["bullish_ratio"] is None
    assert client.get("/sentiment/BTC", params={"as_of": "2026-02-26T17:00:00Z"}).json()["mention_count_24h"] == 140
    assert client.get("/sentiment/BTC", params={"as_of": "2026-02-28T00:00:00Z"}).status_code == 404 

def test_features_returns_lates(client):
    body = client.get("/features/AAPL").json()
    assert body["trade_date"] == str(DAYS[-1].date())
    assert body["features"] == {"ret_5d": 0.02, "rsi_14": 61.0, "mention_count": None}
    assert client.get("/features/ZZZZ").status_code == 404


def test_stored_backtest(client):
    body = client.get("/backtest/AAPL").json()
    assert set(body["buy_and_hold"]) == set(body["strategy"]) >= {"total_return", "max_drawdown", "win_rate"}
    assert body["model_version"] == 2 and len(body["equity"]) == body["n_days"]
    assert client.get("/backtest/universe").json()["scope"] == "UNIVERSE"
    assert client.get("/backtest/ZZZZ").status_code == 404


def test_on_demand_backtest(client):
    body = client.post("/backtest", json={"symbol": "AAPL", "threshold": 0, "cost_bps": 0}).json()
    assert body["strategy"]["total_return"] == pytest.approx(body["buy_and_hold"]["total_return"], abs=1e-12)
    assert body["strategy"]["exposure"] == 1.0


def test_on_demand_backtest_default(client):
    stored = client.get("/backtest/UNIVERSE").json()
    rerun = client.post("/backtest", json={}).json()
    assert rerun["strategy"]["total_return"] == pytest.approx(stored["strategy"]["total_return"], abs=1e-12)


def test_on_demand_backtest_validate(client):
    assert client.post("/backtest", json={"cost_bps": -1}).status_code == 422
    assert client.post("/backtest", json={"threshold": 1.5}).status_code == 422
    assert client.post("/backtest", json={"symbol": "ZZZZ"}).status_code == 404
    short = client.post("/backtest", json={"symbol": "AAPL", "start_date": str(DAYS[-2].date())})
    assert short.status_code == 422


class FakeRegistry:
    def __init__(self, kind):
        tags = {"kind": kind, "variant": "price", "features": "ret_1d,ret_5d", "decision": "promoted: ...",
                "gate_log_loss": "0.6800", "always_up_log_loss": "0.6900"}
        self.version = SimpleNamespace(version="3", tags=tags, run_id="r1", creation_timestamp=1764547200000)

    def get_model_version_by_alias(self, name, alias):
        return self.version

    def get_experiment_by_name(self, name):
        return SimpleNamespace(experiment_id="2")

    def search_runs(self, *a, **k):
        return [SimpleNamespace(info=SimpleNamespace(start_time=1764720000000))]

    def get_metric_history(self, run_id, key):
        values = {"xgb_cal_log_loss": 0.68, "always_up_log_loss": 0.69, "xgb_cal_roc_auc": 0.54, "base_rate": 0.55}
        return [SimpleNamespace(step=y, value=values[key]) for y in (2025, 2026)]


def test_model_reports(client, monkeypatch):
    monkeypatch.setattr(api, "mlflow_client", lambda: FakeRegistry("xgb_cal"))
    body = client.get("/model").json()
    assert body["version"] == 3 and body["has_edge"] and body["features"] == ["ret_1d", "ret_5d"]
    assert body["trained_at"].startswith("2025-12-01") and body["last_retrain_at"].startswith("2025-12-03")
    assert body["latest_fold"]["test_year"] == 2026 and body["latest_fold"]["log_loss"] == 0.68


def test_model_baseline_champion(client, monkeypatch):
    monkeypatch.setattr(api, "mlflow_client", lambda: FakeRegistry("baseline"))
    body = client.get("/model").json()
    assert body["has_edge"] is False and body["latest_fold"] is None


def test_model_503(client, monkeypatch):
    def down():
        raise ConnectionError("mlflow:5000 refused")
    monkeypatch.setattr(api, "mlflow_client", down)
    assert client.get("/model").status_code == 503