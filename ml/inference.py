"""
Nightly batch inference (since the model is daily) run by the model_inference DAG.

What the file does:
- Reads the champion model once and loads that version BY NUMBER to prevent model 
mixing during a run.
- Scores each equity's latest row of mart_model_features with the feature list 
the version was trained on and MERGEs by row into silver/predictions. 

Columns:
  probability    calibrated P(5-day forward return > 0)

  label          1 if probability >= threshold, else 0. NULL when the champion is the
                 always-up baseline

  threshold      the up-rate of the last year of its training data
  model_version, model_kind, scored_at

"""

import os
from datetime import datetime, timezone

import duckdb
import mlflow.sklearn
import pandas as pd
import pyarrow as pa
from deltalake import DeltaTable, write_deltalake
from mlflow import MlflowClient

from ml.tracking import require_tracking_server
from ml.train import CHAMPION, GOLD_DIR, MODEL_NAME

SILVER_DIR = os.environ.get("BEACON_SILVER_DIR", "/opt/airflow/data/silver")
PREDICTIONS = f"{SILVER_DIR}/predictions"


def latest_features(features: list[str], gold_dir=GOLD_DIR) -> pd.DataFrame:
    """Each ticker's most recent feature row (features come from our own registry tag)."""
    df = duckdb.connect().execute(f"""
        select ticker, trade_date, {", ".join(features)}
        from read_parquet('{gold_dir}/mart_model_features.parquet')
        qualify row_number() over (partition by ticker order by trade_date desc) = 1
        order by ticker
    """).df()
    df[features] = df[features].astype("float64")  # model dtype
    return df


def champion_threshold(champion) -> float | None:
    if "threshold" in champion.tags:
        return float(champion.tags["threshold"])
    if champion.tags.get("kind") == "baseline":
        return None  # registered before thresholds were tagged;
    raise RuntimeError(f"Champion v{champion.version} has no threshold tag (registered before step 14). "
                       "Run ml.train so the next candidate carries one.")


def score(model, rows: pd.DataFrame, features: list[str], champion, threshold: float | None,
          scored_at: datetime) -> pd.DataFrame:
    prob = model.predict_proba(rows[features])[:, 1]
    baseline = champion.tags.get("kind") == "baseline"
    threshold_col = prob if threshold is None else threshold
    label = pd.array([pd.NA] * len(rows), dtype="Int64") if baseline \
        else pd.array((prob >= threshold_col).astype(int), dtype="Int64")
    out = pd.DataFrame({
        "symbol": rows.ticker.astype(str).to_numpy(),
        "trade_date": pd.to_datetime(rows.trade_date).dt.date.to_numpy(),
        "probability": prob,
        "label": label,
        "threshold": threshold_col,
        "model_version": int(champion.version),
        "model_kind": str(champion.tags.get("kind")),
    })
    out["scored_at"] = pd.Series(pd.Timestamp(scored_at), index=out.index).astype("datetime64[us, UTC]")
    return out


def write_predictions(df: pd.DataFrame, path: str = PREDICTIONS) -> dict:
    """MERGE on (symbol, trade_date)"""
    table = pa.Table.from_pandas(df, preserve_index=False)
    if not DeltaTable.is_deltatable(path):
        write_deltalake(path, table)
        return {"num_target_rows_inserted": len(df), "num_target_rows_updated": 0}
    return (
        DeltaTable(path)
        .merge(source=table, predicate="t.symbol = s.symbol AND t.trade_date = s.trade_date",
               source_alias="s", target_alias="t")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute()
    )


def main():
    require_tracking_server() 
    client = MlflowClient()
    champion = client.get_model_version_by_alias(MODEL_NAME, CHAMPION)
    features = champion.tags["features"].split(",")
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{champion.version}")

    rows = latest_features(features)
    if rows.empty:
        raise RuntimeError("mart_model_features has no rows to score")
    latest = rows.trade_date.max()
    stale = rows.loc[rows.trade_date < latest, "ticker"].tolist()
    if stale:
        print(f"Warning: {len(stale)} tickers' latest features predate {pd.Timestamp(latest).date()}: {stale}")

    preds = score(model, rows, features, champion, champion_threshold(champion), datetime.now(timezone.utc))
    metrics = write_predictions(preds)
    bullish = preds.label.sum() if preds.label.notna().any() else "n/a (baseline champion)"
    print(f"Champion v{champion.version} ({champion.tags.get('kind')}) scored {len(preds)} equities "
          f"as of {pd.Timestamp(latest).date()}; bullish: {bullish}; "
          f"inserted={metrics.get('num_target_rows_inserted')} updated={metrics.get('num_target_rows_updated')}")


if __name__ == "__main__":
    main()