"""
Backtests the champion model and use it for the Ticker Detail backtest card

Strategy: long a symbol when the champion's probability is at or above the fold's
threshold and flat otherwise. Threshold is bassed on the fold's always up probability 
which means the strategy is long if the model is at least as bullish as the recent market.

Outputs:
  - backtest.json, backtest_summary.csv, backtest_equity.csv and backtest_* metrics
    on the champion's MLflow run
  - gold/backtest_summary.parquet  
  - gold/backtest_equity.parquet   strategy, buy&hold equity per symbol
  - gold/backtest_signals.parquet  the inputs (open, prob, threshold) for the API
"""

import argparse
import os
import tempfile
from datetime import datetime, timezone

import duckdb
import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from ml.backtest import DEFAULT_COST_BPS, backtest
from ml.tracking import require_tracking_server
from ml.train import CHAMPION, GOLD_DIR, MODEL_NAME, OOS_FILE, baseline_oos, load_training_set

UNIVERSE = "UNIVERSE"


def champion_oos(champion) -> pd.DataFrame:
    """The champion's walk-forward test-period probabilities and thresholds."""
    if champion.tags.get("kind") == "baseline":
        return baseline_oos(load_training_set())
    with tempfile.TemporaryDirectory() as d:
        try:
            path = mlflow.artifacts.download_artifacts(run_id=champion.run_id, artifact_path=OOS_FILE, dst_path=d)
        except (MlflowException, OSError) as e:
            raise RuntimeError(f"Champion version {champion.version} has no {OOS_FILE} (trained before step 13). "
                               "Run ml.train again so the next candidate carries one.") from e
        return pd.read_csv(path, parse_dates=["trade_date"])


def load_opens(gold_dir=GOLD_DIR) -> pd.DataFrame:
    con = duckdb.connect()
    con.execute("set TimeZone = 'UTC'")  
    return con.execute(f"""
        select ticker, cast(ts as date) as trade_date, open
        from read_parquet('{gold_dir}/mart_ticker_history.parquet')
        where timeframe = '1d'
    """).df()


def write_gold(df: pd.DataFrame, name: str, gold_dir=GOLD_DIR):
    """Write to a temp file and rename"""
    final = os.path.join(gold_dir, name)
    duckdb.connect().execute(f"copy (select * from df) to '{final}.tmp' (format parquet)")
    os.replace(f"{final}.tmp", final)


def summary_row(scope: str, result: dict, champion, computed_at: str) -> dict:
    s, b = result["strategy"], result["buy_and_hold"]
    dates = {k: s[k] for k in ("start_date", "end_date", "n_days")}
    metrics = [k for k in s if k not in dates]
    return {
        "scope": scope, "model_version": int(champion.version), "model_kind": champion.tags.get("kind"),
        "cost_bps": result["cost_bps"], **dates,
        **{f"strategy_{k}": s[k] for k in metrics}, **{f"buy_and_hold_{k}": b[k] for k in metrics},
        "computed_at": computed_at,
    }


def main():
    require_tracking_server() 
    parser = argparse.ArgumentParser()
    parser.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS)
    cost_bps = parser.parse_args().cost_bps

    client = MlflowClient()
    champion = client.get_model_version_by_alias(MODEL_NAME, CHAMPION)
    oos = champion_oos(champion)
    oos["trade_date"] = pd.to_datetime(oos.trade_date)
    bars = oos.merge(load_opens(), on=["ticker", "trade_date"], how="inner")
    if len(bars) < len(oos):
        print(f"Warning: {len(oos) - len(bars)} prediction rows have no daily open in mart_ticker_history")
    bars["signal"] = (bars.prob >= bars.threshold).astype(int)

    computed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    universe = backtest(bars, cost_bps)
    rows = [summary_row(UNIVERSE, universe, champion, computed_at)]
    curves = [universe["equity"].assign(scope=UNIVERSE)]
    for ticker, b in bars.groupby("ticker"):
        if len(b) < 3:
            continue  # needs a signal day, an entry open and an exit open
        r = backtest(b, cost_bps)
        rows.append(summary_row(ticker, r, champion, computed_at))
        curves.append(r["equity"].assign(scope=ticker))
    summary = pd.DataFrame(rows)
    equity = pd.concat(curves, ignore_index=True)[["scope", "trade_date", "strategy", "buy_and_hold"]]

    write_gold(summary, "backtest_summary.parquet")
    write_gold(equity, "backtest_equity.parquet")
    write_gold(bars[["ticker", "trade_date", "test_year", "open", "prob", "threshold"]], "backtest_signals.parquet")

    run_id = champion.run_id
    report = {k: universe[k] for k in ("cost_bps", "strategy", "buy_and_hold")}
    client.log_dict(run_id, {"model_version": int(champion.version), "computed_at": computed_at, **report},
                    "backtest.json")
    client.log_text(run_id, summary.to_csv(index=False), "backtest_summary.csv")
    client.log_text(run_id, universe["equity"].to_csv(index=False), "backtest_equity.csv")
    for side in ("strategy", "buy_and_hold"):
        for k in ("total_return", "cagr", "sharpe", "max_drawdown"):
            if universe[side][k] is not None:
                client.log_metric(run_id, f"backtest_{side}_{k}", universe[side][k])

    print(f"Champion v{champion.version} ({champion.tags.get('kind')}), {cost_bps:g} bps per side, "
          f"{report['strategy']['start_date']} to {report['strategy']['end_date']}, {bars.ticker.nunique()} symbols")
    print(pd.DataFrame({"strategy": report["strategy"], "buy_and_hold": report["buy_and_hold"]}).to_string())


if __name__ == "__main__":
    main()