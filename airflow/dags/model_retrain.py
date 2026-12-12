"""
model_retrain

Retrains model on Sunday 8pm ET weekly retrain on the week's data

- train_and_gate trains with Walk-forward evaluation, registration and the promotion
  gate run in one process

- backtest_champion rewrites the gold data mart backtest tables for whichever
  model version is champion afterwards

"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

ML_PYTHON = "/opt/ml-venv/bin/python"

default_args = {
    "owner": "beacon",
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

with DAG(
    dag_id="model_retrain",
    description="Sunday 8pm ET: retrain, gate, and backtest the champion",
    default_args=default_args,
    schedule="0 20 * * 0",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    tags=["ml", "training"],
) as dag:

    train_and_gate = BashOperator(
        task_id="train_and_gate",
        bash_command=f"{ML_PYTHON} -m ml.train",
        cwd="/opt/airflow",
        execution_timeout=timedelta(hours=1),
    )

    backtest_champion = BashOperator(
        task_id="backtest_champion",
        bash_command=f"{ML_PYTHON} -m ml.backtest_champion",
        cwd="/opt/airflow",
        execution_timeout=timedelta(minutes=20),
    )

    train_and_gate >> backtest_champion