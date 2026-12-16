"""
model_inference

Runs on weekdays 7:30pm ET after dbt_transform rebuilds feature mart

- wait_for_dbt_transform using ExternalTaskSensor 
- scores with ml.inference in the ML venv

"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.sensors.external_task import ExternalTaskSensor

ML_PYTHON = "/opt/ml-venv/bin/python"

default_args = {
    "owner": "beacon",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="model_inference",
    description="Weekday 7:30pm ET: champion scores the latest feature rows into silver/predictions",
    default_args=default_args,
    schedule="30 19 * * 1-5",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    tags=["ml", "inference"],
) as dag:

    wait_for_dbt_transform = ExternalTaskSensor(
        task_id="wait_for_dbt_transform",
        external_dag_id="dbt_transform",
        external_task_id=None,
        execution_delta=timedelta(minutes=30),
        allowed_states=["success"],
        failed_states=["failed"],  # fail if dbt_transform fails
        mode="reschedule",
        poke_interval=300,
        timeout=2 * 60 * 60,
    )

    score = BashOperator(
        task_id="score",
        bash_command=f"{ML_PYTHON} -m ml.inference",
        cwd="/opt/airflow",
    )

    wait_for_dbt_transform >> score