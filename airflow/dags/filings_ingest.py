"""
filings_ingest

Weekdays 6:30pm ET, after the close: turns SEC filings (8-K, 10-Q, 10-K sections) for live
equities into rag_chunks in the beacon database.

- runs rag.filings in the RAG venv (edgartools, sentence-transformers, CPU torch)
- first run backfills 2 years; later runs only fetch accessions not yet indexed
- fails if any filing failed after ingesting the rest

"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

RAG_PYTHON = "/opt/rag-venv/bin/python"

default_args = {
    "owner": "beacon",
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

with DAG(
    dag_id="filings_ingest",
    description="Weekday 6:30pm ET: new SEC filings for live equities, by section, into rag_chunks",
    default_args=default_args,
    schedule="30 18 * * 1-5",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    tags=["rag", "ingest"],
) as dag:

    ingest = BashOperator(
        task_id="ingest_filings",
        bash_command=f"{RAG_PYTHON} -m rag.filings",
        cwd="/opt/airflow",
        execution_timeout=timedelta(hours=3),  # the first run backfills 2 years
    )