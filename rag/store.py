"""
Accesses rag_chunks in the beacon database (Postgres + pgvector).

Uses search() to make a vector query that filters the db based on your ticker
and source in one statement.

search() is the single vector query: the ticker/source filter and the HNSW top-k run in one
statement. The database sets hnsw.iterative_scan (rag/schema.sql) which applies the filter 
whilst searching the index. rag.retrieve calls search() once per source
"""

import os
from datetime import datetime

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from rag.embed import EmbeddingModelMismatch, configured_model, embed_query

SOURCES = ("filing", "news", "post")

# Find a chunk closest in meaning to a question (matching rows, closest cosine distance)
# with date bounds in the WHERE clause so we only get chunks before the as_of parameter
SEARCH_SQL = """
    SELECT id, source, doc_id, ticker, published_at, url, title, form, section, chunk_no, text,
        finbert_label, embedding <=> %(q)s AS distance
    FROM rag_chunks
    WHERE ticker = %(ticker)s AND source = %(source)s
      AND published_at > %(since)s AND published_at <= %(as_of)s 
    ORDER BY embedding <=> %(q)s
    LIMIT %(k)s
"""
# Save a chunk
INSERT_SQL = """
    INSERT INTO rag_chunks (source, doc_id, ticker, published_at, url, title, form, section,
                            chunk_no, text, embedding, embed_model, finbert_label)
    VALUES (%(source)s, %(doc_id)s, %(ticker)s, %(published_at)s, %(url)s, %(title)s, %(form)s,
            %(section)s, %(chunk_no)s, %(text)s, %(embedding)s, %(embed_model)s, %(finbert_label)s)
"""


def connect(dsn: str | None = None) -> psycopg.Connection:
    dsn = dsn or os.environ.get("BEACON_PG_DSN")
    if not dsn:
        raise RuntimeError("BEACON_PG_DSN is not set (see .env.example)")
    conn = psycopg.connect(dsn, row_factory=dict_row, autocommit=True)
    register_vector(conn)
    return conn


def stored_models(conn: psycopg.Connection, ticker: str, source: str) -> set[str]:
    rows = conn.execute("SELECT DISTINCT embed_model FROM rag_chunks WHERE ticker = %s AND source = %s",
                        (ticker, source)).fetchall()
    return {r["embed_model"] for r in rows}


def search(conn: psycopg.Connection, query: str, ticker: str, source: str, k: int, *,
           since: datetime, as_of: datetime) -> list[dict]:
    """Top-k chunks for one ticker and source, published in (since, as_of]"""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")

    model = configured_model()
    stored = stored_models(conn, ticker, source)
    if not stored:
        return []
    if stored != {model}:
        # Raise EmbeddingModelMismatch if the configured model differs from the stored rows
        raise EmbeddingModelMismatch(
            f"BEACON_EMBED_MODEL is {model!r} but {ticker}/{source} rows were embedded with "
            f"{sorted(stored)}. Fix the setting or re-embed those rows.")

    params = {"q": embed_query(query), "ticker": ticker, "source": source, "k": k,
              "since": since, "as_of": as_of}
    return conn.execute(SEARCH_SQL, params).fetchall()

def assert_single_model(conn: psycopg.Connection) -> None:
    """Ingest entry points call this at startup so a model change can't create a mixed store."""
    stored = {r["embed_model"] for r in conn.execute("SELECT DISTINCT embed_model FROM rag_chunks")}
    model = configured_model()
    if stored - {model}:
        raise EmbeddingModelMismatch(
            f"BEACON_EMBED_MODEL is {model!r} but rag_chunks holds {sorted(stored)}. "
            f"Fix the setting or re-embed the store before ingesting.")


def indexed_doc_ids(conn: psycopg.Connection, source: str, ticker: str) -> set[str]:
    rows = conn.execute("SELECT DISTINCT doc_id FROM rag_chunks WHERE source = %s AND ticker = %s",
                        (source, ticker)).fetchall()
    return {r["doc_id"] for r in rows}


def replace_document(conn: psycopg.Connection, source: str, doc_id: str, ticker: str,
                     rows: list[dict]) -> None:
    """
    Swap all chunks of one document for one ticker in a single transaction.
    Useful for when the consumer crashes or the article updates
    """
    with conn.transaction():
        conn.execute("DELETE FROM rag_chunks WHERE source = %s AND doc_id = %s AND ticker = %s",
                     (source, doc_id, ticker))
        with conn.cursor() as cur:
            cur.executemany(INSERT_SQL, rows)