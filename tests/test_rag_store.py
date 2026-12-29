"""
rag_chunks tests against Postgres + pgvector 

Each test builds rag/schema.sql in a scratch schema and drops it afterwards

"""

import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import psycopg
import pytest

from rag import embed, store
from rag.embed import DEFAULT_MODEL, DIM, EmbeddingModelMismatch
from rag.ingest import index_document
from rag.retrieve import retrieve

DSN = os.environ.get("BEACON_TEST_PG_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="BEACON_TEST_PG_DSN not set")

SCHEMA_SQL = Path(__file__).resolve().parent.parent / "rag" / "schema.sql"
PUBLISHED = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)
WINDOW = {"since": PUBLISHED - timedelta(days=1), "as_of": PUBLISHED + timedelta(days=1)}


def unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


Q = unit(np.eye(DIM)[0])


@pytest.fixture
def conn(monkeypatch):
    monkeypatch.delenv("BEACON_EMBED_MODEL", raising=False)
    monkeypatch.setattr(store, "embed_query", lambda text: Q)
    schema = f"test_{uuid.uuid4().hex[:8]}"

    with psycopg.connect(DSN, autocommit=True) as setup:
        setup.execute("CREATE EXTENSION IF NOT EXISTS vector")  # in public, before search_path moves
        setup.execute(f"CREATE SCHEMA {schema}")
        setup.execute(f"SET search_path = {schema}, public")
        setup.execute(SCHEMA_SQL.read_text())

    c = store.connect(DSN) # pickup database settings
    c.execute(f"SET search_path = {schema}, public")
    yield c
    c.execute(f"DROP SCHEMA {schema} CASCADE")
    c.close()


def insert(conn, rows, model=DEFAULT_MODEL):
    """rows: (ticker, vector, doc_id) news chunks."""
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO rag_chunks (source, doc_id, ticker, published_at, chunk_no, text, embedding, embed_model) "
            "VALUES ('news', %s, %s, %s, 0, %s, %s, %s)",
            [(doc_id, ticker, PUBLISHED, f"{ticker} {doc_id}", vec, model) for ticker, vec, doc_id in rows])


def test_ticker_filter(conn):
    insert(conn, [("AAPL", unit(Q + 0.5 * np.eye(DIM)[1]), "a1"),
                  ("MSFT", Q, "m1")]) 

    rows = store.search(conn, "q", "AAPL", "news", k=4, **WINDOW)

    assert [r["ticker"] for r in rows] == ["AAPL"]


def test_filter_index_scan(conn):
    """Broken looks like: HNSW hands back its ef_search (40) nearest rows, all for another ticker,
    the WHERE clause removes them, and the filtered query returns fewer than k rows."""
    rng = np.random.default_rng(0)
    insert(conn, [("OTHER", unit(Q + 0.05 * rng.normal(size=DIM)), f"o{i}") for i in range(300)]
           + [("TGT", unit(rng.normal(size=DIM)), f"t{i}") for i in range(6)])

    # Force the HNSW plan
    for setting in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
        conn.execute(f"SET {setting} = off")
    plan = conn.execute("EXPLAIN " + store.SEARCH_SQL, {"q": Q, "ticker": "TGT", "source": "news", "k": 4, **WINDOW})
    assert "rag_chunks_embedding_hnsw" in str(plan.fetchall())

    assert len(store.search(conn, "q", "TGT", "news", k=4, **WINDOW)) == 4

    conn.execute("SET hnsw.iterative_scan = off") # force the filter to be applied after the index scan
    assert len(store.search(conn, "q", "TGT", "news", k=4, **WINDOW)) < 4


def test_model_mismatch(conn, monkeypatch):
    insert(conn, [("AAPL", Q, "a1")])
    monkeypatch.setenv("BEACON_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")  # also 384-dim
    monkeypatch.setattr(store, "embed_query", lambda text: pytest.fail("query embedded before the check"))

    with pytest.raises(EmbeddingModelMismatch, match="all-MiniLM-L6-v2"):
        store.search(conn, "q", "AAPL", "news", k=4, **WINDOW)

def test_reindexing_updated_article(conn, monkeypatch):
    """Should replace old article leaving no tails"""
    monkeypatch.setattr(embed, "token_counts", lambda texts, special_tokens=True: [len(t.split()) for t in texts])
    monkeypatch.setattr(embed, "embed_documents", lambda texts: [Q] * len(texts))
    original = " ".join(f"Sentence {i} about the recall." for i in range(400)) 
    update = "Correction: the recall covers one model."

    for body in (original, update):
        index_document(conn, source="news", doc_id="n1", tickers=["TSLA", "AAPL"], published_at=PUBLISHED,
                       url=None, title="Recall", sections={None: body})

    rows = conn.execute("SELECT ticker, chunk_no, text FROM rag_chunks ORDER BY ticker").fetchall()
    assert [(r["ticker"], r["chunk_no"]) for r in rows] == [("AAPL", 0), ("TSLA", 0)]
    assert all(r["text"] == "Recall\n" + update for r in rows)

def test_point_in_time(conn):
    """Make sure only articles published before as_of are used to explain query"""
    insert(conn, [("TSLA", Q, "seen")])
    hour = timedelta(hours=1)

    def ids(as_of):
        return [r["doc_id"] for r in retrieve(conn, "why did TSLA move", "TSLA", "news", as_of, days=3)]

    assert ids(PUBLISHED + hour) == ["seen"]
    assert ids(PUBLISHED - hour) == []
    assert ids(PUBLISHED + timedelta(days=4)) == []  # older than the window