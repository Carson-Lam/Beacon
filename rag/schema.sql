-- Document storage for filings, news, posts, etc
-- Applied by the beacon-db-init service 

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_chunks (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source        text        NOT NULL CHECK (source IN ('filing', 'news', 'post')),
    doc_id        text        NOT NULL, 
    ticker        text        NOT NULL,
    published_at  timestamptz NOT NULL,  -- stored as a UTC instant
    url           text,
    title         text,
    form          text,                  -- e.g: 8-K, 10-Q, 10-K; 
    section       text,                  -- e.g. Item 2, Item 1A, EX-99.1;
    chunk_no      int         NOT NULL,
    text          text        NOT NULL,
    embedding     vector(384) NOT NULL,
    embed_model   text        NOT NULL,  
    CONSTRAINT rag_chunks_doc_chunk UNIQUE NULLS NOT DISTINCT (source, doc_id, ticker, section, chunk_no)     -- Upsert key 
);

-- HNSW index for embedding using cosine distance for NN search
ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS finbert_label text; -- ALTER rather than create table so existing db picks it up
CREATE INDEX IF NOT EXISTS rag_chunks_embedding_hnsw
    ON rag_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS rag_chunks_ticker_source_published
    ON rag_chunks (ticker, source, published_at);

-- Database defaults for psql, rag.store, tests clients 
--   hnsw.iterative_scan keeps scanning until k rows

DO $$
BEGIN
    PERFORM '[0]'::vector;  -- loads pgvector so its settings are validated; 
    EXECUTE format('ALTER DATABASE %I SET hnsw.iterative_scan = strict_order', current_database());
    EXECUTE format('ALTER DATABASE %I SET timezone = %L', current_database(), 'UTC');
END $$;