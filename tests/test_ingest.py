"""
tests for rag.ingest chunking with word counts standing in for bge tokens
"""

from rag.ingest import chunk_text


def words(texts):
    return [len(t.split()) for t in texts]


SENTENCES = [f"Sentence {i} is about services revenue." for i in range(120)]  # 6 words each


def test_chunks_budget_and_overlap():
    chunks = chunk_text(" ".join(SENTENCES), count_tokens=words, max_tokens=60, overlap=12)

    assert all(len(c.split()) <= 60 for c in chunks)
    assert all(any(s in c for c in chunks) for s in SENTENCES)
    for prev, nxt in zip(chunks, chunks[1:]):
        last_sentence = "Sentence" + prev.rsplit("Sentence", 1)[1]
        assert last_sentence in nxt  # a boundary sentence appears whole in the next chunk


def test_sentence_over_budget_split():
    """Broken looks like: a flattened table becomes one oversized chunk the model silently truncates."""
    table = " ".join(f"cell{i}" for i in range(500))  # no sentence breaks

    chunks = chunk_text(table, count_tokens=words, max_tokens=100, overlap=10)

    assert all(len(c.split()) <= 100 for c in chunks)
    assert {w for c in chunks for w in c.split()} == set(table.split())