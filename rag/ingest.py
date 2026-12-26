"""
Toolbox with function to split text into chunks and turn them into embeddings

index_document function chunks filings, news, and posts

Chunks:
- up to 400 bge tokens (~50 tokens overlap)
- cut at sentence boundaries 
- starts with a header line (title | section) 
"""

import re
from datetime import datetime

from rag import embed
from rag.store import replace_document

MAX_TOKENS = 400  
OVERLAP_TOKENS = 50

SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")


def doc_token_counts(texts: list[str]) -> list[int]:
    return embed.token_counts(texts, special_tokens=False)


def _fit(units: list[str], sizes: list[int], count_tokens, max_tokens: int) -> list[tuple[str, int]]:
    """Split any unit over max_tokens by words."""
    fitted = []
    for unit, size in zip(units, sizes):
        if size <= max_tokens:
            fitted.append((unit, size))
            continue
        words = unit.split()
        if len(words) == 1:
            continue  # one "word" over the limit is junk (an encoded blob), not prose
        step = max(1, len(words) * max_tokens // (size + 1))
        pieces = [" ".join(words[i:i + step]) for i in range(0, len(words), step)]
        fitted.extend(_fit(pieces, count_tokens(pieces), count_tokens, max_tokens))
    return fitted


def chunk_text(text: str, count_tokens=doc_token_counts, max_tokens: int = MAX_TOKENS,
               overlap: int = OVERLAP_TOKENS) -> list[str]:
    """
    Pack sentences into chunks of at most max_tokens. Chunks have 50 overlap tokens of the previous one
    """
    units = [u.strip() for u in SENTENCE_BREAK.split(text) if u and u.strip()]
    if not units:
        return []
    units = _fit(units, count_tokens(units), count_tokens, max_tokens)

    chunks, current, current_size = [], [], 0
    for unit, size in units:
        if current and current_size + size > max_tokens:
            chunks.append(" ".join(u for u, _ in current))
            tail, tail_size = [], 0
            for prev, prev_size in reversed(current):
                if tail_size + prev_size > overlap:
                    break
                tail.insert(0, (prev, prev_size))
                tail_size += prev_size
            while tail and tail_size + size > max_tokens:
                tail_size -= tail.pop(0)[1]
            current, current_size = tail, tail_size
        current.append((unit, size))
        current_size += size
    chunks.append(" ".join(u for u, _ in current))
    return chunks


def index_document(conn, *, source: str, doc_id: str, tickers: list[str], published_at: datetime,
                   url: str | None, title: str, sections: dict[str | None, str], form: str | None = None,
                   finbert_label: str | None = None) -> int:
    """
    Chunk each section, embed once, and replace the document's rows for each ticker.
    Returns the number of chunks written per ticker.
    """
    pieces = []  # (section, chunk_no, text)
    for section, text in sections.items():
        header = " | ".join(p for p in (title, section) if p)
        pieces += [(section, n, f"{header}\n{body}") for n, body in enumerate(chunk_text(text))]
    if not pieces:
        return 0

    vectors = embed.embed_documents([text for _, _, text in pieces])
    model = embed.configured_model()
    for ticker in tickers:
        rows = [{"source": source, "doc_id": doc_id, "ticker": ticker, "published_at": published_at,
                 "url": url, "title": title, "form": form, "section": section, "chunk_no": n,
                 "text": text, "embedding": vec, "embed_model": model, "finbert_label": finbert_label}
                for (section, n, text), vec in zip(pieces, vectors)]
        replace_document(conn, source, doc_id, ticker, rows)
    return len(pieces)