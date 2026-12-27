"""
Shared embedding module that turns text into vectors used by 
every ingest path (filings, news, posts) and query path

Model: BAAI/bge-small-en-v1.5 on CPU 
Set by BEACON_EMBED_MODEL
Configured_model() stored in rag_chunks.embed_model
"""

import os
from functools import lru_cache

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DIM = 384 # model uses 384 dimension embedding vectors

# instruction for short retrieval queries
QUERY_PROMPTS = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: "}


class EmbeddingModelMismatch(RuntimeError):
    """The configured model cannot be compared with the vectors it would be searched against."""

def configured_model() -> str:
    return os.environ.get("BEACON_EMBED_MODEL", DEFAULT_MODEL)

@lru_cache(maxsize=None)
def load(name: str):
    from sentence_transformers import SentenceTransformer  # heavy, only imported where vectors are made

    model = SentenceTransformer(name, device="cpu")
    dim = model.get_sentence_embedding_dimension()
    if dim != DIM:
        raise EmbeddingModelMismatch(f"{name} produces {dim}-dim vectors; rag_chunks.embedding is vector({DIM})")
    return model


def token_counts(texts: list[str], special_tokens: bool = True) -> list[int]:
    """Tokens the model sees per text"""
    tokenizer = load(configured_model()).tokenizer
    return [len(ids) for ids in tokenizer(texts, add_special_tokens=special_tokens)["input_ids"]]


def embed_documents(texts: list[str]) -> np.ndarray:
    """
    Embed chunks for storage
    Check that no text exceeds max window
    returns (n, 384) float32 chunks
    """
    model = load(configured_model())
    too_long = [(i, n) for i, n in enumerate(token_counts(texts)) if n > model.max_seq_length]
    if too_long:
        raise ValueError(f"texts longer than {model.max_seq_length} tokens (index, tokens): {too_long}")
    return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def embed_query(text: str) -> np.ndarray:
    """(384,) float32 for a search question."""
    name = configured_model()
    return load(name).encode(text, prompt=QUERY_PROMPTS.get(name), normalize_embeddings=True,
                             convert_to_numpy=True)