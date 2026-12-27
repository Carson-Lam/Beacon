"""
rag.embed guards w stand-in CI model
"""

import numpy as np
import pytest

from rag import embed


class FakeModel:
    max_seq_length = 8

    def tokenizer(self, texts, **kwargs):
        return {"input_ids": [t.split() for t in texts]}

    def encode(self, texts, **kwargs):
        return np.zeros((len(texts), embed.DIM), dtype=np.float32)


def test_documents_rejected(monkeypatch):
    monkeypatch.setattr(embed, "load", lambda name: FakeModel())

    assert embed.embed_documents(["fits in eight tokens"]).shape == (1, embed.DIM)
    with pytest.raises(ValueError, match=r"\(1, 9\)"):
        embed.embed_documents(["short", "word " * 9])