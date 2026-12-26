"""
picks up input from news.raw + sentiment.scored, saves them as rag_chunks using index_document
inside rag/

news.raw          Alpaca articles (producers/news)
                  
sentiment.scored  FinBERT-scored posts of at least MIN_POST_CHARS with the FinBERT label stored
                  as metadata

Error handling:
- replace_document stops crashes from re-delivering the batch of news and sentimen
- Malformed messages are skipped
"""

import json
import os
import sys
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

from dotenv import load_dotenv
from kafka import KafkaConsumer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root for rag/
from rag import embed, store  # noqa: E402
from rag.ingest import index_document  # noqa: E402

load_dotenv()

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
CONSUMER_GROUP = "rag-embedder"
MIN_POST_CHARS = 80 


class _TextOnly(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextOnly()
    parser.feed(html)
    return " ".join(" ".join(parser.parts).split())


def index_article(conn, article: dict) -> int:
    # body is summary + content
    body = "\n".join(p for p in (article.get("summary"), html_to_text(article.get("content") or "")) if p)
    return index_document(conn, source="news", doc_id=str(article["id"]), tickers=article["tickers"],
                          published_at=datetime.fromisoformat(article["created_at"]), url=article.get("url"),
                          title=article["headline"], sections={None: body or article["headline"]})


def index_post(conn, post: dict) -> int:
    text = (post.get("text") or "").strip()
    if len(text) < MIN_POST_CHARS:
        return 0
    url = f"https://stocktwits.com/message/{post['post_id']}" if post["source"] == "stocktwits" else None
    return index_document(conn, source="post", doc_id=str(post["post_id"]), tickers=[post["ticker"]],
                          published_at=datetime.fromisoformat(post["timestamp"]), url=url,
                          title=f"{post['source']} post", sections={None: text},
                          finbert_label=post["finbert_label"])


HANDLERS = {"news.raw": index_article, "sentiment.scored": index_post}


def run():
    conn = store.connect()
    store.assert_single_model(conn)
    embed.load(embed.configured_model())  # download/load before the first message, not during it

    consumer = KafkaConsumer(
        *HANDLERS,
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        group_id=CONSUMER_GROUP,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        auto_offset_reset="earliest",
        enable_auto_commit=False,
    )
    print(f"Starting rag_embedder, subscribed to: {list(HANDLERS)}")

    while True:
        records = consumer.poll(timeout_ms=5000)
        for messages in records.values():
            for msg in messages:
                try:
                    n = HANDLERS[msg.topic](conn, msg.value)
                except (KeyError, TypeError, ValueError) as e:
                    print(f"[SKIP] {msg.topic} offset {msg.offset}: malformed ({type(e).__name__}: {e})")
                    continue
                if n:
                    tickers = msg.value.get("tickers") or [msg.value.get("ticker")]
                    print(f"[EMBEDDED] {msg.topic} {tickers}: {n} chunk(s)")
        if records:
            consumer.commit()


if __name__ == "__main__":
    run()