"""
Turns Alpaca news articles to JSON dropping images and publishes as a Kafka news.raw topic 

"""

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from alpaca.data.historical.news import NewsClient
from alpaca.data.live.news import NewsDataStream
from alpaca.data.requests import NewsRequest
from dotenv import load_dotenv
from kafka import KafkaProducer

load_dotenv()

ALPACA_API_KEY = os.getenv("ALPACA_API_KEY")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC = "news.raw"
BACKFILL_WINDOW = timedelta(days=30)  # one REST query per window keeps memory bounded

sys.path.append(str(Path(__file__).resolve().parents[2] / "config"))
from universe import load_universe  # noqa: E402

NEWS_SYMBOL_TO_TICKER = {row["alpaca_symbol"].replace("/", ""): row["ticker"] for row in load_universe(live=True)}

producer = KafkaProducer(
    bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
)


def publish(article) -> dict:
    payload = article.model_dump(mode="json", exclude={"images"})
    payload["tickers"] = sorted({NEWS_SYMBOL_TO_TICKER[s] for s in article.symbols if s in NEWS_SYMBOL_TO_TICKER})
    if payload["tickers"]:
        producer.send(TOPIC, value=payload)
    return payload


def stream():
    async def on_news(article):
        payload = publish(article)
        print(f"[NEWS] {payload['tickers']} <- {article.id} {article.headline[:80]}")

    ws = NewsDataStream(ALPACA_API_KEY, ALPACA_SECRET_KEY)
    ws.subscribe_news(on_news, *NEWS_SYMBOL_TO_TICKER)
    print(f"Starting news stream for: {list(NEWS_SYMBOL_TO_TICKER)}")
    ws.run()


def backfill(days: int):
    client = NewsClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    total = 0
    while start < end:
        stop = min(start + BACKFILL_WINDOW, end)
        request = NewsRequest(symbols=",".join(NEWS_SYMBOL_TO_TICKER), start=start, end=stop,
                              include_content=True, sort="asc")
        articles = client.get_news(request).data.get("news", [])
        for article in articles:
            publish(article)
        producer.flush()
        total += len(articles)
        print(f"[BACKFILL] {start.date()} to {stop.date()}: {len(articles)} articles")
        start = stop
    print(f"[BACKFILL] done: {total} articles published to {TOPIC}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backfill", type=int, metavar="DAYS", help="publish REST history for the last DAYS days")
    args = parser.parse_args()
    if args.backfill:
        backfill(args.backfill)
    else:
        stream()