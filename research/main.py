"""
Beacon research service using FastAPI that enables the MCP or web dashboard to interact
with the python research graph

Streams the graph's progress as Server-Sent Events
- event: step     {"node": "search_news", "label": "Searching news"}   once per finished node
- event: result   the note, header, citations, footer, model id and as_of
- event: error    {"detail": "..."}   in place of result

Pipeline facts come from the api service over HTTP and documents come from rag_chunks.

Consumed by the MCP layer and Research panel
"""

import json
import logging
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from config.universe import load_universe
from rag import embed, store
from rag.embed import EmbeddingModelMismatch
from rag.graph import STEPS, build_graph
from rag.llm import LLMError, load_generator
from rag.retrieve import resolve_as_of, retrieve

log = logging.getLogger("uvicorn.error")


class PipelineError(RuntimeError):
    """The api service failed"""


def api_get(client: httpx.Client, path: str, params: dict) -> dict | None:
    try:
        r = client.get(path, params=params)
        if r.status_code == 404:  # nothing for this symbol
            return None
        r.raise_for_status()
    except httpx.HTTPError as e:
        raise PipelineError(f"Beacon API {path} failed: {type(e).__name__}") from e
    return r.json()


def search(question, ticker, source, as_of, days) -> list[dict]:
    with store.connect() as conn:  # one per search because the searches run in parallel
        return retrieve(conn, question, ticker, source, as_of, days)


@asynccontextmanager
# Loads LLM settings, embedding module, tracked tickers
async def lifespan(app: FastAPI):
    llm = load_generator()  # sets up LLM, function from rag/llm.py
    embed.load(embed.configured_model())
    tracked = [row["ticker"] for row in load_universe(live=True)]
    with httpx.Client(base_url=os.environ.get("BEACON_API_URL", "http://localhost:8000"), timeout=30) as client:
        app.state.graph = build_graph(llm, lambda path, params: api_get(client, path, params), search, tracked)
        log.info("Research service ready: generator %s %s", llm.provider, llm.model)
        yield


app = FastAPI(title="Beacon Research", version="0.5.0", lifespan=lifespan,
              description="Cited research notes over Beacon's pipeline")


class ResearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    symbol: str | None = Field(None, description="Scopes the question to one tracked symbol")
    as_of: str | None = Field(None, description="ISO date (that whole trading day) or datetime. "
                                                "New York time unless it has an offset. Defaults to now")

    @field_validator("as_of")
    @classmethod
    def parseable(cls, value):
        resolve_as_of(value)  # ValueError becomes a 422
        return value


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"

# run this function when a POST arrives at /research
@app.post("/research", tags=["research"])
def research(req: ResearchRequest):
    def events():
        inputs = {"question": req.question, "symbol": req.symbol, "requested_as_of": req.as_of}
        try:
            for update in app.state.graph.stream(inputs, stream_mode="updates"):
                for node, values in update.items():
                    yield sse("step", {"node": node, "label": STEPS[node]})
                    if node == "respond":
                        yield sse("result", values["result"])
        except (LLMError, PipelineError, EmbeddingModelMismatch) as e:
            log.error("research failed: %s", e)
            yield sse("error", {"detail": str(e)})
        except Exception as e:  # the 200 is already sent, so the stream is the only place to report it
            log.exception("research failed")
            yield sse("error", {"detail": f"Internal error: {type(e).__name__}"})

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})