"""
Tests the research graph by returning fake LLM responses that break the constraints
in different ways. Fake API, fake document searches, etc. Can be changed.

Cases this test covers:
- Nonexistent citation in footer
- Nonexistent citation in response
- Nonexistent figure from API
- Verdict-language
"""

import json
from datetime import datetime, timedelta, timezone

import pytest

from rag import evidence as ev
from rag import llm as llm_config
from rag.graph import build_graph
from rag.retrieve import resolve_as_of

AS_OF = "2026-12-22"
# Fake bar
BAR = {"window_start": "2026-12-22T15:31:00Z", "close": 410.5, "volume": 91234.0, "volume_z": 6.273,
       "move_z": -4.418, "reasons": "volume,move"}
# Fake API figures
API = {
    "/signals/TSLA": {"symbol": "TSLA", "trade_date": "2026-12-21", "signal": "above_base_rate",
                      "probability": 0.5731, "base_rate": 0.5312, "model_version": 2, "model_kind": "xgb_cal",
                      "scored_at": "2026-12-22T00:30:00Z"},
    "/model": {"version": 2, "kind": "xgb_cal", "has_edge": True, "trained_at": "2026-12-01T00:00:00Z"},
    "/backtest/TSLA": {"strategy": {"win_rate": 0.5274, "max_drawdown": -0.3127, "total_return": 1.2},
                       "buy_and_hold": {"max_drawdown": -0.7363, "total_return": 9.4},
                       "start_date": "2019-01-02", "end_date": "2026-11-30", "computed_at": "2026-12-01T00:00:00+00:00"},
    "/unusual-activity/TSLA": {"bars": [BAR]},
    "/sentiment/TSLA": {"mention_count_24h": 1240, "bullish_ratio": 0.39, "velocity_1h_vs_24h_avg": 1.5,
                        "computed_at": "2026-12-22T20:00:00Z"},
}
# Fake Documents
DOCS = {
    "filing": [{"id": 459, "source": "filing", "title": "Tesla 10-Q", "url": "https://sec.gov/1", "text": "Margins fell.",
                "published_at": datetime(2026, 10, 22, tzinfo=timezone.utc)}],
    "news": [{"id": 5746, "source": "news", "title": "Tesla recall", "url": "https://news/1", "text": "Tesla recalls cars.",
              "published_at": datetime(2026, 12, 22, 15, 20, tzinfo=timezone.utc)}],
    "post": [],
}


def says(*sentences):
    return {"sentences": [{"text": t, "citations": c} for t, c in sentences]}


class StubLLM:
    def __init__(self, *notes, ticker="TSLA", intent="why_moved", as_of=None):
        self.parsed = {"ticker": ticker, "intent": intent, "as_of": as_of}
        self.notes, self.prompts = list(notes), []

    def complete(self, system, user, schema, max_tokens):
        if "ticker" in schema["properties"]:
            return self.parsed, "stub-model-1"
        self.prompts.append(system + user)
        return self.notes.pop(0), "stub-model-1"


def ask(llm, api=API, docs=DOCS, question="why did TSLA move", as_of=AS_OF, symbol=None):
    calls = []

    def get(path, params):
        calls.append((path, params))
        return api.get(path)

    graph = build_graph(llm, get, lambda q, ticker, source, as_of, days: docs[source], ["AAPL", "TSLA"])
    result = graph.invoke({"question": question, "symbol": symbol, "requested_as_of": as_of})["result"]
    json.dumps(result) 
    return result, calls


def test_invalid_citation():
    """4 sentences with 3 having no citation/improper/incomplete citations"""
    result, _ = ask(StubLLM(says(("Tesla recalled cars.", ["E6"]), ("A rival was acquired.", ["E9"]),
                                 ("Everyone knows this.", []), ("Half true.", ["E6", "E9"]))))

    assert result["note"] == "Tesla recalled cars. [E6]"
    assert result["checks"]["removed_uncited"] == 3


def test_footer_cited():
    """Footer properly removes text"""
    result, _ = ask(StubLLM(says(("Tesla recalled cars.", ["E6"]))))

    assert [c["title"] for c in result["citations"]] == ["Tesla recall"]
    assert result["grounded_in"] == "Grounded in: 1 news excerpt"
    assert "text" not in result["citations"][0]  

def test_header_equals_api():
    """Header figures match API pipeline figures"""
    result, _ = ask(StubLLM(says(("Tesla recalled cars.", ["E6"]))))
    values = {line["label"]: line["values"] for line in result["header"]}

    signal, backtest = API["/signals/TSLA"], API["/backtest/TSLA"]["strategy"]
    assert values["Model signal"] == {k: signal[k] for k in ("signal", "probability", "base_rate")}
    assert values["Backtest"]["win_rate"] == backtest["win_rate"]
    assert values["Backtest"]["max_drawdown"] == backtest["max_drawdown"]
    assert values["Unusual activity"]["volume_z"] == BAR["volume_z"]
    assert values["Unusual activity"]["move_z"] == BAR["move_z"]
    assert values["Social sentiment"]["mention_count_24h"] == 1240


def test_llm_pipeline_figures():
    """LLM doesn't see figures, which can cause hallucinations"""
    llm = StubLLM(says(("Tesla recalled cars.", ["E6"])))
    ask(llm)

    for figure in ("6.27", "4.41", "0.57", "57", "0.53", "53", "1240", "1,240", "0.39", "39%"):
        assert figure not in llm.prompts[0]
    assert "sharp price drop with unusually high volume" in llm.prompts[0]


def test_baseline_no_probability():
    """Header accurately shows model result (edge or not)"""
    api = {**API, "/signals/TSLA": {**API["/signals/TSLA"], "signal": "no_model_edge", "probability": None}}
    result, _ = ask(StubLLM(says(("Tesla recalled cars.", ["E6"]))), api=api)
    line = result["header"][0]

    assert "No per-stock edge" in line["text"] and "%" not in line["text"]
    assert line["values"] == {"signal": "no_model_edge"}


def test_past_question_ignores_later():
    """A question about past statistics doesn't reference later results"""
    result, calls = ask(StubLLM(says(("Tesla recalled cars.", ["E6"]))), as_of="2026-11-20")

    assert not {"Model", "Backtest"} & {line["label"] for line in result["header"]}
    sent = [params["as_of"] for path, params in calls if path.startswith(("/signals", "/unusual", "/sentiment"))]
    assert sent == [resolve_as_of("2026-11-20").isoformat()] * 3


def test_no_evidence_skips_synthesis():
    """Test that the graph skips synthesizing a response if there is no evidence"""
    llm = StubLLM()  # no notes: a synthesis call would raise IndexError
    result, _ = ask(llm, api={"/signals/TSLA": API["/signals/TSLA"]}, docs={"filing": [], "news": [], "post": []})

    assert result["status"] == "insufficient_information" and llm.prompts == []
    assert "2026-12-22" in result["note"] and "SEC filings since 2025-11-17" in result["note"]
    assert result["citations"] == []


def test_nothing_survives_verification():
    """Test that the graph doesn't take fake citations"""
    result, _ = ask(StubLLM(says(("A rival was acquired.", ["E9"]))))
    assert result["status"] == "insufficient_information" and "rival" not in result["note"]


def test_verdict_regenerated_once():
    llm = StubLLM(says(("You should sell the stock.", ["E6"])), says(("Tesla recalled cars.", ["E6"])),
                  intent="advisory")
    result, _ = ask(llm, question="should I sell TSLA?")

    assert result["note"] == "Tesla recalled cars. [E6]" and not result["checks"]["advisory_flag"]
    assert "both sides" in llm.prompts[0]
    assert "You should sell the stock." in llm.prompts[1]


def test_repeated_verdict():
    verdict = says(("Tesla recalled cars.", ["E6"]), ("Given this, you should sell.", ["E6"]))
    result, _ = ask(StubLLM(verdict, verdict, intent="advisory"), question="should I sell TSLA?")

    assert result["note"] == "Tesla recalled cars. [E6]"
    assert result["checks"]["advisory_flag"] and result["checks"]["removed_advisory"] == 1


@pytest.mark.parametrize("text", [
    "You should sell.", "I recommend waiting.", "Investors may want to consider selling.", "Buy now.",
    "It is time to take profits.", "Investors should probably avoid the stock.", "The stock is a strong buy."])
def test_directives_caught(text):
    assert ev.directives([{"text": text}])


@pytest.mark.parametrize("text", [
    "Tesla plans to sell its stake.", "The filing says margins should improve.", "Shareholders hold voting rights.",
    "The company will buy back shares.", "Revenue rose while profit fell."])
def test_ordinary_prose_not_flagged(text):
    assert not ev.directives([{"text": text}])


def test_out_of_scope():
    for kwargs in ({"ticker": None, "intent": "out_of_scope"}, {"ticker": "GME", "intent": "why_moved"}):
        result, calls = ask(StubLLM(**kwargs))
        assert result["status"] == "out_of_scope" and "AAPL, TSLA" in result["note"] and calls == []


def test_disclaimer_on_every_response():
    empty = {"filing": [], "news": [], "post": []}
    results = [ask(StubLLM(says(("Tesla recalled cars.", ["E6"]))))[0], ask(StubLLM(), api={}, docs=empty)[0],
               ask(StubLLM(intent="out_of_scope"))[0]]
    assert {r["status"] for r in results} == {"answered", "insufficient_information", "out_of_scope"}
    assert all(r["disclaimer"] == ev.DISCLAIMER for r in results)


def test_new_york_time():
    assert resolve_as_of("2026-12-22").isoformat().startswith("2026-12-23T04:59:59")      # EST
    assert resolve_as_of("2026-07-01").isoformat().startswith("2026-07-02T03:59:59")      # EDT
    assert resolve_as_of("2026-12-22T10:00").isoformat() == "2026-12-22T15:00:00+00:00"
    future = (datetime.now(timezone.utc) + timedelta(days=9)).isoformat()
    assert resolve_as_of(future) <= datetime.now(timezone.utc)


@pytest.fixture
def llm_env(monkeypatch):
    for name, value in {"BEACON_GENERATOR_PROVIDER": "groq", "BEACON_GENERATOR_MODEL": "openai/gpt-oss-120b",
                        "BEACON_JUDGE_PROVIDER": "gemini", "BEACON_JUDGE_MODEL": "gemini-3.8-flash",
                        "GROQ_API_KEY": "k1", "GEMINI_API_KEY": "k2"}.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


@pytest.mark.parametrize("name", ["GROQ_API_KEY", "BEACON_GENERATOR_MODEL", "BEACON_GENERATOR_PROVIDER"])
def test_missing_llm_setting(llm_env, name):
    ""
    assert llm_config.load_generator().model == "openai/gpt-oss-120b"
    llm_env.setenv(name, "")  
    with pytest.raises(llm_config.LLMConfigError, match=name):
        llm_config.load_generator()


def test_judge_another_family(llm_env):
    assert llm_config.load_judge().provider == "gemini"
    llm_env.setenv("BEACON_JUDGE_PROVIDER", "groq")
    llm_env.setenv("BEACON_JUDGE_MODEL", "openai/gpt-oss-20b")
    with pytest.raises(llm_config.LLMConfigError, match="same model family"):
        llm_config.load_judge()

def test_tentative_view():
    view = "The evidence looks closer to a sell than a buy, though deliveries rose."
    advisory = StubLLM(says((view, ["E6"])), intent="advisory")
    result, _ = ask(advisory, question="should I sell TSLA?")
    assert result["note"] == f"{view} [E6]" and "closer to" in advisory.prompts[0]

    moved = StubLLM(says(("Tesla recalled cars.", ["E6"])))
    ask(moved)
    assert "closer to" not in moved.prompts[0]