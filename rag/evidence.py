"""
Functions for assigning evidence to and checking the LLM completions 

Functions:
- header()             pipeline facts such as signal, model edge, backtest results, drawdown, etc
- pipeline_evidence()  the same pipeline facts in words so the LLM can cite them
- check_citations()    drops sentences whose citations are missing or invalid
- directives()         finds verdict language w regex
- grounded_in()        the footer that lists what the note cited
"""

import re
from datetime import datetime

from rag.retrieve import MARKET_TZ

DISCLAIMER = ("Beacon synthesizes public data and model signals for research purposes only. "
              "Nothing here constitutes financial advice.")
MAX_BARS = 5  

SOURCE_NAMES = {"pipeline": ("pipeline fact", "pipeline facts"), "filing": ("filing excerpt", "filing excerpts"),
                "news": ("news excerpt", "news excerpts"), "post": ("social post", "social posts")}

# Flagged terms and directives that might constitute advice
_TRADE = r"(?:buy|sell|hold|short|trim|exit|avoid|accumulate|invest)" 
_TRADING = r"(?:buying|selling|holding|shorting|trimming|exiting|avoiding|accumulating|investing)"
DIRECTIVE = re.compile("|".join([
    r"\byou (?:should|must|ought to|need to|may want to|might want to)\b",
    r"\b(?:I|we|Beacon) (?:would )?(?:recommends?|suggests?|advises?)\b",
    rf"\b(?:should|must) (?:\w+ )?{_TRADE}\b",
    rf"\b(?:consider|recommend) {_TRADING}\b",
    rf"\b{_TRADE} (?:now|immediately|the dip)\b",
    rf"\btime to {_TRADE}\b",
    r"\b(?:take|lock in) (?:your |some )?profits?\b",
    r"\bis an? (?:\w+ )?(?:buy|sell|hold)\b",
    r"\b(?:definitely|clearly|certainly) an? (?:\w+ )?(?:buy|sell|hold)\b",
    r"\byour (?:\w+ )?(?:shares|stock|position|holdings|portfolio)\b",
]), re.IGNORECASE)


def when(ts: datetime | str, fmt: str = "%Y-%m-%d %H:%M ET") -> str:
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts)
    return ts.astimezone(MARKET_TZ).strftime(fmt)


def strength(bar: dict) -> float:
    return max(abs(bar["volume_z"] or 0), abs(bar["move_z"] or 0))


def header(facts: dict) -> list[dict]:
    """Lines of {label, text, values} that come from the pipeline API"""
    lines = []

    # model signal
    if s := facts["signal"]:
        if s["signal"] == "no_model_edge":
            text = "No per-stock edge: the current champion is the always-up baseline"
            values = {"signal": s["signal"]}
        else:
            text = (f"{s['signal'].replace('_', ' ').capitalize()}: {s['probability']:.1%} probability of a positive "
                    f"5-day return, base rate {s['base_rate']:.1%}")
            values = {k: s[k] for k in ("signal", "probability", "base_rate")}
        lines.append({"label": "Model signal", "values": values,
                      "text": f"{text} (model v{s['model_version']}, session {s['trade_date']})"})

    # model metadata
    if m := facts["model"]:
        lines.append({"label": "Model", "text": f"v{m['version']} ({m['kind']}), trained {when(m['trained_at'])}",
                      "values": {k: m[k] for k in ("version", "kind", "has_edge", "trained_at")}})

    # Backtest result
    if b := facts["backtest"]:
        s, bh = b["strategy"], b["buy_and_hold"]
        win = "n/a" if s["win_rate"] is None else f"{s['win_rate']:.1%}"
        lines.append({"label": "Backtest", "values": {
            "win_rate": s["win_rate"], "max_drawdown": s["max_drawdown"],
            "buy_and_hold_max_drawdown": bh["max_drawdown"]},
            "text": f"Win rate {win}, max drawdown {s['max_drawdown']:.1%} (buy-and-hold "
                    f"{bh['max_drawdown']:.1%}), {b['start_date']} to {b['end_date']}"})

    # unusual bars
    bars = sorted(facts["unusual"], key=strength, reverse=True)
    for bar in bars[:MAX_BARS]:
        z = ", ".join(f"{name} z {bar[key]:+.1f}" for name, key in (("volume", "volume_z"), ("move", "move_z"))
                      if bar[key] is not None)
        lines.append({"label": "Unusual activity", "text": f"{when(bar['window_start'])}: {z}",
                      "values": {k: bar[k] for k in ("window_start", "volume_z", "move_z", "reasons")}})
    if len(bars) > MAX_BARS:
        lines.append({"label": "Unusual activity", "text": f"{len(bars) - MAX_BARS} weaker flagged bars not listed",
                      "values": {"flagged_bars": len(bars)}})

    # Sentiment
    if s := facts["sentiment"]:
        ratio = "" if s["bullish_ratio"] is None else f", {s['bullish_ratio']:.0%} bullish of non-neutral"
        lines.append({"label": "Social sentiment",
                      "text": f"{s['mention_count_24h']:,} mentions in 24h{ratio} (at {when(s['computed_at'])})",
                      "values": {k: s[k] for k in ("mention_count_24h", "bullish_ratio", "computed_at")}})
    return lines


def pipeline_evidence(facts: dict) -> list[dict]:
    """Arrange and interpret the raw data in header from the API into digestible sentences"""
    items = []

    def add(title, published_at, text):
        items.append({"source": "pipeline", "doc_id": title, "title": title, "url": None,
                      "published_at": published_at, "text": text})

    if bars := facts["unusual"]:
        described = []
        for bar in sorted(bars, key=strength, reverse=True)[:MAX_BARS]:
            parts = []
            if "move" in bar["reasons"]:
                parts.append("sharp price rise" if bar["move_z"] > 0 else "sharp price drop")
            if "volume" in bar["reasons"]:
                parts.append("unusually high volume")
            described.append(f"{when(bar['window_start'])} ({' with '.join(parts)})")
        add("Beacon unusual activity flags", max(b["window_start"] for b in bars),
            "One-minute bars flagged as unusual: " + "; ".join(described))

    if s := facts["signal"]:
        add("Beacon model signal", s["scored_at"], {
            "no_model_edge": "The current model is a baseline with no per-stock edge, so it says nothing about this stock.",
            "above_base_rate": "The model puts the chance of a positive 5-day return above its usual base rate.",
            "below_base_rate": "The model puts the chance of a positive 5-day return below its usual base rate.",
        }[s["signal"]])

    if b := facts["backtest"]:
        side = "beat" if b["strategy"]["total_return"] > b["buy_and_hold"]["total_return"] else "did not beat"
        add("Beacon backtest", b["computed_at"],
            f"In a historical backtest the model's strategy {side} buying and holding this symbol on total return.")

    if (s := facts["sentiment"]) and s["bullish_ratio"] is not None:
        lean = "bullish" if s["bullish_ratio"] > 0.5 else "bearish" if s["bullish_ratio"] < 0.5 else "evenly split"
        add("Beacon social sentiment", s["computed_at"], f"Social posts over the prior 24 hours lean {lean}.")
    return items


def number(items: list[dict]) -> list[dict]:
        return [{**item, "id": f"E{n}"} for n, item in enumerate(items, start=1)]


def check_citations(sentences: list[dict], evidence: list[dict]) -> tuple[list[dict], int]:
    """return a tuple of the amount of sentences that pass, how many were removed.
    Helps prevent hallucinations."""
    known = {e["id"] for e in evidence}
    kept = []
    for s in sentences:
        cited = list(dict.fromkeys(re.findall(r"\bE\d+\b", " ".join(s["citations"]))))
        inline = re.findall(r"[\[【](E\d+)[\]】]", s["text"])
        cited += [c for c in inline if c not in cited]
        text = re.sub(r"\s*[\[【]E\d+(?:\s*,\s*E\d+)*[\]】]", "", s["text"]).strip()
        if text and cited and set(cited) <= known:
            kept.append({"text": text, "citations": cited})
    return kept, len(sentences) - len(kept)


def directives(sentences: list[dict]) -> list[dict]:
    """Return sentences that tell the reader what to do"""
    return [s for s in sentences if DIRECTIVE.search(s["text"])]


def cited_items(sentences: list[dict], evidence: list[dict]) -> list[dict]:
    """Collect the citation IDs and return the headline, link and date of what the note cited"""
    cited = {c for s in sentences for c in s["citations"]}
    return [{**{k: e[k] for k in ("id", "source", "title", "url")}, "published_at": when(e["published_at"])}
            for e in evidence if e["id"] in cited]


def grounded_in(citations: list[dict]) -> str:
    counts = [(names, sum(c["source"] == source for c in citations)) for source, names in SOURCE_NAMES.items()]
    return "Grounded in: " + (" · ".join(f"{n} {names[n != 1]}" for names, n in counts if n) or "no sources")