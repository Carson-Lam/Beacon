"""
Tests that extract_sections cuts the right sections out of a 10-Q by running on a saved 10-Q
(Runs offline w edgartools)
"""

import re
from pathlib import Path

import pytest

from rag.filings import extract_sections
from rag.ingest import chunk_text

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "filings" / "aapl_10q.htm"


class FixtureFiling:
    """The two things edgartools' TenQ reads from a Filing."""
    form = "10-Q"
    accession_number = accession_no = "fixture"

    def html(self):
        return FIXTURE.read_text(encoding="utf-8")


def heading(item):
    return re.compile(rf"^\s*item\s+{item}\b", re.IGNORECASE | re.MULTILINE)


@pytest.fixture(scope="module")
def sections():
    from edgar.company_reports import TenQ
    return extract_sections(TenQ(FixtureFiling()), "10-Q")


def test_start_and_stops_item_3(sections):
    "MD&A cut correctly"
    mdna = sections["Item 2 MD&A"]

    assert heading("2").match(mdna)
    assert not heading("3").search(mdna)
    assert "Commission File Number" not in mdna and "SECURITIES AND EXCHANGE COMMISSION" not in mdna
    # test that the extraction didn't get the cover page boilerplate


def test_risk_factors_stop(sections):
    "risk factors cut correctly"
    if "Item 1A Risk Factors" not in sections:
        pytest.skip("this 10-Q has no Part II Item 1A")
    risk = sections["Item 1A Risk Factors"]

    assert heading("1A").match(risk)
    assert not heading("2").search(risk)


def test_no_chunk_two_sections(sections):
    "chunks faithful to sections"
    norm = " ".join
    for label, text in sections.items():
        flat = norm(text.split())
        for chunk in chunk_text(text, count_tokens=lambda ts: [len(t.split()) for t in ts], max_tokens=300):
            assert norm(chunk.split()) in flat, f"{label} chunk is not contiguous text of that section"