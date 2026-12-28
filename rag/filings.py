"""
SEC filings to rag_chunks. Run by the filings_ingest DAG w  python -m rag.filings

Sections, not whole documents:
    8-K   each reported item except 9.01 exhibit list and exhibit 99.1 earnings releases
    10-Q  Part I Item 2 (MD&A) and Part II Item 1A (Risk Factors)
    10-K  Item 7 (MD&A) and Item 1A (Risk Factors)

Section extraction is powered by edgartools. 

Confidence:
- Sections below MIN_CONFIDENCE (how confident edgartools 
is that it located and extracted the section correctl) are skipped

Backfilling:
re-running this script
Each run lists the last LOOKBACK_DAYS of filings per ticker and ingests any 
accession not already in rag_chunks
"""

import os
import sys
from datetime import date, timedelta

from config.universe import load_universe
from rag import store
from rag.ingest import index_document

FORMS = ["8-K", "10-Q", "10-K"]
SECTIONS = {
    "10-Q": {"Part I, Item 2": "Item 2 MD&A", "Part II, Item 1A": "Item 1A Risk Factors"},
    "10-K": {"Item 7": "Item 7 MD&A", "Item 1A": "Item 1A Risk Factors"},
}
EXHIBIT = "EX-99.1"
LOOKBACK_DAYS = 730
MIN_CONFIDENCE = 0.8


def extract_sections(report, form: str) -> dict[str, str]:
    """{section label: text} from a parsed TenQ, TenK or CurrentReport."""
    from edgar.exceptions import LowConfidenceSectionError, SectionNotFoundError

    if form == "8-K":
        wanted = {item: item for item in report.items if item != "Item 9.01"}
    else:
        wanted = SECTIONS[form]

    sections = {}
    for key, label in wanted.items():
        try:
            section = report.section(key, strict=form != "8-K", min_confidence=MIN_CONFIDENCE)
        except SectionNotFoundError:
            continue
        except LowConfidenceSectionError as e:
            print(f"[SKIP] {form} {key}: {e}")
            continue
        text = section.text().strip() if section else ""
        if text:
            sections[label] = text
    return sections


def ingest_filing(conn, ticker: str, filing) -> int:
    sections = extract_sections(filing.obj(), filing.form)
    if filing.form == "8-K":
        for exhibit in filing.exhibits:
            if (exhibit.document_type or "").upper() in (EXHIBIT, "EX-99.01"):
                text = (exhibit.text() or "").strip()
                if text:
                    sections[EXHIBIT] = text
                break

    period = filing.period_of_report
    title = f"{filing.company} {filing.form} " + (f"for period {period}" if period else f"filed {filing.filing_date}")
    return index_document(conn, source="filing", doc_id=filing.accession_no, tickers=[ticker],
                          published_at=filing.accepted_at, url=filing.filing_url, title=title,
                          form=filing.form, sections=sections)


def run() -> int:
    from edgar import Company

    if not os.environ.get("EDGAR_IDENTITY", "").strip():
        raise RuntimeError("EDGAR_IDENTITY is not set: SEC rejects requests without a contact User-Agent")

    conn = store.connect()
    store.assert_single_model(conn)
    since = (date.today() - timedelta(days=LOOKBACK_DAYS)).isoformat()
    failures = 0

    for row in load_universe(asset_class="equity", live=True):
        ticker, cik = row["ticker"], row["cik"]
        if not cik:
            print(f"[FILINGS] {ticker}: no CIK in tickers.csv, skipped")
            continue
        done = store.indexed_doc_ids(conn, "filing", ticker)
        filings = Company(int(cik)).get_filings(form=FORMS, filing_date=f"{since}:", amendments=False)
        new = [f for f in filings if f.accession_no not in done]
        print(f"[FILINGS] {ticker}: {len(new)} new of {len(filings)} since {since}")

        for filing in new:
            try:
                n = ingest_filing(conn, ticker, filing)
            except Exception as e:  # one bad filing must not stop the rest;
                failures += 1
                print(f"[ERROR] {ticker} {filing.form} {filing.accession_no}: {type(e).__name__}: {e}")
                continue
            print(f"[FILINGS] {ticker} {filing.form} {filing.accession_no}: {n} chunks")

    print(f"[FILINGS] done, {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(run())