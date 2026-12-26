"""
Fills the cik column of config/tickers.csv from SEC's company_tickers.json.

Run once again when symbols are added 

"""

import csv
import json
import os
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

CSV_PATH = Path(__file__).resolve().with_name("tickers.csv")
URL = "https://www.sec.gov/files/company_tickers.json"


def main():
    load_dotenv()
    request = urllib.request.Request(URL, headers={"User-Agent": os.environ["EDGAR_IDENTITY"]})
    with urllib.request.urlopen(request, timeout=30) as resp:
        sec = json.load(resp)
    by_ticker = {entry["ticker"].upper(): f"{entry['cik_str']:010d}" for entry in sec.values()}

    with open(CSV_PATH, newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = list(reader.fieldnames), list(reader)
    if "cik" not in fields:
        fields.append("cik")

    for row in rows:
        # SEC writes share classes with a dash so we change E.G: BRK.B -> BRK-B
        cik = by_ticker.get(row["ticker"].upper().replace(".", "-"), "") if row["asset_class"] == "equity" else ""
        if row["asset_class"] == "equity" and not cik:
            print(f"no CIK for {row['ticker']}")
        row["cik"] = cik

    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {sum(bool(r['cik']) for r in rows)} CIKs to {CSV_PATH}")


if __name__ == "__main__":
    main()