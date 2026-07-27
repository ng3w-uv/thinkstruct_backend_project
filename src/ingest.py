"""Flatten patent_data_small/*.json into one normalized jsonl file.

Each weekly source file is named patents_ipaYYMMDD.json and contains a
list of patent records. This script merges them, dedupes by
doc_number, parses the publication date from the filename, and writes
one JSON object per line to data/processed/patents.jsonl.
"""

import json
import re
from datetime import datetime
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "patent_data_small"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "patents.jsonl"

FILENAME_DATE_RE = re.compile(r"ipa(\d{6})")


def parse_pub_date(filename: str) -> str:
    match = FILENAME_DATE_RE.search(filename)
    if not match:
        raise ValueError(f"could not parse date from filename: {filename}")
    return datetime.strptime(match.group(1), "%y%m%d").date().isoformat()


def load_records():
    seen_doc_numbers = set()
    for path in sorted(RAW_DIR.glob("patents_ipa*.json")):
        pub_date = parse_pub_date(path.name)
        with path.open() as f:
            records = json.load(f)
        for rec in records:
            doc_number = rec["doc_number"]
            if doc_number in seen_doc_numbers:
                continue
            seen_doc_numbers.add(doc_number)
            yield {
                "doc_number": doc_number,
                "title": rec.get("title", ""),
                "source_filename": rec.get("filename", ""),
                "pub_date": pub_date,
                "classification": rec.get("classification", ""),
                "abstract": rec.get("abstract", "") or "",
                "detailed_description": [p for p in rec.get("detailed_description", []) if p and p.strip()],
                "claims": [c for c in rec.get("claims", []) if c and c.strip()],
            }


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with OUT_PATH.open("w") as out:
        for rec in load_records():
            out.write(json.dumps(rec) + "\n")
            count += 1
    print(f"wrote {count} records to {OUT_PATH}")


if __name__ == "__main__":
    main()
