"""Build retrieval chunks from data/processed/patents.jsonl.

Chunking is field-aware rather than fixed-window, since patents have
natural structure and each section behaves differently:

- abstract: short enough to be a single chunk.
- claims: each claim is already an atomic unit of meaning; one chunk
  per claim, tagged with its claim number and whether it's independent
  (doesn't reference another claim).
- detailed_description: paragraphs are often too short/fragmented on
  their own, so they're grouped into ~600-token windows with a
  1-paragraph overlap to avoid splitting a thought across chunks.

Output: data/processed/chunks.jsonl, one chunk per line with metadata
needed for citation (doc_number, title, section, etc).
"""

import json
import re
from pathlib import Path

IN_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "patents.jsonl"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "chunks.jsonl"

# ~4 chars/token; target ~600 tokens per description window.
DESC_WINDOW_CHARS = 2400
DESC_OVERLAP_PARAGRAPHS = 1

DEPENDENT_CLAIM_RE = re.compile(r"according to claim|of claim\s+\d|as (?:claimed|recited) in claim", re.IGNORECASE)


def chunk_claims(rec):
    chunks = []
    for i, claim_text in enumerate(rec["claims"]):
        claim_number = i + 1
        is_independent = not bool(DEPENDENT_CLAIM_RE.search(claim_text))
        chunks.append({
            "id": f"{rec['doc_number']}::claims::{claim_number}",
            "doc_number": rec["doc_number"],
            "title": rec["title"],
            "pub_date": rec["pub_date"],
            "classification": rec["classification"],
            "section": "claims",
            "claim_number": claim_number,
            "is_independent": is_independent,
            "text": claim_text.strip(),
        })
    return chunks


def chunk_description(rec):
    paragraphs = rec["detailed_description"]
    if not paragraphs:
        return []

    chunks = []
    window = []
    window_chars = 0
    start_idx = 0

    def flush(end_idx):
        if not window:
            return
        chunks.append({
            "id": f"{rec['doc_number']}::description::{len(chunks) + 1}",
            "doc_number": rec["doc_number"],
            "title": rec["title"],
            "pub_date": rec["pub_date"],
            "classification": rec["classification"],
            "section": "description",
            "para_start": start_idx,
            "para_end": end_idx,
            "text": "\n\n".join(window),
        })

    for idx, para in enumerate(paragraphs):
        if not window:
            start_idx = idx
        window.append(para)
        window_chars += len(para)
        if window_chars >= DESC_WINDOW_CHARS:
            flush(idx)
            overlap = window[-DESC_OVERLAP_PARAGRAPHS:] if DESC_OVERLAP_PARAGRAPHS else []
            window = list(overlap)
            window_chars = sum(len(p) for p in window)
            start_idx = idx + 1 - len(overlap)

    flush(len(paragraphs) - 1)
    return chunks


def chunk_record(rec):
    chunks = []
    if rec["abstract"].strip():
        chunks.append({
            "id": f"{rec['doc_number']}::abstract::1",
            "doc_number": rec["doc_number"],
            "title": rec["title"],
            "pub_date": rec["pub_date"],
            "classification": rec["classification"],
            "section": "abstract",
            "text": rec["abstract"].strip(),
        })
    chunks.extend(chunk_claims(rec))
    chunks.extend(chunk_description(rec))
    return chunks


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with IN_PATH.open() as f_in, OUT_PATH.open("w") as f_out:
        for line in f_in:
            rec = json.loads(line)
            for chunk in chunk_record(rec):
                f_out.write(json.dumps(chunk) + "\n")
                total += 1
    print(f"wrote {total} chunks to {OUT_PATH}")


if __name__ == "__main__":
    main()
