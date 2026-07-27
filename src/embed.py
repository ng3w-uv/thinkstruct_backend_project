"""Embed data/processed/chunks.jsonl and persist to a local Chroma store.

Uses a local sentence-transformers model (no API calls, no network at
query time). Upserts by chunk id, so re-running after new data is
appended is safe and idempotent.
"""

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "chunks.jsonl"
CHROMA_DIR = Path(__file__).resolve().parent.parent / "data" / "chroma"
COLLECTION_NAME = "patents"
MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 256


def load_chunks():
    with CHUNKS_PATH.open() as f:
        return [json.loads(line) for line in f]


def chunk_metadata(chunk):
    meta = {
        "doc_number": chunk["doc_number"],
        "title": chunk["title"],
        "pub_date": chunk["pub_date"],
        # Chroma's $gte/$lte only accept numeric operands, so an int
        # copy of the date (YYYYMMDD) is stored alongside the ISO
        # string to make date-range filtering possible.
        "pub_date_int": int(chunk["pub_date"].replace("-", "")),
        "classification": chunk["classification"],
        "section": chunk["section"],
    }
    if chunk["section"] == "claims":
        meta["claim_number"] = chunk["claim_number"]
        meta["is_independent"] = chunk["is_independent"]
    if chunk["section"] == "description":
        meta["para_start"] = chunk["para_start"]
        meta["para_end"] = chunk["para_end"]
    return meta


def main():
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks()
    print(f"loaded {len(chunks)} chunks")

    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"embedding_model": MODEL_NAME, "hnsw:space": "cosine"},
    )

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        collection.upsert(
            ids=[c["id"] for c in batch],
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=[chunk_metadata(c) for c in batch],
        )
        print(f"embedded {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}")

    print(f"collection '{COLLECTION_NAME}' now has {collection.count()} vectors at {CHROMA_DIR}")


if __name__ == "__main__":
    main()
