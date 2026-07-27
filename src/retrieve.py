"""Query the Chroma patent chunk store.

Embeds the query with the same local sentence-transformers model used
at index time, runs a similarity search, and returns ranked chunks
with their metadata for citation.
"""

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "chunks.jsonl"
CHROMA_DIR = Path(__file__).resolve().parent.parent / "data" / "chroma"
COLLECTION_NAME = "patents"
MODEL_NAME = "all-MiniLM-L6-v2"

_model = None
_collection = None
_classifications = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_collection(COLLECTION_NAME)
    return _collection


def _get_classifications():
    """All distinct classification codes seen in the corpus, for prefix matching."""
    global _classifications
    if _classifications is None:
        codes = set()
        with CHUNKS_PATH.open() as f:
            for line in f:
                codes.add(json.loads(line)["classification"])
        _classifications = codes
    return _classifications


def search(query, top_k=10, section=None, classification_prefix=None, year_from=None, year_to=None):
    """Return up to top_k chunks ranked by similarity to query.

    section: restrict to "abstract" | "claims" | "description".
    classification_prefix: restrict to classifications starting with
    this string, e.g. "B60C" for tires only.
    year_from / year_to: restrict to patents published in this year
    range (inclusive), e.g. year_from=2024, year_to=2024 for "in 2024".
    Leave either bound as None for an open-ended range.
    """
    model = _get_model()
    collection = _get_collection()

    where = {}
    conditions = []
    if section:
        conditions.append({"section": section})
    if classification_prefix:
        matches = [c for c in _get_classifications() if c.startswith(classification_prefix)]
        conditions.append({"classification": {"$in": matches}})
    if year_from is not None:
        conditions.append({"pub_date_int": {"$gte": year_from * 10000 + 101}})
    if year_to is not None:
        conditions.append({"pub_date_int": {"$lte": year_to * 10000 + 1231}})
    if len(conditions) == 1:
        where = conditions[0]
    elif len(conditions) > 1:
        where = {"$and": conditions}

    query_embedding = model.encode([query], normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where or None,
    )

    hits = []
    for i in range(len(results["ids"][0])):
        hits.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
        })
    return hits


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) or "tire tread wear sensor"
    for hit in search(query, top_k=5):
        meta = hit["metadata"]
        print(f"[{hit['distance']:.3f}] {meta['doc_number']} ({meta['section']}) - {meta['title']}")
        print("   " + hit["text"][:200].replace("\n", " "))
        print()
