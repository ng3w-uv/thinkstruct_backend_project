"""Two-phase search: cheap semantic recall, then precise cross-encoder rerank.

Phase 1 (recall): the bi-encoder similarity search in retrieve.py embeds
the query and each chunk independently, so it's fast (one query
embedding + an ANN lookup) but coarse - it can't compare query and
chunk words directly. Used here to pull the top ~350 chunks (empirically
~100 unique patents, since each patent contributes several chunks)
down to a one-per-patent candidate list.

Phase 2 (precision): a cross-encoder feeds the (query, chunk text)
pair through one model together, so it can directly attend across
both texts. Much more accurate than the bi-encoder, but far more
expensive per pair (no ANN index is possible - every candidate needs
its own forward pass), which is exactly why it only runs over the ~100
survivors of phase 1, not the full 17k-chunk corpus.
"""

import time
from pathlib import Path

from sentence_transformers import CrossEncoder

from retrieve import search

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_cross_encoder = None


def _get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
    return _cross_encoder


def _best_chunk_per_patent(hits):
    """Collapse chunk-level hits to one (best-scoring) chunk per doc_number."""
    best = {}
    for hit in hits:
        doc_number = hit["metadata"]["doc_number"]
        if doc_number not in best or hit["distance"] < best[doc_number]["distance"]:
            best[doc_number] = hit
    return list(best.values())


def recall_candidates(query, recall_k=350, section=None, classification_prefix=None,
                       year_from=None, year_to=None):
    """Phase 1 only: shared by every second-phase reranker (cross-encoder, LLM, ...).

    Returns (raw_hits, candidates, phase1_seconds) where candidates is
    one best-scoring chunk per patent.
    """
    t0 = time.perf_counter()
    raw_hits = search(query, top_k=recall_k, section=section, classification_prefix=classification_prefix,
                       year_from=year_from, year_to=year_to)
    candidates = _best_chunk_per_patent(raw_hits)
    t1 = time.perf_counter()
    return raw_hits, candidates, t1 - t0


def search_two_phase(query, recall_k=350, final_k=30, section=None, classification_prefix=None,
                      year_from=None, year_to=None):
    """Return up to final_k patents, reranked by a cross-encoder.

    Returns a dict with the final ranked list plus timing/candidate
    counts for both phases, so callers can report the cost/benefit of
    the second pass.
    """
    raw_hits, candidates, phase1_seconds = recall_candidates(
        query, recall_k=recall_k, section=section, classification_prefix=classification_prefix,
        year_from=year_from, year_to=year_to,
    )
    t1 = time.perf_counter()

    cross_encoder = _get_cross_encoder()
    pairs = [(query, c["text"]) for c in candidates]
    scores = cross_encoder.predict(pairs) if pairs else []
    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)
    ranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)[:final_k]
    t2 = time.perf_counter()

    return {
        "results": ranked,
        "phase1_candidates": len(raw_hits),
        "phase1_unique_patents": len(candidates),
        "phase1_seconds": phase1_seconds,
        "phase2_seconds": t2 - t1,
    }


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) or "tire tread wear sensor"
    out = search_two_phase(query)
    print(
        f"phase 1: {out['phase1_candidates']} chunks -> "
        f"{out['phase1_unique_patents']} unique patents in {out['phase1_seconds']*1000:.0f}ms"
    )
    print(f"phase 2 (rerank): top {len(out['results'])} in {out['phase2_seconds']*1000:.0f}ms\n")
    for hit in out["results"][:5]:
        meta = hit["metadata"]
        print(f"[rerank={hit['rerank_score']:.3f} bi-encoder={1-hit['distance']:.3f}] {meta['doc_number']} - {meta['title']}")
        print("   " + hit["text"][:200].replace("\n", " "))
        print()
