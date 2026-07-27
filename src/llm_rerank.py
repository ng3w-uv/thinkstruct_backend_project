"""Two-phase search: cheap semantic recall, then LLM listwise rerank.

Alternative to rerank.py's cross-encoder second phase. Instead of
scoring each (query, candidate) pair independently (pointwise), this
gives a local Ollama model the whole candidate list at once and asks
it to output the ranked order (listwise) - this is the "simply ask a
language model to output rankings" approach. One inference call per
query rather than one per candidate, but that call has to reason over
every candidate at once, so it's slower per-call and its output has to
be parsed defensively (a local 8B model won't always return clean
JSON).

Requires `ollama serve` running locally (default: http://localhost:11434)
and the model already pulled, e.g.:
    ollama pull llama3.1:8b
"""

import json
import re
import time

import requests

from rerank import recall_candidates

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "llama3.1:8b"
SNIPPET_CHARS = 300

PROMPT_TEMPLATE = """You are an expert patent examiner ranking search candidates by relevance to a query.

Query: "{query}"

Candidates (numbered 0 to {max_index}):
{candidate_list}

Read every candidate's text carefully and judge how well it actually
matches the query's subject matter - do not just return the numbers in
the order given.

Every one of the {num_candidates} numbers (0 through {max_index}) must
appear in your answer exactly once. Return ONLY a JSON array of all
{num_candidates} candidate numbers, ordered from most to least
relevant. Example format: [3, 1, 12, 0, 2, ...]"""


def _build_prompt(query, candidates, final_k):
    lines = []
    for i, c in enumerate(candidates):
        meta = c["metadata"]
        snippet = c["text"][:SNIPPET_CHARS].replace("\n", " ")
        lines.append(f"{i}. [{meta['doc_number']}] {meta['title']}: {snippet}")
    return PROMPT_TEMPLATE.format(
        query=query,
        candidate_list="\n".join(lines),
        final_k=final_k,
        max_index=len(candidates) - 1,
        num_candidates=len(candidates),
    )


def _parse_ranking(response_text, num_candidates):
    """Extract a JSON array of ints from the model's response.

    Falls back to the original (bi-encoder) order for anything the
    model didn't mention, and silently drops out-of-range/garbage
    indices rather than raising - a malformed LLM response should
    degrade to "no reranking happened", not crash the search.
    """
    match = re.search(r"\[[\d,\s]*\]", response_text)
    if not match:
        return list(range(num_candidates)), False

    try:
        indices = json.loads(match.group(0))
    except json.JSONDecodeError:
        return list(range(num_candidates)), False

    seen = set()
    ordered = []
    for idx in indices:
        if isinstance(idx, int) and 0 <= idx < num_candidates and idx not in seen:
            ordered.append(idx)
            seen.add(idx)
    for idx in range(num_candidates):
        if idx not in seen:
            ordered.append(idx)
    return ordered, True


def search_two_phase_llm(query, recall_k=350, final_k=30, section=None, classification_prefix=None,
                          year_from=None, year_to=None, model=DEFAULT_MODEL, candidate_pool=30):
    """Return up to final_k patents, reranked by a local LLM's listwise judgment.

    candidate_pool caps how many phase-1 survivors are actually shown
    to the LLM: unlike the cross-encoder (cheap per pair), a single
    LLM call scales in prompt size with candidate count, so only the
    top `candidate_pool` bi-encoder hits are sent, not all ~100.

    30 is an empirically-found ceiling, not an arbitrary default: with
    llama3.1:8b, listwise ranking is reliable up to ~30 candidates in
    one call, but tested at candidate_pool=40 it twice failed to rank
    the objectively best (highest bi-encoder score) candidate first -
    a real accuracy/context-length tradeoff for this model size, not a
    parsing bug (see README's LLM-reranking comparison section).
    """
    raw_hits, candidates, phase1_seconds = recall_candidates(
        query, recall_k=recall_k, section=section, classification_prefix=classification_prefix,
        year_from=year_from, year_to=year_to,
    )
    candidates = candidates[:candidate_pool]
    t1 = time.perf_counter()

    prompt = _build_prompt(query, candidates, final_k)
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=120,
    )
    response.raise_for_status()
    content = response.json()["message"]["content"]
    order, parsed_ok = _parse_ranking(content, len(candidates))
    ranked = [candidates[i] for i in order[:final_k]]
    t2 = time.perf_counter()

    return {
        "results": ranked,
        "phase1_candidates": len(raw_hits),
        "phase1_unique_patents": len(candidates),
        "phase1_seconds": phase1_seconds,
        "phase2_seconds": t2 - t1,
        "llm_parsed_ok": parsed_ok,
        "raw_response": content,
    }


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) or "tire tread wear sensor"
    out = search_two_phase_llm(query)
    print(
        f"phase 1: {out['phase1_candidates']} chunks -> "
        f"{out['phase1_unique_patents']} candidates shown to LLM in {out['phase1_seconds']*1000:.0f}ms"
    )
    print(
        f"phase 2 (LLM rerank, parsed_ok={out['llm_parsed_ok']}): "
        f"top {len(out['results'])} in {out['phase2_seconds']*1000:.0f}ms\n"
    )
    for hit in out["results"][:5]:
        meta = hit["metadata"]
        print(f"[bi-encoder={1-hit['distance']:.3f}] {meta['doc_number']} - {meta['title']}")
        print("   " + hit["text"][:200].replace("\n", " "))
        print()
