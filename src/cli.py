"""Interactive REPL for querying the patent chunk store.

Usage:
    python src/cli.py

Commands inside the REPL:
    <query text>              search across all chunks; date phrases like
                               "in 2024", "since 2024", "before 2025", or
                               "from 2024 to 2025" are auto-detected and
                               applied as a filter (unless :year is set manually)
    :k N                      set number of final results (default 8)
    :section abstract|claims|description|all
    :class <prefix>|all       filter by classification prefix, e.g. B60C
    :year YYYY|YYYY:YYYY|all  manually pin a publication-year filter,
                               overriding auto-detection from query text
    :twophase off|cross|llm   two-phase reranking: off (default), a local
                               cross-encoder, or a local Ollama LLM
                               (listwise rerank - requires `ollama serve`
                               and the model pulled, e.g. llama3.1:8b)
    :quit                     exit
"""

from retrieve import search
from rerank import search_two_phase
from llm_rerank import search_two_phase_llm
from query_parse import extract_temporal_filter

HELP = __doc__


def main():
    top_k = 8
    section = None
    classification_prefix = None
    rerank_mode = "off"  # "off" | "cross" | "llm"
    manual_year = None  # None = auto-detect from query text; (year_from, year_to) = pinned

    print("Patent retrieval CLI. Type :help for commands, :quit to exit.\n")

    while True:
        try:
            line = input("query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue
        if line in (":quit", ":q", ":exit"):
            break
        if line == ":help":
            print(HELP)
            continue
        if line.startswith(":k "):
            top_k = int(line.split(maxsplit=1)[1])
            print(f"top_k = {top_k}")
            continue
        if line.startswith(":section "):
            value = line.split(maxsplit=1)[1].strip()
            section = None if value == "all" else value
            print(f"section filter = {section}")
            continue
        if line.startswith(":class "):
            value = line.split(maxsplit=1)[1].strip()
            classification_prefix = None if value == "all" else value
            print(f"classification filter = {classification_prefix}")
            continue
        if line.startswith(":twophase "):
            value = line.split(maxsplit=1)[1].strip().lower()
            if value == "on":
                value = "cross"  # back-compat with the old on/off toggle
            if value not in ("off", "cross", "llm"):
                print("usage: :twophase off|cross|llm")
                continue
            rerank_mode = value
            print(f"two-phase reranking = {rerank_mode}")
            continue
        if line.startswith(":year "):
            value = line.split(maxsplit=1)[1].strip().lower()
            if value == "auto":
                manual_year = None
            elif value == "all":
                manual_year = (None, None)
            elif ":" in value:
                lo, hi = value.split(":", 1)
                manual_year = (int(lo) if lo else None, int(hi) if hi else None)
            else:
                manual_year = (int(value), int(value))
            print(f"year filter = {manual_year if manual_year is not None else 'auto-detect from query text'}")
            continue

        if manual_year is not None:
            query_text, year_from, year_to = line, manual_year[0], manual_year[1]
        else:
            query_text, year_from, year_to = extract_temporal_filter(line)
            if year_from or year_to:
                print(f"(auto-detected year filter {year_from}-{year_to}; searching: \"{query_text}\")")

        if rerank_mode == "cross":
            out = search_two_phase(query_text, final_k=top_k, section=section,
                                    classification_prefix=classification_prefix,
                                    year_from=year_from, year_to=year_to)
            print(
                f"[phase 1: {out['phase1_candidates']} chunks -> {out['phase1_unique_patents']} patents "
                f"in {out['phase1_seconds']*1000:.0f}ms] "
                f"[phase 2 cross-encoder rerank: top {len(out['results'])} in {out['phase2_seconds']*1000:.0f}ms]"
            )
            hits = out["results"]
        elif rerank_mode == "llm":
            try:
                out = search_two_phase_llm(query_text, final_k=top_k, section=section,
                                            classification_prefix=classification_prefix,
                                            year_from=year_from, year_to=year_to)
            except Exception as exc:
                print(f"LLM rerank failed ({exc}); is `ollama serve` running with the model pulled?\n")
                continue
            print(
                f"[phase 1: {out['phase1_candidates']} chunks -> {out['phase1_unique_patents']} patents shown to LLM "
                f"in {out['phase1_seconds']*1000:.0f}ms] "
                f"[phase 2 LLM rerank (parsed_ok={out['llm_parsed_ok']}): "
                f"top {len(out['results'])} in {out['phase2_seconds']*1000:.0f}ms]"
            )
            hits = out["results"]
        else:
            hits = search(query_text, top_k=top_k, section=section, classification_prefix=classification_prefix,
                           year_from=year_from, year_to=year_to)

        if not hits:
            print("no results\n")
            continue

        for hit in hits:
            meta = hit["metadata"]
            bi_score = 1 - hit["distance"]
            if rerank_mode == "cross":
                score_label = f"rerank={hit['rerank_score']:.3f} bi={bi_score:.3f}"
            elif rerank_mode == "llm":
                score_label = f"llm-rank bi={bi_score:.3f}"
            else:
                score_label = f"{bi_score:.3f}"
            location = meta["section"]
            if meta["section"] == "claims":
                location += f" #{meta['claim_number']}"
            print(f"[{score_label}] {meta['doc_number']} - {meta['title']} ({location}, {meta['classification']}, {meta['pub_date']})")
            snippet = hit["text"][:220].replace("\n", " ")
            print(f"   {snippet}...")
        print()


if __name__ == "__main__":
    main()
