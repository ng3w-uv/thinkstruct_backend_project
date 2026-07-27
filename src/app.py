"""Streamlit UI for the patent search engine.

Thin visual wrapper around retrieve.py / rerank.py / llm_rerank.py -
no new search logic lives here, just a nicer way to demo the same
pipeline the CLI (cli.py) already exposes.

Usage:
    streamlit run src/app.py
"""

import streamlit as st

from retrieve import search
from rerank import search_two_phase
from llm_rerank import search_two_phase_llm
from query_parse import extract_temporal_filter

st.set_page_config(page_title="Patent Search", layout="wide")
st.title("Patent Claim / Description Search")
st.caption(
    "Semantic search over 640 vehicle-related (B60) USPTO patent applications, "
    "Feb 2024-May 2025. Query text is embedded with a local sentence-transformers "
    "model - nothing leaves this machine."
)

with st.sidebar:
    st.header("Filters")
    top_k = st.slider("Results", 1, 20, 8)
    section = st.selectbox("Section", ["all", "abstract", "claims", "description"])
    section = None if section == "all" else section
    classification_prefix = st.text_input("Classification prefix (e.g. B60C)", "").strip() or None

    st.subheader("Publication year")
    year_mode = st.radio("Year filter", ["auto-detect from query", "manual"], label_visibility="collapsed")
    manual_year_from = manual_year_to = None
    if year_mode == "manual":
        col1, col2 = st.columns(2)
        manual_year_from = col1.number_input("From", min_value=2000, max_value=2100, value=2024)
        manual_year_to = col2.number_input("To", min_value=2000, max_value=2100, value=2025)

    st.subheader("Reranking")
    rerank_mode = st.radio(
        "Two-phase reranking",
        ["off", "cross-encoder (recommended)", "local LLM (Ollama, slower)"],
        label_visibility="collapsed",
    )

query = st.text_input(
    "Search",
    placeholder='e.g. "sidewall insert for a motorcycle tire in 2024"',
    label_visibility="collapsed",
)

if query:
    if year_mode == "manual":
        query_text, year_from, year_to = query, manual_year_from, manual_year_to
    else:
        query_text, year_from, year_to = extract_temporal_filter(query)
        if year_from or year_to:
            st.info(f"Auto-detected year filter **{year_from}-{year_to}** - searching for: \"{query_text}\"")

    with st.spinner("Searching..."):
        if rerank_mode.startswith("cross"):
            out = search_two_phase(query_text, final_k=top_k, section=section,
                                    classification_prefix=classification_prefix,
                                    year_from=year_from, year_to=year_to)
            hits = out["results"]
            st.caption(
                f"Phase 1: {out['phase1_candidates']} chunks -> {out['phase1_unique_patents']} patents "
                f"({out['phase1_seconds']*1000:.0f} ms). Phase 2 cross-encoder rerank: "
                f"{out['phase2_seconds']*1000:.0f} ms."
            )
        elif rerank_mode.startswith("local LLM"):
            try:
                out = search_two_phase_llm(query_text, final_k=top_k, section=section,
                                            classification_prefix=classification_prefix,
                                            year_from=year_from, year_to=year_to)
                hits = out["results"]
                st.caption(
                    f"Phase 1: {out['phase1_candidates']} chunks -> {out['phase1_unique_patents']} patents shown to LLM "
                    f"({out['phase1_seconds']*1000:.0f} ms). Phase 2 LLM rerank "
                    f"(parsed_ok={out['llm_parsed_ok']}): {out['phase2_seconds']*1000:.0f} ms."
                )
            except Exception as exc:
                st.error(f"LLM rerank failed: {exc}. Is `ollama serve` running with the model pulled?")
                hits = []
        else:
            hits = search(query_text, top_k=top_k, section=section, classification_prefix=classification_prefix,
                           year_from=year_from, year_to=year_to)

    if not hits:
        st.warning("No results.")
    else:
        for hit in hits:
            meta = hit["metadata"]
            bi_score = 1 - hit["distance"]
            location = meta["section"]
            if meta["section"] == "claims":
                location += f" #{meta['claim_number']}"

            score_bits = [f"bi-encoder {bi_score:.3f}"]
            if "rerank_score" in hit:
                score_bits.insert(0, f"cross-encoder {hit['rerank_score']:.3f}")

            with st.container(border=True):
                st.markdown(f"**{meta['title']}** &nbsp;·&nbsp; `{meta['doc_number']}`")
                st.caption(
                    f"{location} · {meta['classification']} · {meta['pub_date']} · {' · '.join(score_bits)}"
                )
                st.write(hit["text"][:400] + ("..." if len(hit["text"]) > 400 else ""))
else:
    st.caption("Enter a query above to search.")
