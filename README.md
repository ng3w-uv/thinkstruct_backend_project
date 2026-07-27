# Patent Claim/Description Search Engine

## (~2 mins Screen Recording feature vid) YouTube Unlisted Video Link: [https://youtu.be/2Xr8edvmqOo]

Take-home submission for the ThinkStruct backend project. A semantic
search engine over vehicle-related USPTO patent applications
(`patent_data_small/`, 640 patents, Feb 2024-May 2025, all classified
under B60 - vehicle wheels/tires), with a cross-encoder reranking
enhancement (primary) and a lightweight Streamlit UI (secondary,
optional - both the terminal CLI and the UI drive the exact same
search/rerank code, see below).

## Problem statement I chose to solve

Patent claim/description search where the query is a **natural
language sentence** (e.g. "tire tread wear sensor", "spoke friction
enhancing structure"), and the output is a ranked list of the specific
**claim or description passage** that matches, each tagged with its
patent's metadata (`doc_number`, `title`, `classification`,
`pub_date`) so a result can be traced back to an exact patent and
section - this is the "map a query to the specific claim/paragraph
that's relevant" version of the task, closer to how a patent agent
would actually use it than a whole-document search would be.

I treated each **patent field differently** rather than treating a
patent as one blob of text, because claims, abstracts, and
descriptions aren't the same kind of text: each claim is a
self-contained legal unit by drafting convention (a dependent claim
like "claim 5, wherein..." only makes sense intact, so it's chunked as
its own atomic unit rather than risking a fixed-size splitter cutting
it mid-sentence), the abstract is short enough to be one chunk
verbatim, and the description - long, paragraph-based prose describing
figures/embodiments - is windowed into ~600-token groups of paragraphs
with a little overlap, since individual paragraphs are often too
fragmentary alone (e.g. "Please refer to FIGS. 1, 2 and 3 first...").

**Missing-field handling:** the data spec says some patents may be
missing fields. In practice, none of the 640 records in
`patent_data_small/` are missing `title`, `doc_number`, `abstract`,
`detailed_description`, or `claims`. The code doesn't hard-exclude
patents that are missing a field, though - `ingest.py` defaults
missing/empty `abstract`/`detailed_description`/`claims` to
empty and filters out blank paragraphs/claims, so a patent with, say,
no claims still gets indexed by its abstract and description rather
than being dropped entirely. A patent missing `doc_number` (the
primary key) would fail loudly (`KeyError`) rather than being silently
skipped, since that's not a case that should be silently swallowed.

## Architecture

```
patent_data_small/*.json          (raw, untouched)
        |
        v
src/ingest.py   -> data/processed/patents.jsonl     (640 normalized records)
        |
        v
src/chunk.py    -> data/processed/chunks.jsonl      (17,309 chunks: abstract/claims/description)
        |
        v
src/embed.py    -> data/chroma/                     (local sentence-transformers embeddings, Chroma vector store)
        |
        v
src/retrieve.py   -> semantic search (top-k, optional section/classification/year filters)
src/query_parse.py -> auto-detects date phrases ("in 2024") in free-text queries
src/rerank.py     -> two-phase search: retrieve.py's top ~350 chunks -> dedupe to ~100
                     unique patents -> cross-encoder rerank -> top 30
src/llm_rerank.py -> alternative second phase: same recall step, reranked instead by a
                     local Ollama LLM (listwise) - see comparison below
src/cli.py        -> interactive terminal interface over all of the above
src/app.py        -> Streamlit UI - same interface over all of the above, just a browser
                     instead of a terminal (see "Optional: Streamlit UI" below)
```

**Embeddings:** local `sentence-transformers/all-MiniLM-L6-v2` - no
API key, no network dependency at query time (only for the one-time
model download).

**Vector store:** Chroma, running embedded/local (no server process).
Chosen over alternatives (Pinecone, Weaviate, FAISS) because there's
no network dependency or account/API key to manage, no server to run
for a corpus this small (17,309 vectors x 384 dims), and it has native
metadata filtering, which the section/classification/year filters
depend on. One config detail worth calling out: the collection is
created with `hnsw:space: cosine` explicitly, since Chroma's default
(squared L2 distance) doesn't land in a clean, easily-thresholded
[0,1] range even with normalized embeddings - and since that setting
is fixed at collection-creation time, catching this after an initial
build meant wiping and rebuilding the store once, rather than being
able to patch it in place.

## Enhancement: two-phase search (cross-encoder reranking)

**Why this one:** plain bi-encoder similarity search embeds the query
and each chunk *independently*, so it's fast enough to run over the
whole corpus but coarse - it can't directly compare query and
document words against each other. A cross-encoder feeds the
`(query, chunk)` pair through one model together, which is
substantially more accurate but too expensive to run over all 17,309
chunks (no ANN index is possible - every candidate needs its own
forward pass). Running it only over the survivors of a first coarse
pass gets both the speed of the bi-encoder and most of the accuracy of
the cross-encoder.

I picked this over the other enhancement options because it directly
extends the retrieval pipeline already built and validated, doesn't
require new external data (unlike "efficiency at scale," which needs a
larger dataset than what was provided), and it's the most directly
relevant enhancement to ThinkStruct's stated focus on claim mapping -
reranking is exactly the step that turns "roughly related patents"
into "these are the ones that actually matter."

**How it works** (`src/rerank.py:search_two_phase`):
1. **Phase 1 (recall):** semantic search over all chunks for the
   top ~350 chunks (empirically resolves to ~100 unique patents,
   matching the spec's "~100 candidates" - see the numbers below).
2. Collapse to one best-scoring chunk per patent (`doc_number`) -
   dedupes near-identical chunks from the same patent so the candidate
   pool is genuinely ~100 *distinct patents*, not 100 chunks that might
   all belong to 20 patents.
3. **Phase 2 (rerank):** score every `(query, chunk)` pair with a
   cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, also fully
   local), sort, return the top 30.

**Before/after, measured** (`:twophase on` in the CLI), query = "tire
tread wear sensor":

| | phase 1 only (bi-encoder) | two-phase (+ cross-encoder rerank) |
|---|---|---|
| top result | `20240408920` SYSTEMS AND METHODS FOR TIRE TREADWEAR SENSING (0.773) | same patent, same top rank (rerank 8.070, clearly separated from #2 at 2.894) |
| results 2-3 | two near-duplicate patents (`20240326519` / `20240326518` - same title, same filing week, almost certainly a continuation/duplicate filing) both ranked highly | duplicate is naturally excluded by the per-patent dedupe in phase 1; results 2-5 are genuinely distinct patents |
| phase 1 latency | ~90ms for 350 chunks | ~90ms (unchanged) |
| phase 2 latency | n/a | ~2.2-2.4s for ~100-110 candidates on CPU |

Cost/benefit: reranking costs roughly 25x the latency of the initial
search for this corpus size, but removes near-duplicate clutter from
the results and produces much better score separation (cross-encoder
scores span roughly 0.5-8, vs. bi-encoder cosine scores clustering
tightly between 0.5-0.8, which makes a similarity *threshold* -
e.g. "only show results above X" - much more meaningful downstream).
At 10^7-patent scale, phase 2's per-candidate cost is the same
regardless of corpus size (it only ever scores the ~100 phase-1
survivors), so the two-phase approach's added latency doesn't grow
with the corpus - only phase 1's ANN lookup does.

## LLM reranking (Ollama) - an alternative second phase, and why it isn't the default

The same "two-phase searching" idea can be implemented with a local
LLM instead of a cross-encoder - the PDF explicitly lists "simply
asking a language model to output rankings" as an example. I
implemented this (`src/llm_rerank.py`) with a local Ollama model
(`llama3.1:8b`, no API key/network at inference time) to compare it
against the cross-encoder rather than assume an LLM is automatically
better.

**How it works:** phase 1 (recall) is identical to the cross-encoder
path (`rerank.py:recall_candidates`, shared code). Phase 2 sends the
whole candidate list to the LLM in a single prompt - each candidate
numbered, with its title and a text snippet - and asks for one JSON
array giving the full ranked order. This is *listwise* (one call
ranks everything at once) rather than *pointwise* (score each
candidate separately, one call per candidate, what the cross-encoder
effectively does) - fewer calls, but the model has to reason about
every candidate simultaneously in one pass.

**What I found, empirically, testing both on the same queries:**

| | cross-encoder | LLM (llama3.1:8b, listwise) |
|---|---|---|
| top-1 accuracy (query: "tire tread wear sensor", "spoke friction enhancing structure") | correct both times | correct once candidate pool was tuned; **wrong initially** - see below |
| candidate pool size it tolerates | scores each pair independently, so it scales to ~100+ candidates without degrading | reliable up to ~30 candidates in one prompt; **at 40 candidates, it twice failed to rank the single best (highest bi-encoder score) candidate anywhere near the top** |
| latency per query | ~2.2-2.5s for ~100-110 candidates | ~5-30s depending on prompt/candidate size, all on CPU |
| output format reliability | N/A (returns floats) | had to iterate on the prompt - a naive prompt at temperature default produced answers that *omitted the best candidate entirely*; at temperature=0 it degenerated into returning candidates in roughly their original order (i.e. not really reasoning at all); an explicit "every number 0..N-1 must appear exactly once, don't just echo the given order" instruction combined with a smaller candidate pool (30) fixed both failure modes |

**Why cross-encoder stays the default** (`:twophase cross`, not `llm`):
it's faster, its accuracy doesn't degrade with candidate pool size
(no shared context window to overload), and it needs no prompt
engineering or external service running. The LLM path is real and
usable (`:twophase llm`), but its accuracy is currently more sensitive
to prompt design and candidate-pool size than a purpose-built
reranker's - worth knowing rather than silently picking the more
"impressive-sounding" of the two.

Setup for the LLM path:
```sh
ollama serve                 # if not already running as a background service
ollama pull llama3.1:8b      # ~4.9GB, one-time
```

## Optional: Streamlit UI ("interfaces and users" enhancement, lightweight)

`src/app.py` is a thin Streamlit wrapper around the exact same
`retrieve.search` / `rerank.search_two_phase` /
`llm_rerank.search_two_phase_llm` / `query_parse.extract_temporal_filter`
functions the CLI calls - no new search logic lives in it. It's a
deliberately scoped-down take on the PDF's "interfaces and users"
enhancement: a real interface beyond the terminal, but without session
history or the multi-user/concurrency-simulation part of that bullet,
since the two-phase reranking enhancement above is the more
technically substantial pick for this submission's remaining time
budget.

The sidebar exposes every CLI flag as a widget: result count, section,
classification prefix, publication-year filter (auto-detect from the
query text, same as the CLI, or a manual override), and a reranking
mode selector (off / cross-encoder / local LLM). Results render as
cards with title, `doc_number`, section, classification, date, and
score(s).

Run it with `streamlit run src/app.py` (see below) - it opens at
`http://localhost:8501`. Verified in an actual browser (via Playwright,
since this sandbox has no GUI browser installed): query auto-detection,
plain search, and cross-encoder reranking all render correctly with no
exceptions; screenshots confirmed the sidebar, result cards, and phase
timings all display as intended.

## How to run

Requires Python 3.10-3.12 (system Python 3.14 is too new for current
`torch`/`sentence-transformers`/`chromadb` wheels - this was built and
tested with pyenv's 3.10.1).

**Data:** `patent_data_small/` isn't included in this repo (it was
provided separately as a zip attachment, so re-committing it here
would just be redundant). Drop that folder in at the repo root
(alongside `src/`, `requirements.txt`, etc.) before running the steps
below.

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/ingest.py     # patent_data_small/*.json -> data/processed/patents.jsonl
python src/chunk.py      # -> data/processed/chunks.jsonl
python src/embed.py      # -> data/chroma/ (one-time, ~1-2 min on CPU)

python src/cli.py        # interactive search (terminal)
# or:
streamlit run src/app.py # interactive search (browser UI, http://localhost:8501)
```

Inside the CLI:
```
query> tire tread wear sensor          # plain semantic search, top 8
query> :k 5                            # change result count
query> :section claims                 # restrict to claims / abstract / description / all
query> :class B60C                     # restrict to classification codes starting with B60C
query> :year 2024                      # manually pin a publication year (or "YYYY:YYYY", or "all")
query> :twophase cross                 # enable cross-encoder reranking (recommended)
query> :twophase llm                   # enable local Ollama LLM reranking instead (see comparison below)
query> :twophase off                   # back to plain semantic search
query> :quit
```

`src/retrieve.py <query>` and `src/rerank.py <query>` can also each be
run standalone for a quick single-query check without entering the
REPL.

## Known limitation: dates in natural-language queries

A query like *"sidewall insert for a motorcycle tire registered in
2024"* will, on a pure embedding search, sometimes surface a 2025
patent above a 2024 one. This isn't a bug in the sense of something
broken - it's a structural limit of semantic search: the chunk text
being embedded (abstracts/claims/description) never contains the
publication date, so "2024" in the query has nothing to match against
and barely affects ranking at all.

Fixed via `src/query_parse.py`: the CLI auto-detects temporal phrases
("in 2024", "since 2024", "before 2025", "from 2024 to 2025") in the
raw query, strips them out before embedding (so they don't dilute the
semantic signal either), and applies the year as a real metadata
filter (`pub_date_int`, stored as an int since Chroma's `$gte`/`$lte`
only work on numeric fields) instead of asking the embedding model to
somehow infer it. `:year` is also available as a manual override if
you want to pin a range explicitly rather than rely on auto-detection.
