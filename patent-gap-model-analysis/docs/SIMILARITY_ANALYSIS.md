# Claim isolation and live similarity analysis

Both follow Backend's workflow (`Backend/controller.py`, `Backend/patents`, `Backend/products`,
`Backend/prompts.py`). The differences in this project:

* the LLMs run locally with Ollama; if a local call fails, the same call is repeated with Gemini
  (when `GEMINI_API_KEY` is set and `LLM_FALLBACK_TO_CLOUD` is on). There is **no code fallback**: if the
  LLM fails (local and Gemini), the step fails;
* a model-driven tool loop: the orchestrator model decides which MCP tool to call. The code steps in only
  when the model stops early (it then makes the call that is still missing) and to keep Backend's order
  and limits;
* saving is code-only (`create_patent` at fetch, `save_bucket` / `save_infringements` in the analysis).

## 1. Claim isolation (at fetch-by-id)

```
fetch_by_id -> validate_patent_information -> isolate_claims -> (code) create_patent
```

`isolate_claims` (src/mcp_tools/cases.py -> src/analysis/isolation.py) is Backend's `CLAIM_ISOLATOR`:

* the code splits the claim text into numbered claims (Option A) and notes which claim each one depends on;
* step 1, one LLM call with all claims in view (like Backend), each claim in full: the `claim_type` of every
  claim (asserted, independent, core, pivotal). Only claims that refer to another claim are marked
  ("depends on claim N"). Checked: every claim exactly once, allowed types only, and a claim that depends on
  another claim is never `independent_claim` (Backend's own definition). If every claim (3 or more) gets
  the same type, the model is asked once more; that second answer is kept whatever it is;
* step 2, **4 claims at a time** (`settings.CLAIM_ISOLATION["batch_size"]`), with the title, the abstract and
  an overview of all claims: the `market_language_claim` and the `features` of each claim. Checked: every
  claim of the batch exactly once, a market-language text and features for each;
* a failed check is sent back to the model, then Gemini is tried, then the fetch fails;
* the LLM writes 5-10 search keywords (`KEYWORD_EXTRACTOR`);
* source and country come from the fetch, not from the LLM.

`create_patent` refuses a case without a successful isolation, so the fetch fails and can be retried.
Cases fetched before this change (claims labelled by rules) are isolated by the LLM automatically
before their first analysis, or all at once with
`python -m src.structures.patent_case --relabel --write`.

## 2. Similarity analysis

```
POST /api/similarity-analysis-live/US9710058B2
X-User-ID: user_ab12cd
{"owners": ["Tobii AB"], "country": "US"}        <- optional; also "claims", "keywords"
```

| Status | When |
|---|---|
| 200 | started; the analysis runs in a thread |
| 400 | Backend's checks: no claims, no keywords, or no owners (body, case owners, or assignee + applicant + inventors) |
| 401 / 409 | unknown or missing user |
| 403 | the user is not the creator, owner, assignee or an assigned editor of the case |
| 404 | case not found |
| 409 | patent not fetched (and no claims in the body), or an analysis is already running |

Poll `GET /api/case-status/<case_id>`: `analysis_status` (`running`, `completed`, `error`) plus Backend's
`infringement_analysis_status`, `patent_status_flags`, `product_status_flags`,
`patent_analysis_time_taken`, `product_analysis_time_taken`, `infringements`, `infringement_details`.
The full run (both phases, every tool call) is written to `output/<case_id>_similarity.json`.

### Steps (Backend order)

The controller resets both phase times, isolates the claims of an older case if needed, and then runs the
**patent and product phases in two parallel threads**, like Backend. Each thread has its own
`SimilarityAgent` and its own MCP server (`PATENT_GAP_ANALYSIS_CATEGORY=patent|product`).

```
each phase:
  prepare_case_for_analysis      claims -> buckets, keywords, owners, country; bucket flags reset;
                                 empty buckets: "Error: No <bucket> claims provided"
                                 product phase: the LLM writes the retail search classes
                                 (Backend GENERATE_RETAIL_SEARCH_PARAMS)
  for bucket in asserted, independent, core, pivotal (only buckets with claims), one after the other:
      search        patents: Free Patents Online + Google Patents with the case keywords, up to 10 candidates
                    (a second search may add extra keywords); products: one web search per retail class
                    patents/products found in an earlier bucket are not returned again
      compare       every candidate (at most 5 per call), Backend's PRODUCT_INFRINGEMENT_ANALYZER
      save_bucket   (code) candidates with at least one match are saved as infringements;
                    the bucket flag becomes "Completed"
  save_infringements (code)   scores (scorer.py), match labels, infringement_details
  flags                       category "Completed" with the time taken (Backend format "0h 3m 12.5s")
```

* The model may not skip ahead: a tool call for a later bucket is refused until the current bucket is
  finished. When the model moves to the next bucket, the code saves the finished one first and tells the
  model.
* If a bucket cannot be searched (2 failed attempts), the code closes it with the flag
  `Error: <reason>` and the analysis goes on with the next bucket.
* If the orchestrator model fails (local and Gemini), the phase stops: open bucket flags become `Error`,
  the category flag `Error`, and an `analysis_failed` audit entry is written. What was already compared is
  still saved.
* The patent phase decides `analysis_status`. A product phase that cannot search the web (no Gemini key and
  no Google Custom Search keys) is recorded in `product_analysis_error` and the product flags, but does not
  make the whole analysis fail.

### Audit log

`src/dbControllers/auditControllers.py` is Backend's `add_audit_entry` (same fields, same kinds; collection
`AUDIT_DATABASE_NAME_DEV|PROD|TEST`, default `audit_dev` / `audit` / `audit_test`). Entries written:
`patent_fetch` (each fetch attempt), `analysis_start`, `analysis_complete`, `analysis_failed` (per phase).
A failed audit write never stops a fetch or an analysis.

### Models

| Task | Used for | Needs |
|---|---|---|
| orchestrator | the tool loops (fetch-by-id and both analysis phases) | tools |
| claim_extraction | claim isolation, keywords, retail search classes, product page features | json |
| claim_comparison | reference claims vs candidate claims / product features | json |
| claim_comparison_fast | the same, when the model asks for `quality="fast"` | json |
| web_search | finding product pages | grounding (Gemini) |

`analysis_models` on the case lists every task's model; the product phase's tasks end in `(product)`.
Check your machine with `python -m ai_workflow.llm_router`.

## Setup

`.env` for a 16 GB Mac (one model in memory at a time):

```
LLM_MODEL_ORCHESTRATOR=llama3.1-8b
LLM_MODEL_CLAIM_EXTRACTION=llama3.1-8b
LLM_MODEL_CLAIM_COMPARISON=llama3.1-8b
LLM_MODEL_CLAIM_COMPARISON_FAST=llama3.1-8b
GEMINI_API_KEY=...            # optional: cloud backup + product web search
GOOGLE_API_KEY=...            # optional: Google Custom Search for products
GOOGLE_CSE_ID=...
```

Start Ollama with `OLLAMA_MAX_LOADED_MODELS=1 ollama serve`. Local models get a context window of 8192
tokens (`settings.LOCAL_CONTEXT_TOKENS`, or `OLLAMA_NUM_CTX` in `.env`), so long prompts are not cut. Tuning: `settings.SIMILARITY`
(`max_candidates` 10, `max_compare_per_call` 5, `max_products`, `search_retries`, `max_tool_steps`,
`run_products`) and `settings.CLAIM_ISOLATION`.

## Tests

`python -m pytest tests -q` runs everything offline (in-memory Mongo, scripted LLM, fake search) and starts
the real MCP servers over stdio, with an "active" model that calls tools itself and a "lazy" one that never
does.

## Not ported from Backend

Apify retail search, product manuals enrichment, search-strategy regeneration, the feature matrix
(`feature_matrix.py`), the RAG shortlist, and portfolio analysis (`/api/portfolio-analysis`).
`src/products/productController.py` and `src/patents/patentController.py` are unused raw copies of
Backend code.
