# Live similarity analysis

`POST /api/similarity-analysis-live/<case_id>` finds patents and products that resemble a fetched patent,
stores them as infringements on the case and scores them. It is the patentgap version of Backend's
endpoint, rebuilt on the same agent + MCP pattern as fetch-by-id.

## Calling it

```
POST /api/similarity-analysis-live/US9710058B2
X-User-ID: user_ab12cd
{"owners": ["Tobii AB"], "country": "US"}        <- optional; also "claims", "keywords"
```

| Status | When |
|---|---|
| 200 | started; the analysis runs in a thread |
| 401 / 409 | unknown or missing user |
| 403 | the user is not the creator, owner, assignee or an assigned editor of the case |
| 404 | case not found |
| 409 | patent not fetched (and no claims in the body), or an analysis is already running |

Poll `GET /api/case-status/<case_id>`. `analysis_status` is `running`, `completed` or `error`. The Backend
fields are filled too: `infringement_analysis_status`, `patent_status_flags`, `product_status_flags`,
`patent_analysis_time_taken`, `product_analysis_time_taken`, `infringements`, `infringement_details`.
The full run with every tool call is written to `output/<case_id>_similarity.json`.
`/api/start-ai-analysis/<case_id>` now runs the same analysis.

## How it works

```
route -> controller.start_similarity_thread -> SimilarityAgent (ai_workflow/similarity_agent.py)
           orchestrator LLM chooses the tools  <-- MCP stdio -->  src/mcp_tools/similarity_server.py
PATENT   prepare_case_for_analysis -> per bucket: search_similar_patents -> compare_candidates
PRODUCT  per bucket: search_products -> compare_products
code     save_infringements (patent, then product) + status flags
```

* **The model decides which tool to call**: which bucket next, which candidates are worth comparing,
  whether to search again with `extra_keywords`, and `quality` fast or thorough.
* **The router decides which LLM runs** (`ai_workflow/llm_router.py`, profiles in `settings.LLM_TASKS`):

  | Task | Used for | Needs | Preferred |
  |---|---|---|---|
  | orchestrator | the tool loops (this one and fetch-by-id) | tools | local, 7B+ |
  | claim_extraction | claim types, market language, keywords; product page features | json | local, 7B+, 32k context |
  | claim_comparison | reference claims vs candidate claims | json | local, 14B+, 32k context |
  | claim_comparison_fast | the same, when the model asks for `quality="fast"` | json | local, 7B+ |
  | web_search | finding product pages | grounding | cloud (Gemini) |

  Order: local models that meet the profile (largest first), then cloud models that have an API key, then
  smaller local models (marked *degraded*). Check your machine with `python -m ai_workflow.llm_router`.
  Pin a model with `LLM_MODEL_<TASK>=<key>` (e.g. `LLM_MODEL_CLAIM_COMPARISON=qwen2.5-14b`), and turn
  cloud off with `LLM_ALLOW_CLOUD=false`.
* **The code keeps the analysis complete.** When the model stops, the agent checks progress. Any
  bucket that was not searched, or has fewer than `min_compare_per_bucket` compared candidates, gets the
  missing call made by the code. A model that never calls a tool still produces a full analysis.
* The model never chooses the case id or the user. Saving and status flags are code-only.

## Setup

```
pip install google-genai scikit-learn      # google-genai only if you use Gemini
```

`.env` (all optional):

```
GEMINI_API_KEY=...                 # cloud fallback model + grounded product search
GOOGLE_API_KEY=...                 # Google Custom Search for products (when no Gemini key)
GOOGLE_CSE_ID=...
INFRINGEMENT_DATABASE_NAME_DEV=infringements    # default "infringements"
LLM_MODEL_CLAIM_COMPARISON=qwen2.5-14b          # pin a model for one task
LLM_ALLOW_CLOUD=false                           # never use cloud models
```

Without a Gemini key or Custom Search keys, the patent side runs normally. The product side is then
skipped with a message, because a local model cannot search the web.

Tuning is in `settings.SIMILARITY`: step cap, candidates per bucket, compares per call,
the minimum the code compares, products per bucket, and `run_products`.

## Tests

`python -m pytest tests -q` runs everything offline: in-memory Mongo, a scripted LLM and
fake search results. It uses your real fetched patents in `output/` as reference and candidates. It runs
the real MCP server over stdio with a "lazy" model that calls no tools and an "active" one.

## Not ported from Backend yet

Apify retail search, retail search-parameter generation, product manuals enrichment,
search-strategy regeneration, the feature matrix (`feature_matrix.py`), the RAG shortlist,
OpenAI embeddings (`scorer.py` scores with a local Ollama embedding model, `settings.EMBEDDINGS`, falling
back to OpenAI if Backend's `data_processor` is present, then TF-IDF; each score row records its
`score_method`; calibrate the embedding floor with `python calibrate_embeddings.py CASE_ID ...`), audit log entries, and portfolio analysis (`/api/portfolio-analysis`).
`src/products/productController.py` and `src/patents/patentController.py` are unused raw copies of
Backend code. The new code does not import them.