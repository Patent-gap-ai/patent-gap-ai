"""
settings.py
-----------
Central configuration for the Patent Gap AI project.

This file holds:
  1. LLM_RUNTIME            -> how we talk to the local LLM server (Ollama)
  2. Memory tuning values   -> safety margins used when choosing a model
  3. LOCAL_LLM_MODELS       -> JSON-style dictionary of all supported local models

To add a new model, just add a new entry to LOCAL_LLM_MODELS. No code changes
are needed in model_loader.py.
"""

import os

# ---------------------------------------------------------------------------
# 1. Runtime configuration (Ollama is used to serve the local models)
# ---------------------------------------------------------------------------
LLM_RUNTIME = {
    "backend": "ollama",
    # Ollama server address. Override with the OLLAMA_HOST environment variable.
    "host": os.getenv("OLLAMA_HOST", "http://localhost:11434"),
    # If a selected model is not downloaded yet, pull it automatically.
    "auto_pull": True,
    # How long Ollama keeps the model in memory after the last request.
    "keep_alive": "10m",
}

# ---------------------------------------------------------------------------
# 1b. Embeddings: the second, numeric similarity score (src/analysis/scorer.py)
# ---------------------------------------------------------------------------
# Claim pairs are scored by meaning with a local Ollama embedding model. When this is off, or Ollama or the
# model is not available, scorer.py falls back to TF-IDF (shared words). Each stored score row records which
# method made it (score_method), and rows are rescored when a better method becomes available.
EMBEDDINGS = {
    # Turn off with EMBEDDINGS_ENABLED=0 (the tests do this, so their scores do not depend on a local Ollama).
    "enabled": os.getenv("EMBEDDINGS_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off"),
    # Install once with: ollama pull nomic-embed-text   (about 270 MB; pulled automatically if auto_pull is on)
    "model": os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
    # nomic-embed-text expects a task prefix; "clustering: " suits comparing two texts with each other.
    # Set to "" for embedding models that do not use prefixes.
    "prefix": "clustering: ",
    # Two claims from the same field rarely score below this cosine similarity, even when they differ.
    # Scores are rescaled so `floor` becomes 0 and 1.0 stays 1.0; the TF-IDF thresholds then still apply
    # (pairs at or below 0.10 dropped, 0.20 / 0.40 for "some" / "high" overlap in match_labels.py).
    # 0.55 is a starting guess: calibrate it on your own cases with  python scripts/calibrate_embeddings.py
    "floor": float(os.getenv("EMBEDDING_FLOOR", "0.55")),
    "batch_size": 32,           # texts per Ollama request
    "timeout_s": 120,
}

# ---------------------------------------------------------------------------
# 2. Memory tuning
# ---------------------------------------------------------------------------
# RAM (in GB) always kept free for the OS, the API server, MongoDB, etc.
RAM_SAFETY_MARGIN_GB = 1.5

# On Apple Silicon, CPU and GPU share one memory pool ("unified memory").
# macOS only lets the GPU use a part of it, so we treat ~65% of RAM as "VRAM".
APPLE_UNIFIED_MEMORY_RATIO = 0.65

# Smallest model, used if nothing else fits the machine.
FALLBACK_MODEL_KEY = "qwen2.5-0.5b"

# ---------------------------------------------------------------------------
# 3. Local LLM catalogue (JSON-style dictionary)
# ---------------------------------------------------------------------------
# Field meaning:
#   display_name   : human-friendly name shown in list output
#   ollama_tag     : exact model tag used by Ollama (`ollama pull <tag>`)
#   params_billion : model size in billions of parameters (higher = smarter)
#   size_gb        : approximate download / memory size (4-bit quantised)
#   min_ram_gb     : minimum system RAM needed to run on CPU
#   min_vram_gb    : minimum GPU memory needed to run fully on GPU
#   context_length : maximum context window in tokens
#   tier           : rough category (tiny / small / medium / large / xlarge)
#   capabilities   : what the model can do through Ollama: "tools" (function calling), "json" (schema output)
#   description    : short note on what the model is good for
# Context window of local models, in tokens (Ollama's num_ctx). Ollama's default is small, and a longer
# prompt is cut without any error (the model then misses part of it). Override with OLLAMA_NUM_CTX in .env.
LOCAL_CONTEXT_TOKENS = 8192

LOCAL_LLM_MODELS = {
    "qwen2.5-0.5b": {
        "display_name": "Qwen 2.5 0.5B",
        "ollama_tag": "qwen2.5:0.5b",
        "params_billion": 0.5,
        "size_gb": 0.4,
        "min_ram_gb": 4,
        "min_vram_gb": 1,
        "context_length": 32768,
        "tier": "tiny",
        "capabilities": {"tools", "json"},
        "description": "Ultra light model for very low-spec machines.",
    },
    "qwen2.5-1.5b": {
        "display_name": "Qwen 2.5 1.5B",
        "ollama_tag": "qwen2.5:1.5b",
        "params_billion": 1.5,
        "size_gb": 1.0,
        "min_ram_gb": 4,
        "min_vram_gb": 2,
        "context_length": 32768,
        "tier": "tiny",
        "capabilities": {"tools", "json"},
        "description": "Small and fast, basic validation tasks.",
    },
    "llama3.2-3b": {
        "display_name": "Llama 3.2 3B",
        "ollama_tag": "llama3.2:3b",
        "params_billion": 3,
        "size_gb": 2.0,
        "min_ram_gb": 8,
        "min_vram_gb": 3,
        "context_length": 131072,
        "tier": "small",
        "capabilities": {"tools", "json"},
        "description": "Good balance of speed and quality on laptops.",
    },
    "phi3-mini": {
        "display_name": "Phi-3 Mini 3.8B",
        "ollama_tag": "phi3:mini",
        "params_billion": 3.8,
        "size_gb": 2.3,
        "min_ram_gb": 8,
        "min_vram_gb": 3,
        "context_length": 4096,
        "tier": "small",
        "capabilities": {"json"},
        "description": "Strong reasoning for its size, short context.",
    },
    "mistral-7b": {
        "display_name": "Mistral 7B Instruct",
        "ollama_tag": "mistral:7b",
        "params_billion": 7,
        "size_gb": 4.1,
        "min_ram_gb": 8,
        "min_vram_gb": 5,
        "context_length": 32768,
        "tier": "medium",
        "capabilities": {"tools", "json"},
        "description": "Reliable general model for JSON validation and analysis.",
    },
    "llama3.1-8b": {
        "display_name": "Llama 3.1 8B",
        "ollama_tag": "llama3.1:8b",
        "params_billion": 8,
        "size_gb": 4.9,
        "min_ram_gb": 16,
        "min_vram_gb": 6,
        "context_length": 131072,
        "tier": "medium",
        "capabilities": {"tools", "json"},
        "description": "Long context, good for reading full patent text.",
    },
    "qwen2.5-14b": {
        "display_name": "Qwen 2.5 14B",
        "ollama_tag": "qwen2.5:14b",
        "params_billion": 14,
        "size_gb": 9.0,
        "min_ram_gb": 16,
        "min_vram_gb": 10,
        "context_length": 32768,
        "tier": "large",
        "capabilities": {"tools", "json"},
        "description": "High quality analysis and structured output.",
    },
    "qwen2.5-32b": {
        "display_name": "Qwen 2.5 32B",
        "ollama_tag": "qwen2.5:32b",
        "params_billion": 32,
        "size_gb": 20.0,
        "min_ram_gb": 32,
        "min_vram_gb": 22,
        "context_length": 32768,
        "tier": "xlarge",
        "capabilities": {"tools", "json"},
        "description": "Workstation-class model for deep patent analysis.",
    },
    "llama3.1-70b": {
        "display_name": "Llama 3.1 70B",
        "ollama_tag": "llama3.1:70b",
        "params_billion": 70,
        "size_gb": 40.0,
        "min_ram_gb": 64,
        "min_vram_gb": 44,
        "context_length": 131072,
        "tier": "xlarge",
        "capabilities": {"tools", "json"},
        "description": "Server-class model, needs a lot of memory.",
    },
}

# ---------------------------------------------------------------------------
# 4. Patent committee (agents that review a patent claim)
# ---------------------------------------------------------------------------
#   model_key   : key from LOCAL_LLM_MODELS that the agents use
#   max_rounds  : how many times a rejected agent output is fixed and re-run
#   notes_chars : cap on team rules / confirmed facts copied into a prompt
#   max_tool_steps : cap on model <-> tool round trips in the tool loop (stops endless tool calling)
#   max_fetch_retries : extra fetch_by_id calls allowed after a failed fetch/validation (2 = 3 fetches in total)
COMMITTEE = {
    "model_key": "qwen2.5-1.5b",
    "max_rounds": 2,
    "notes_chars": 2000,
    "max_tool_steps": 12,          # 3 x (fetch + validate) + isolate = 7 calls, the final answer, plus slack
    "max_fetch_retries": 2,
}

# ---------------------------------------------------------------------------
# 5. Cloud LLMs (used only when their API key is in .env)
# ---------------------------------------------------------------------------
#   provider     : which client class talks to it (see ai_workflow/llm_clients.py)
#   env_key      : name passed to src.envController.getEnvKey (gemini -> GEMINI_API_KEY)
#   capabilities : "tools", "json", and "grounding" (can search the web itself)
CLOUD_LLM_MODELS = {
    "gemini-2.5-flash": {
        "display_name": "Gemini 2.5 Flash",
        "provider": "gemini",
        "model_name": "gemini-2.5-flash",
        "env_key": "gemini",
        "context_length": 1_000_000,
        "capabilities": {"tools", "json", "grounding"},
    },
}

# ---------------------------------------------------------------------------
# 6. LLM routing: which model does which job (ai_workflow/llm_router.py)
# ---------------------------------------------------------------------------
# needs        : capabilities the model MUST have (hard rule)
# min_params_b : preferred minimum local model size (soft rule: if no local model is big enough,
#                a cloud model is used, and only then a smaller local model, marked "degraded")
# min_context  : preferred minimum context window in tokens (soft rule, like min_params_b)
# prefer       : "local" (Ollama first) or "cloud" (API first)
# Pin a model for one task with an environment variable, e.g.  LLM_MODEL_CLAIM_COMPARISON=qwen2.5-14b
# Local first, cloud as backup: when a call to the LOCAL model fails (Ollama down, timeout, crash, or invalid
# JSON on every attempt), the same call is sent to the task's cloud model (Gemini) if its API key is in .env.
# There is no code fallback: when both fail, the step fails with the error. Override: LLM_FALLBACK_TO_CLOUD=false
LLM_FALLBACK_TO_CLOUD = True

# Turn cloud models off completely with  LLM_ALLOW_CLOUD=false
LLM_TASKS = {
    # drives the MCP tool loops (fetch-by-id and similarity analysis)
    "orchestrator":       {"needs": {"tools"}, "min_params_b": 7,  "min_context": 16384, "prefer": "local"},
    # title, keywords, claim types and market language for the reference patent; product feature lists
    "claim_extraction":   {"needs": {"json"},  "min_params_b": 7,  "min_context": 32768, "prefer": "local"},
    # reference claims vs candidate claims -> scored matches with justification
    "claim_comparison":   {"needs": {"json"},  "min_params_b": 14, "min_context": 32768, "prefer": "local"},
    # quicker comparison when the orchestrator asks for quality="fast"
    "claim_comparison_fast": {"needs": {"json"}, "min_params_b": 7, "min_context": 16384, "prefer": "local"},
    # find product pages on the web (only grounded cloud models can do this; else Google CSE is used)
    "web_search":         {"needs": {"grounding"}, "prefer": "cloud"},
}

# ---------------------------------------------------------------------------
# Claim isolation at fetch (Backend isolate_claims / CLAIM_ISOLATOR): src/analysis/isolation.py
# ---------------------------------------------------------------------------
#   batch_size : claims sent to the LLM per call (small answers suit local models)
CLAIM_ISOLATION = {
    "batch_size": 4,
}

# ---------------------------------------------------------------------------
# 7. Similarity analysis (POST /api/similarity-analysis-live/<case_id>)
# ---------------------------------------------------------------------------
#   Backend's workflow, driven by the orchestrator model (ai_workflow/similarity_agent.py): a patent phase and a
#   product phase run in parallel; each goes through the buckets asserted -> independent -> core -> pivotal:
#   search, compare every candidate found, then the code saves the bucket.
#   max_tool_steps        : cap on model <-> tool round trips for one phase
#   max_candidates        : patents kept per claim bucket (Backend kept every search result; local models are slow)
#   max_compare_per_call  : candidates the model may compare in one compare_candidates call
#   max_products          : product pages kept per claim bucket
#   search_retries        : extra searches the model may run per bucket with its own keywords (Backend: none)
#   run_products          : False skips the product phase (patents only)
#   reference_claims_per_call   : your claims sent to the model in one comparison (all claims are compared)
SIMILARITY = {
    "max_tool_steps": 60,
    "max_candidates": 3,
    "max_compare_per_call": 5,
    "max_products": 3,
    "search_retries": 1,
     "reference_claims_per_call": 6,   # your claims sent to the model in one comparison (all claims are compared)
    "run_products": True,
}
