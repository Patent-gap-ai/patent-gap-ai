"""Claim isolation for one fetched patent: Backend's isolate_claims, with local models.

Backend (controller.isolate_claims -> Gemini.extract_claims with CLAIM_ISOLATOR) gave every claim of a newly
fetched patent its claim type, market language and features, and took the case keywords from its metadata
extraction. Here:
  1. the claims are split by code (exact legal text, numbered)         -> patent_case.claims_and_text
  2. the LLM for the "claim_extraction" task labels them in batches   -> llm_tasks.isolate_claims
  3. the same LLM extracts the keywords                               -> llm_tasks.extract_keywords
The LLM is the local model first, Gemini when the local one fails (ai_workflow/fallback.py).
There is no code fallback: if the LLMs fail, the result says so and the case is not created.

Used by the fetch tool isolate_claims (src/mcp_tools/cases.py), the analysis for cases stored before
isolation existed (pipeline.prepare_case), and the rebuild tool (patent_case.rebuild_stored_cases).
"""
from __future__ import annotations

import contextlib
import sys
import time
from typing import Any

from settings import CLAIM_ISOLATION


def _answered_by(task: str, before: dict) -> str:
    """Which model(s) answered this task since `before` (a copy of model_manager.answers[task])."""
    from ai_workflow.model_manager import model_manager

    now = (model_manager.answers.get(task) or {}).get("answered_by", {})
    used = [name for name, count in now.items() if count > (before.get(name) or 0)]
    return " + ".join(used)


def isolate_fetch(fetched: dict) -> dict[str, Any]:
    """Run the claim isolation on a fetch_by_id result (or a stored case's fetched_data).

    Returns {"success": True, "claims": {"<claim number>": {"claim_type", "market_language_claim", "features"}},
             "keywords": [...], "model": "...", "claims_total": n, "claim_types": {type: count}, "time_taken": "s"}
    or {"success": False, "error": "...", "model": "..."}."""
    from ai_workflow.model_manager import model_manager
    from src.analysis.llm_tasks import extract_keywords, isolate_claims
    from src.structures.patent_case import claims_and_text

    claims, title, abstract = claims_and_text(fetched)
    if not claims:
        return {"success": False, "error": "no claims were found in the fetched patent", "model": ""}
    started = time.time()
    model_name = ""
    try:
        # model loading and the fallback messages print; MCP servers must keep stdout for the protocol
        with contextlib.redirect_stdout(sys.stderr):
            llm = model_manager.get_model_for_task("claim_extraction")
            model_name = getattr(llm, "key", "?")
            before = dict((model_manager.answers.get("claim_extraction") or {}).get("answered_by", {}))
            labels = isolate_claims(llm, claims, title, abstract, batch_size=CLAIM_ISOLATION["batch_size"])
            keywords = extract_keywords(llm, title, abstract, claims)
            model_name = _answered_by("claim_extraction", before) or model_name
    except Exception as exc:  # noqa: BLE001 - reported to the caller; no code fallback
        return {"success": False, "error": f"{type(exc).__name__}: {str(exc)[:500]}", "model": model_name,
                "time_taken": f"{time.time() - started:.1f}s"}
    counts: dict[str, int] = {}
    for label in labels.values():
        counts[label["claim_type"]] = counts.get(label["claim_type"], 0) + 1
    return {"success": True, "claims": {str(n): label for n, label in sorted(labels.items())},
            "keywords": keywords, "model": model_name, "claims_total": len(claims),
            "claim_types": counts, "time_taken": f"{time.time() - started:.1f}s"}
