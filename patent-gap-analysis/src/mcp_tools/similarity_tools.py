"""MCP tools for the live similarity analysis (POST /api/similarity-analysis-live/<case_id>).

The tools are added to the same server object as analysis_tools.py, so one server process offers both
the existing case tools and these. Run it with:  python -m src.mcp_tools.similarity_server

Who may see which tool is decided by ai_workflow/similarity_agent.py:
    model:      prepare_case_for_analysis, search_similar_patents, compare_candidates,
                search_products, compare_products, get_analysis_progress
    code only:  save_infringements (and the status tools from analysis_tools.py)

Like analysis_tools.py: stdout is the MCP channel (every tool runs with stdout sent to stderr), the user
comes from PATENT_GAP_USER_ID, tools return JSON strings and never raise.
Request-body overrides (claims, owners, country, keywords) arrive in PATENT_GAP_ANALYSIS_OVERRIDES (JSON),
set by the code that starts this server; the model never supplies them.
"""
from __future__ import annotations

import json
import os
from typing import Literal

from src.analysis import pipeline
from src.mcp_tools.analysis_tools import _clean_id, _get_case, _not_found, _run, mcp


# Plain types and enums only: Ollama drops "anyOf" (Optional[...]) from tool schemas, so the model
# would see an argument with no type at all.
Bucket = Literal["asserted", "independent", "core", "pivotal"]
Quality = Literal["thorough", "fast"]
Category = Literal["patent", "product"]


def _overrides() -> dict:
    try:
        value = json.loads(os.environ.get("PATENT_GAP_ANALYSIS_OVERRIDES") or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _guarded(case_id: str, fn, *args, **kwargs) -> dict:
    """Check the case exists and the current user may edit it, then run fn(case_id, ...)."""
    cid = _clean_id(case_id).upper()
    if _get_case(cid, write=True, filters=False) is None:
        return _not_found(cid)
    return fn(cid, *args, **kwargs)


def _as_list(value) -> list:
    """Small models sometimes send a list as one comma-separated string."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
        return [v.strip() for v in value.split(",") if v.strip()]
    return list(value) if isinstance(value, (list, tuple)) else [value]


@mcp.tool()
def prepare_case_for_analysis(case_id: str) -> str:
    """Get the reference patent ready for analysis: split its claims, choose claim types
    (asserted, independent, core, pivotal), write plain product language for them, and set keywords,
    owners and country. Call this first. Returns the keywords and how many claims each bucket has;
    only buckets with claims can be searched."""
    return _run(_guarded, case_id, pipeline.prepare_case, _overrides())


@mcp.tool()
def search_similar_patents(case_id: str, bucket: Bucket, extra_keywords: list[str] = []) -> str:  # noqa: B006
    """Search Google Patents and Free Patents Online for patents similar to one claim bucket
    (bucket: asserted, independent, core or pivotal). Returns a short list of candidates: id, title,
    number of claims and the start of the abstract. Patents already found are not returned again.
    If the candidates look unrelated, you may search once more with better extra_keywords."""
    return _run(_guarded, case_id, pipeline.search_patents, bucket, _as_list(extra_keywords))


@mcp.tool()
def compare_candidates(case_id: str, bucket: Bucket, candidate_ids: list[str], quality: Quality = "thorough") -> str:
    """Compare the bucket's reference claims with the claims of the chosen candidate patents
    (ids from search_similar_patents, at most 5 per call). Pick the candidates whose titles and
    abstracts are closest to the invention. quality is "thorough" (larger model) or "fast".
    Returns, per candidate, how many claims matched and the best similarity score (0-1)."""
    return _run(_guarded, case_id, pipeline.compare_patents, bucket, _as_list(candidate_ids),
                "fast" if str(quality).lower() == "fast" else "thorough")


@mcp.tool()
def search_products(case_id: str, bucket: Bucket) -> str:
    """Search the web for product pages that may use one claim bucket's technology (bucket: asserted,
    independent, core or pivotal). Each page is read and its product name and features are kept.
    Returns a short list: product id, name, URL and number of features."""
    return _run(_guarded, case_id, pipeline.search_products, bucket)


@mcp.tool()
def compare_products(case_id: str, bucket: Bucket, product_ids: list[str], quality: Quality = "thorough") -> str:
    """Compare the bucket's claims (in product language) with the features of the chosen products
    (ids from search_products, at most 5 per call). Returns, per product, how many features matched
    and the best similarity score (0-1)."""
    return _run(_guarded, case_id, pipeline.compare_products, bucket, _as_list(product_ids),
                "fast" if str(quality).lower() == "fast" else "thorough")


@mcp.tool()
def get_analysis_progress(case_id: str) -> str:
    """Show what is done so far: per category (patent, product) and bucket, how many searches ran,
    how many candidates were found and compared, which are not compared yet, and how many matched."""
    return _run(lambda cid: pipeline.progress(_clean_id(cid).upper()), case_id)


@mcp.tool()
def save_infringements(case_id: str, category: Category) -> str:
    """CODE ONLY. Save every compared candidate with at least one match for one category
    ("patent" or "product") to the database and recompute the similarity scores."""
    return _run(_guarded, case_id, pipeline.save_results, (category or "").strip().lower())
