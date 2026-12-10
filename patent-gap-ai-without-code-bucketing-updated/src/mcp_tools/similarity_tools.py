"""MCP tools for the live similarity analysis (POST /api/similarity-analysis-live/<case_id>).

The tools are added to the same server object as analysis_tools.py, so one server process offers both
the existing case tools and these. Run it with:  python -m src.mcp_tools.similarity_server

Who may see which tool is decided by ai_workflow/similarity_agent.py:
    model:      prepare_case_for_analysis, search_similar_patents, compare_candidates,
                search_products, compare_products, get_analysis_progress
    code only:  save_bucket (after each bucket), skip_bucket (a bucket whose search failed every time),
                save_infringements (at the end of a phase)

Each analysis phase (patent or product) runs its own server; PATENT_GAP_ANALYSIS_CATEGORY says which one,
set by the code that starts the server (the model never chooses it).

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


def _category() -> str:
    value = (os.environ.get("PATENT_GAP_ANALYSIS_CATEGORY") or "patent").strip().lower()
    return value if value in ("patent", "product") else "patent"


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
    """Get the reference patent ready for analysis. Call this first. Groups its claims into the buckets
    asserted, independent, core and pivotal (by the claim types found when the patent was fetched) and sets
    keywords, owners and country. In the product analysis it also writes the retail search classes.
    Returns the keywords and the buckets to analyse, in the order they must be done."""
    return _run(_guarded, case_id, pipeline.prepare_case, _overrides(), _category())


@mcp.tool()
def search_similar_patents(case_id: str, bucket: Bucket, extra_keywords: list[str] = []) -> str:  # noqa: B006
    """Search Free Patents Online and Google Patents with the case keywords for patents similar to one claim
    bucket (bucket: asserted, independent, core or pivotal; do the buckets in the order prepare returned).
    Returns the candidates found: id, title, number of claims and the start of the abstract. Patents already
    found are not returned again. If the candidates look unrelated, you may search once more with
    extra_keywords."""
    return _run(_guarded, case_id, pipeline.search_patents, bucket, _as_list(extra_keywords))


@mcp.tool()
def compare_candidates(case_id: str, bucket: Bucket, candidate_ids: list[str], quality: Quality = "thorough") -> str:
    """Compare the bucket's reference claims with the claims of candidate patents (ids from
    search_similar_patents, at most 5 per call). Every candidate of the bucket must be compared before the
    next bucket. quality is "thorough" (larger model) or "fast".
    Returns, per candidate, how many claims matched and the best similarity score (0-1)."""
    return _run(_guarded, case_id, pipeline.compare_patents, bucket, _as_list(candidate_ids),
                "fast" if str(quality).lower() == "fast" else "thorough")


@mcp.tool()
def search_products(case_id: str, bucket: Bucket) -> str:
    """Search the web for product pages that may use one claim bucket's technology, once per retail search
    class (bucket: asserted, independent, core or pivotal; in the order prepare returned). Each page is read
    and its product name and features are kept. Returns: product id, name, URL and number of features."""
    return _run(_guarded, case_id, pipeline.search_products, bucket)


@mcp.tool()
def compare_products(case_id: str, bucket: Bucket, product_ids: list[str], quality: Quality = "thorough") -> str:
    """Compare the bucket's claims (in product language) with the features of products (ids from
    search_products, at most 5 per call). Every product of the bucket must be compared before the next
    bucket. Returns, per product, how many features matched and the best similarity score (0-1)."""
    return _run(_guarded, case_id, pipeline.compare_products, bucket, _as_list(product_ids),
                "fast" if str(quality).lower() == "fast" else "thorough")


@mcp.tool()
def get_analysis_progress(case_id: str) -> str:
    """Show what is done so far: per category (patent, product) and bucket, how many searches ran,
    how many candidates were found and compared, which are not compared yet, and how many matched."""
    return _run(lambda cid: pipeline.progress(_clean_id(cid).upper()), case_id)


@mcp.tool()
def save_bucket(case_id: str, category: Category, bucket: Bucket) -> str:
    """CODE ONLY. Save one finished bucket: every compared candidate with at least one match becomes an
    infringement, and the bucket flag becomes "Completed" (Backend, after each bucket)."""
    return _run(_guarded, case_id, pipeline.save_bucket, (category or "").strip().lower(), bucket)


@mcp.tool()
def skip_bucket(case_id: str, category: Category, bucket: Bucket, reason: str = "") -> str:
    """CODE ONLY. Close a bucket whose search failed every time: its flag becomes "Error: <reason>"."""
    return _run(_guarded, case_id, pipeline.skip_bucket, (category or "").strip().lower(), bucket, reason)


@mcp.tool()
def save_infringements(case_id: str, category: Category) -> str:
    """CODE ONLY. End of a phase: recompute the similarity scores and write infringement_details
    (Backend, after the last bucket). The buckets themselves are saved by save_bucket."""
    return _run(_guarded, case_id, pipeline.save_results, (category or "").strip().lower())
