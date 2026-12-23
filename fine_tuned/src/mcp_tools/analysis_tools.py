"""MCP server: case analysis tools.

Wraps the analysis functions of the old case module (structures/cases.py) so an
AI agent can call them. The old file is NOT modified; this file only imports it.

Suggested location: patent-gap-ai/src/mcp_tools/analysis_tools.py
Run it with:        python -m src.mcp_tools.analysis_tools

Tools exposed:
    get_case_summary           read   - case metadata, status flags and counts
    get_case_claims            read   - the case's claims as a clean list
    get_infringement_chart     read   - scored claim-vs-infringement rows (top N)
    refresh_infringement_scores write - recompute scores and save them
    update_analysis_status     write  - overall patent/product analysis status
    update_claim_bucket_status write  - per-claim-type status flags
    add_limitations            write  - validate and accumulate search limitations

Rules this file follows (same as the fetch/create_patent MCP file):
  * stdout is the MCP channel, so every tool runs with stdout redirected to
    stderr. The old module print()s a lot, and none of it can break the protocol.
  * The user comes from the environment variable PATENT_GAP_USER_ID, set by the
    Python code that starts this server. The model never chooses the user.
  * Tools return JSON strings and never raise: errors come back as
    {"success": false, "error": "..."} so the agent can read and react.
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

try:
    from mcp.server.fastmcp import FastMCP as _Server  # mcp 1.x
except ImportError:
    from mcp.server.mcpserver import MCPServer as _Server  # mcp 2.x renamed FastMCP

# This file lives in <project>/src/mcp_tools/, so the project root is two levels up.
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# The old case file. Change this one line if the module lives somewhere else,
# e.g.  from src.dbControllers import caseControllers as case_lib
from src.structures import cases as case_lib  # noqa: E402

mcp = _Server("Patent Analysis Tools")

# Search limitations being built per case, kept in THIS server process.
# add_limitations accumulates here, because accepted values must not be
# changed by later calls, and the case may not exist in the database yet.
_LIMITATIONS: dict[str, dict[str, Any]] = {}

_CATEGORIES = ("patent", "product")
_STATUSES = ("started", "completed", "error")
_MAX_ROWS = 200

_SUMMARY_FIELDS = (
    "_id", "title", "status", "source", "country", "applicant",
    "filingDate", "currentStatusDate", "currentStatusCode",
    "created_by", "assigned_to", "owner",
    "keywords", "inventors", "current_assignee", "other_ids",
    "infringement_analysis_status", "patent_status_flags", "product_status_flags",
    "patent_analysis_time_taken", "product_analysis_time_taken",
    "last_updated", "last_infringement_analysis_date", "search_limitations",
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _run(fn, *args, **kwargs) -> str:
    """Call fn with stdout redirected to stderr; always return a JSON string."""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - returned as JSON for the agent
        result = {"success": False, "error": f"{type(exc).__name__}: {exc}"}
    return json.dumps(result, default=str, ensure_ascii=False)


def _user_id() -> str:
    return os.environ.get("PATENT_GAP_USER_ID", "").strip()


def _can_access(case: dict, *, write: bool) -> bool:
    """Creator, owner, assignee and assigned editors may write; accepted_by may also read."""
    user = _user_id()
    if not user or not isinstance(case, dict):
        return False
    people = {case.get("created_by"), case.get("owner"), case.get("assigned_to")}
    editors = case.get("assigned_editors")
    if isinstance(editors, list):
        people.update(editors)
    if not write:
        people.add(case.get("accepted_by"))
    return user in people


def _clean_id(case_id: str) -> str:
    cid = (case_id or "").strip()
    if not cid:
        raise ValueError("case_id is required.")
    return cid


def _get_case(case_id: str, *, write: bool = False, filters: bool = True) -> dict | None:
    """Return the case, None if it does not exist, or raise PermissionError."""
    cid = _clean_id(case_id)
    case = case_lib.get_case_by_id(cid, apply_infringement_filters=filters)
    if case is None:
        return None
    if not _can_access(case, write=write):
        action = "edit" if write else "read"
        raise PermissionError(f"The current user may not {action} case {cid}.")
    return case


def _not_found(case_id: str) -> dict:
    return {"success": False, "error": "CASE_NOT_FOUND", "case_id": (case_id or "").strip()}


def _check_choice(value: str, allowed: tuple, name: str) -> str:
    cleaned = (value or "").strip().lower()
    if cleaned not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)} (got {value!r}).")
    return cleaned


def _count(value: Any) -> int:
    return len(value) if isinstance(value, (list, dict)) else 0


def _normalize_claims(claims: Any) -> list[dict]:
    """Claims come as a list of strings or a dict of claim objects; return one shape."""
    rows: list[dict] = []
    if isinstance(claims, list):
        for index, claim in enumerate(claims, start=1):
            if isinstance(claim, str) and claim.strip():
                rows.append({
                    "index": str(index),
                    "claim_type": None,
                    "documented_claim": claim.strip(),
                    "market_language_claim": "",
                })
    elif isinstance(claims, dict):
        def order(item):
            try:
                return (0, int(item[0]))
            except (TypeError, ValueError):
                return (1, str(item[0]))

        for key, data in sorted(claims.items(), key=order):
            if not isinstance(data, dict):
                continue
            documented = (data.get("documented_claim") or "").strip()
            market = (data.get("market_language_claim") or "").strip()
            if documented or market:
                rows.append({
                    "index": str(key),
                    "claim_type": data.get("claim_type"),
                    "documented_claim": documented,
                    "market_language_claim": market,
                })
    return rows


def _score(row: Any) -> float:
    value = row.get("calculated_similarity_score") if isinstance(row, dict) else None
    return float(value) if isinstance(value, (int, float)) else 0.0


# --------------------------------------------------------------------------
# Implementations (plain functions, easy to test without MCP)
# --------------------------------------------------------------------------
def _case_summary(case_id: str) -> dict:
    case = _get_case(case_id)
    if case is None:
        return _not_found(case_id)
    summary = {key: case[key] for key in _SUMMARY_FIELDS if key in case}
    description = case.get("description")
    if isinstance(description, str) and len(description) > 1500:
        description = description[:1500] + "..."
    summary["description"] = description
    summary["counts"] = {
        "claims": len(_normalize_claims(case.get("claims"))),
        "infringements": _count(case.get("infringements")),
        "documents": _count(case.get("documents")),
    }
    return {"success": True, "case": summary}


def _case_claims(case_id: str) -> dict:
    case = _get_case(case_id)
    if case is None:
        return _not_found(case_id)
    claims = _normalize_claims(case.get("claims"))
    return {"success": True, "case_id": _clean_id(case_id), "count": len(claims), "claims": claims}


def _chart(case_id: str, which: str, limit: int) -> dict:
    cid = _clean_id(case_id)
    which = _check_choice(which or "all", ("all", "patent", "product"), "which")
    limit = max(1, min(int(limit), _MAX_ROWS))
    if _get_case(cid) is None:  # existence + read permission
        return _not_found(cid)

    chart, patent_chart, product_chart, error_code = case_lib.get_infringement_chart(
        case_id=cid, persist=False
    )
    rows = {"all": chart, "patent": patent_chart, "product": product_chart}[which]
    ranked = sorted(rows, key=_score, reverse=True)
    return {
        "success": error_code is None,
        "error_code": error_code,
        "which": which,
        "counts": {"all": len(chart), "patent": len(patent_chart), "product": len(product_chart)},
        "returned": min(len(ranked), limit),
        "rows": ranked[:limit],
    }


def _refresh_scores(case_id: str) -> dict:
    cid = _clean_id(case_id)
    if _get_case(cid, write=True, filters=False) is None:
        return _not_found(cid)
    chart, patent_chart, product_chart, error_code = case_lib.refresh_case_infringement_scores(
        case_id=cid, persist=True
    )
    return {
        "success": error_code is None,
        "error_code": error_code,
        "counts": {"all": len(chart), "patent": len(patent_chart), "product": len(product_chart)},
    }


def _update_status(case_id: str, category: str, status: str, error_message: str, time_taken: str) -> dict:
    cid = _clean_id(case_id)
    category = _check_choice(category, _CATEGORIES, "category")
    status = _check_choice(status, _STATUSES, "status")
    if _get_case(cid, write=True, filters=False) is None:
        return _not_found(cid)
    updated = case_lib.update_infringement_analysis_flags(
        cid,
        category=category,
        update_type=status,
        error_message=error_message or "",
        time_taken=time_taken or "",
    )
    return {"success": bool(updated), "case_id": cid, "category": category, "status": status}


def _update_buckets(
    case_id: str,
    category: str,
    status: str,
    generic_bucket: Optional[str],
    asserted_bucket: Optional[str],
    independent_bucket: Optional[str],
    core_bucket: Optional[str],
    pivotal_bucket: Optional[str],
    error_message: Optional[str],
    reset_flags: bool,
) -> dict:
    cid = _clean_id(case_id)
    category = _check_choice(category, _CATEGORIES, "category")
    status = _check_choice(status, _STATUSES, "status")
    if _get_case(cid, write=True, filters=False) is None:
        return _not_found(cid)
    updated = case_lib.update_infringement_analysis_status(
        cid,
        status=status,
        update_type=category,
        generic_bucket=generic_bucket,
        asserted_bucket=asserted_bucket,
        independent_bucket=independent_bucket,
        core_bucket=core_bucket,
        pivotal_bucket=pivotal_bucket,
        error_message=error_message,
        reset_flags=bool(reset_flags),
    )
    return {"success": bool(updated), "case_id": cid, "category": category, "status": status}


def _add_limitations(
    case_id: str,
    commercial_layer: str,
    sellable_unit: str,
    buyer: str,
    why_this_layer: str,
    companies: Optional[list],
    urls: Any,
) -> dict:
    cid = _clean_id(case_id)

    # Start from what this server already accepted, else from the saved case.
    existing_case = _get_case(cid, write=True, filters=False)
    if cid in _LIMITATIONS:
        current = _LIMITATIONS[cid]
    else:
        saved = (existing_case or {}).get("search_limitations")
        current = copy.deepcopy(saved) if isinstance(saved, dict) else {}

    result = case_lib.add_limitations(
        current,
        commercial_layer=commercial_layer or "",
        sellable_unit=sellable_unit or "",
        buyer=buyer or "",
        why_this_layer=why_this_layer or "",
        companies=companies,
        urls=urls,
    )
    limitations = result["search_limitations"]
    _LIMITATIONS[cid] = limitations

    # Save to the database only when the case already exists. A brand new case
    # keeps the limitations in memory until it is created.
    persisted = False
    if existing_case is not None:
        saved_result = case_lib.update_case(cid, {"search_limitations": limitations})
        persisted = bool(saved_result.get("success"))

    return {
        "success": bool(result["ok"]),
        "case_id": cid,
        "errors": result["errors"],
        "newly_accepted_companies": result["newly_accepted_companies"],
        "newly_accepted_urls": result["newly_accepted_urls"],
        "accepted_companies": result["accepted_companies"],
        "accepted_urls": result["accepted_urls"],
        "commercial_layer": result["commercial_layer"],
        "sellable_unit": result["sellable_unit"],
        "buyer": result["buyer"],
        "why_this_layer": result["why_this_layer"],
        "case_exists": existing_case is not None,
        "persisted": persisted,
    }


# --------------------------------------------------------------------------
# MCP tools. The decorator registers each function; FastMCP builds the tool
# name from the function name, the description from the docstring, and the
# input schema from the type hints.
# --------------------------------------------------------------------------
@mcp.tool()
def get_case_summary(case_id: str) -> str:
    """Return a compact summary of one case as JSON: title, status, people, keywords,
    analysis status flags, search limitations and counts of claims, infringements and
    documents. Large fields (documents, embeddings) are left out."""
    return _run(_case_summary, case_id)


@mcp.tool()
def get_case_claims(case_id: str) -> str:
    """Return the case's claims as a JSON list. Each claim has index, claim_type
    (independent_claim, asserted_claim, core_claim, pivotal_claim or null),
    documented_claim and market_language_claim."""
    return _run(_case_claims, case_id)


@mcp.tool()
def get_infringement_chart(case_id: str, which: str = "all", limit: int = 50) -> str:
    """Return scored claim-vs-infringement rows for a case, highest similarity first.
    which is "all", "patent" or "product". limit caps the rows returned (1-200).
    The JSON includes error_code (null on success, otherwise e.g. NO_PARENT_CLAIMS,
    NO_INFRINGEMENTS, NO_MATCHES_ABOVE_THRESHOLD) and counts of all rows.
    Read only: nothing is saved."""
    return _run(_chart, case_id, which, limit)


@mcp.tool()
def refresh_infringement_scores(case_id: str) -> str:
    """Recompute the similarity scores for every infringement on a case and save them.
    Slow for big cases. Returns error_code and row counts, not the rows
    (use get_infringement_chart to read them)."""
    return _run(_refresh_scores, case_id)


@mcp.tool()
def update_analysis_status(
    case_id: str,
    category: str,
    status: str,
    error_message: str = "",
    time_taken: str = "",
) -> str:
    """Record progress of the overall infringement analysis for one side of a case.
    category is "patent" or "product". status is "started", "completed" or "error".
    When both sides are completed the case becomes "Completed". Pass error_message
    with status "error", and time_taken (text) with status "completed"."""
    return _run(_update_status, case_id, category, status, error_message, time_taken)


@mcp.tool()
def update_claim_bucket_status(
    case_id: str,
    category: str,
    status: str,
    generic_bucket: Optional[str] = None,
    asserted_bucket: Optional[str] = None,
    independent_bucket: Optional[str] = None,
    core_bucket: Optional[str] = None,
    pivotal_bucket: Optional[str] = None,
    error_message: Optional[str] = None,
    reset_flags: bool = False,
) -> str:
    """Update the per-claim-type status flags of a case. category is "patent" or
    "product". status ("started", "completed", "error") sets the starting value of
    all five flags the first time, or when reset_flags is true. After that, only the
    *_bucket arguments you pass (any text, e.g. "Completed") change their flag."""
    return _run(
        _update_buckets, case_id, category, status,
        generic_bucket, asserted_bucket, independent_bucket,
        core_bucket, pivotal_bucket, error_message, reset_flags,
    )


@mcp.tool()
def add_limitations(
    case_id: str,
    commercial_layer: str = "",
    sellable_unit: str = "",
    buyer: str = "",
    why_this_layer: str = "",
    companies: Optional[list] = None,
    urls: Optional[Any] = None,
) -> str:
    """Validate and add search limitations (focus companies and URLs) for a case.

    Step 1, send the classification first: commercial_layer (one of finished_device,
    component_part, medicine_consumable, software_service, method_only),
    sellable_unit (3+ chars), buyer (3+ chars) and why_this_layer (12+ chars).
    Companies and URLs are refused until all four are accepted.

    companies: list of objects {"name": str, "reason": str, "confidence": "high"|"medium"|"low"}.
    urls: either {"home_page": [...], "product_listings": [...], "support_docs": [...]}
    or a flat list. Each URL is fetched live: it must answer HTTP 200, must not be a
    marketplace/retailer site (Amazon, eBay, Walmart...), a soft-404, or a bot wall.
    This can take several seconds per URL (12 URLs max per call).

    Accepted values are kept and cannot be changed by later calls. The result lists
    errors for the agent to fix, plus newly_accepted_* and accepted_* lists. If the case
    already exists the limitations are saved to it, otherwise they stay in memory
    (persisted=false) until the case is created."""
    return _run(
        _add_limitations, case_id, commercial_layer, sellable_unit,
        buyer, why_this_layer, companies, urls,
    )


if __name__ == "__main__":
    mcp.run()  # stdio transport: the agent starts this process and talks over stdin/stdout