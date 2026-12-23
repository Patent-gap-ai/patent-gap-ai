"""The similarity-analysis steps as plain functions, following Backend's analysis
(app.start_live_similarity_analysis_for_case -> controller.start_patent_analysis / start_product_analysis
-> liveSearchController.searchPatentSources / searchProductSources).

The MCP tools in src/mcp_tools/similarity_tools.py wrap these; the orchestrator model calls the tools and the
code saves (similarity_agent.py). Per category (patent, product), Backend's steps:

  prepare              claims grouped into the 4 buckets by the types the LLM gave them at fetch
                       (claim isolation); keywords, owners, country; flags reset; empty buckets -> "Error"
                       product only: the LLM generates 1-5 retail search classes (GENERATE_RETAIL_SEARCH_PARAMS)
  for each bucket, in Backend's order asserted -> independent -> core -> pivotal:
      search           patents: the CASE keywords on Free Patents Online + Google Patents (same keywords for
                       every bucket); products: each retail class. Hits of earlier buckets are not repeated.
      compare          every candidate found (up to SIMILARITY["max_candidates"]) against the bucket's claims
                       with PRODUCT_INFRINGEMENT_ANALYZER
      save_bucket      (code only) candidates with matches -> infringements; bucket flag "Completed"
  save_results         (code only) scores refreshed, infringement_details written

State between steps lives in _STATE inside the MCP server process (like fetch_by_id's _LAST_FETCH): the model
only sees short summaries. Every function returns a JSON-ready dict. There is no code fallback for LLM steps:
an LLM failure is an error (the local model is tried first, then Gemini; see ai_workflow/fallback.py).
"""
from __future__ import annotations

import hashlib
import sys
from datetime import datetime
from typing import Any, Optional

from settings import SIMILARITY
from src.analysis import claims as claim_lib
from src.analysis.infringement_score_filters import filter_infringement_entry, filter_similar_claims
from src.analysis.schemas import ALLOWED_CLAIM_TYPES

CATEGORIES = ("patent", "product")
BUCKET_ORDER = claim_lib.BUCKETS                   # asserted, independent, core, pivotal (Backend order)
_STATE: dict[str, dict[str, Any]] = {}


def log(message: str) -> None:
    print(f"[similarity] {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _cases():
    from src.structures import cases as case_lib     # imported late: needs the database settings
    return case_lib


def _get_case(case_id: str) -> dict:
    case = _cases().get_case_by_id(case_id, apply_infringement_filters=False)
    if case is None:
        raise LookupError(f"Case {case_id} not found")
    return case


def _state(case_id: str) -> dict:
    return _STATE.setdefault(case_id, {"prepared": {c: False for c in CATEGORIES}, "buckets": [],
                                       "patent": {}, "product": {}, "retail_params": []})


def _bucket_state(case_id: str, category: str, bucket: str) -> dict:
    return _state(case_id)[category].setdefault(bucket, {
        "searches": 0, "candidates": {}, "compared": set(), "results": {}, "errors": [], "search_note": "",
        "saved": False, "saved_ids": [], "failed": "", "warnings": []})


def _check_bucket(bucket: str) -> str:
    bucket = (bucket or "").strip().lower().removesuffix("_claim").removesuffix("_claims")
    if bucket not in BUCKET_ORDER:
        raise ValueError(f"bucket must be one of {', '.join(BUCKET_ORDER)} (got {bucket!r})")
    return bucket


def _need_prepared(case_id: str, category: str) -> dict:
    if not _state(case_id)["prepared"][category]:
        raise RuntimeError("Call prepare_case_for_analysis first.")
    return _get_case(case_id)


def _model(task: str):
    from ai_workflow.model_manager import model_manager
    return model_manager.get_model_for_task(task)


def _model_name(task: str) -> str:
    from ai_workflow.model_manager import model_manager
    choice = model_manager.task_choices.get(task)
    return f"{choice.key}{' (degraded)' if choice.degraded else ''}" if choice else "?"


def bucket_counts(case_claims) -> dict:
    return {b: len(claim_lib.bucket_entries(case_claims, b)) for b in BUCKET_ORDER}


def _set_bucket_flag(case_id: str, category: str, bucket: str, value: str) -> None:
    kwargs = {f"{bucket}_bucket": value}
    if bucket == "asserted":
        kwargs["generic_bucket"] = value
    _cases().update_infringement_analysis_status(case_id, update_type=category, **kwargs)


def current_bucket(case_id: str, category: str) -> Optional[str]:
    """The bucket being worked on: the first one (Backend order) that has claims and is not saved yet."""
    st = _state(case_id)
    for bucket in st["buckets"]:
        if not _bucket_state(case_id, category, bucket)["saved"]:
            return bucket
    return None


def _check_order(case_id: str, category: str, bucket: str) -> None:
    """Backend works through the buckets one after the other; a bucket is finished when it is saved."""
    current = current_bucket(case_id, category)
    if current is None:
        raise RuntimeError(f"Every {category} bucket is already finished.")
    if bucket != current:
        raise RuntimeError(f"Finish the {current} bucket first (order: {', '.join(_state(case_id)['buckets'])}). "
                           f"Search it, then compare all its candidates.")


def is_isolated(case: dict) -> bool:
    """True when the case's claims carry Backend's claim isolation (by an LLM at fetch, or sent typed)."""
    labelled_by = str(case.get("claims_labelled_by") or "")
    if labelled_by.startswith("llm") or labelled_by == "request body":
        return True
    claims = case.get("claims")
    if isinstance(claims, list):
        return bool(claims)                        # a plain list is Backend's "generic" search: no types needed
    return (labelled_by != "rules" and isinstance(claims, dict) and bool(claims)
            and all(isinstance(c, dict) and c.get("claim_type") in ALLOWED_CLAIM_TYPES for c in claims.values()))


def owners_of(case: dict, overrides: Optional[dict] = None) -> list[str]:
    """Backend: request owners, else case owners, else current assignee + applicant + inventors."""
    overrides = overrides or {}
    owners = overrides.get("owners") or case.get("owners") or []
    if not owners:
        owners = list(case.get("current_assignee") or [])
        if case.get("applicant"):
            owners.append(case["applicant"])
        owners += list(case.get("inventors") or [])
    return list(dict.fromkeys(o.strip() for o in owners if isinstance(o, str) and o.strip()))


# ---------------------------------------------------------------------------
# 1. prepare (Backend start_live_similarity_analysis_for_case + the start of each analysis thread)
# ---------------------------------------------------------------------------
def prepare_case(case_id: str, overrides: Optional[dict] = None, category: str = "patent") -> dict:
    """Group the claims into the 4 buckets by the types given at fetch, and read keywords, owners and
    country (request body first, like Backend). Resets this category's flags; empty buckets are flagged
    "Error: No ... claims provided" like Backend. For products, the LLM also writes the retail search
    classes (Backend GENERATE_RETAIL_SEARCH_PARAMS); if it fails, the product phase fails (no fallback)."""
    if category not in CATEGORIES:
        raise ValueError("category must be patent or product")
    overrides = overrides or {}
    case = _get_case(case_id)
    update: dict[str, Any] = {}

    claims = overrides.get("claims") or case.get("claims")
    search_type = "bucketed"
    if isinstance(claims, list):
        # Backend: a plain list of claims (request body or old case) is the "generic" search: all asserted
        texts = claim_lib.claims_to_strings(claims)
        claims = {str(i): {"documented_claim": t, "market_language_claim": t, "claim_type": "asserted_claim",
                           "features": [], "claim_number": i + 1} for i, t in enumerate(texts)}
        search_type = "generic"
        if overrides.get("claims"):
            update.update(claims=claims, claims_labelled_by="request body")
    elif overrides.get("claims"):
        update["claims"] = claims
        update["claims_labelled_by"] = "request body"
    elif not is_isolated(case):
        raise RuntimeError("The claims of this case have no claim isolation yet (they were labelled by rules). "
                           "Fetch the patent again, or run: python -m src.structures.patent_case --relabel --write")
    if not claims:
        raise ValueError("Claims are required")

    keywords = [k.strip() for k in (overrides.get("keywords") or case.get("keywords") or [])
                if isinstance(k, str) and k.strip()]
    if not keywords:
        raise ValueError("Keywords are required")
    owners = owners_of(case, overrides)
    if not owners:
        raise ValueError("Owners are required")
    country = overrides.get("country") or case.get("country") or claim_lib.country_from_id(case_id)
    title = case.get("title") or ""
    update.update({"keywords": keywords, "owners": owners, "country": country,
                   "analysis_prepared_at": datetime.now()})
    _cases().update_case(case_id, update)

    counts = bucket_counts(claims)
    _cases().update_infringement_analysis_status(case_id, update_type=category, reset_flags=True)
    for bucket, n in counts.items():
        if n == 0:
            _set_bucket_flag(case_id, category, bucket, f"Error: No {bucket} claims provided")

    st = _state(case_id)
    st.update(buckets=[b for b in BUCKET_ORDER if counts[b] > 0], title=title, keywords=keywords, owners=owners,
              country=country, search_type=search_type)
    result = {"success": True, "case_id": case_id, "category": category, "title": title, "keywords": keywords,
              "owners": owners, "country": country, "claims_total": len(claims), "claims_per_bucket": counts,
              "buckets_to_analyse": st["buckets"], "search_type": search_type,
              "labelled_by": update.get("claims_labelled_by") or case.get("claims_labelled_by") or ""}

    if category == "product":
        from src.analysis.llm_tasks import generate_retail_search_params
        reference = []
        for bucket in st["buckets"]:
            reference += [e["text"] for e in claim_lib.bucket_entries(claims, bucket, flag="original")]
            reference += [e["text"] for e in claim_lib.bucket_entries(claims, bucket, flag="market")]
        params = generate_retail_search_params(_model("claim_extraction"), title, keywords,
                                               list(dict.fromkeys(reference)), owners)
        st["retail_params"] = [p.model_dump() for p in params.params]
        result["retail_search_classes"] = [{"title": p["retail_title"], "keywords": p["retail_keywords"]}
                                           for p in st["retail_params"]]
    if category == "patent":
        from src.analysis.patent_search import reset_search_state
        reset_search_state()                       # a new analysis searches again
    st["prepared"][category] = True
    return result


# ---------------------------------------------------------------------------
# 2. patents (Backend searchPatentSources)
# ---------------------------------------------------------------------------
def _known(case_id: str, case: dict, category: str) -> tuple[list[str], list[str]]:
    """Ids and titles a search must not return again (Backend ids_to_avoid / titles_to_avoid): the reference
    case, the case's excluded ids/titles, earlier infringements, and hits of earlier buckets in this run."""
    ids = [case_id] + [str(i) for i in case.get("excluded_case_ids") or []]
    titles = [case.get("title") or ""] + [str(t) for t in case.get("excluded_case_titles") or []]
    for inf in case.get("infringements") or []:
        if isinstance(inf, dict) and bool(inf.get("product_id")) == (category == "product"):
            ids.append(str(inf.get("case_id") or inf.get("product_id") or ""))
            titles.append(str(inf.get("title") or inf.get("product_name") or ""))
    for bst in _state(case_id)[category].values():
        ids += list(bst["candidates"])
        titles += [str(c.get("title") or c.get("product_name") or "") for c in bst["candidates"].values()]
    return [i for i in ids if i], [t for t in titles if t]


# ---------------------------------------------------------------------------
# Every candidate is compared with ALL claims of the case, whichever bucket found it.
# The buckets still decide the order of the searches; they no longer limit the comparison.
# ---------------------------------------------------------------------------
def _claim_number(data: Any, index: int) -> int:
    try:
        return int(data.get("claim_number")) if isinstance(data, dict) and data.get("claim_number") else index + 1
    except (TypeError, ValueError):
        return index + 1


def reference_batches(case: dict, flag: str = "original") -> list[list[tuple[int, str]]]:
    """All claims of the case in groups of at most SIMILARITY["reference_claims_per_call"] for one model call:
    [[(ref_claim_index, text), ...], ...]. A dependent claim always shares its group with the independent claim it
    builds on, and says so, because a candidate only matches it if it also has every element of that claim."""
    claims = case.get("claims")
    entries: dict[int, str] = {}
    for bucket in BUCKET_ORDER:
        for e in claim_lib.bucket_entries(claims, bucket, flag=flag):
            entries.setdefault(int(e["ref_claim_index"]), e["text"])
    for key, data in (claims.items() if isinstance(claims, dict) else []):   # claims without a type
        if str(key).isdigit() and isinstance(data, dict) and int(key) not in entries:
            text = (data.get("market_language_claim") if flag == "market" else "") or data.get("documented_claim")
            if isinstance(text, str) and text.strip():
                entries[int(key)] = text.strip()
    if not entries:
        return []
    raw = claims if isinstance(claims, dict) else {}
    by_number = {_claim_number(raw.get(str(i)), i): i for i in entries}
    parent: dict[int, int] = {}
    for i in entries:
        documented = (raw.get(str(i)) or {}).get("documented_claim") if raw else entries[i]
        p = by_number.get(claim_lib.parent_claim(documented or entries[i]) or -1)
        if p is not None and p != i:
            parent[i] = p

    def root(i: int) -> int:
        seen = set()
        while i in parent and i not in seen:
            seen.add(i)
            i = parent[i]
        return i
    families: dict[int, list[int]] = {}
    for i in sorted(entries):
        families.setdefault(root(i), []).append(i)

    size = max(2, int(SIMILARITY.get("reference_claims_per_call") or 6))
    chunks: list[list[int]] = []
    for top, members in families.items():
        rest = [m for m in members if m != top]
        if not rest:
            chunks.append([top])
        for start in range(0, len(rest), size - 1):
            chunks.append([top] + rest[start:start + size - 1])
    batches, current = [], []
    for chunk in chunks:                         # small families share a call
        if current and len(current) + len(chunk) > size:
            batches.append(current)
            current = []
        current += chunk

    if current:
        batches.append(current)

    def text_of(i: int) -> str:
        if i in parent:
            return f"(includes every element of [index={parent[i]}]) {entries[i]}"
        return entries[i]
    return [[(i, text_of(i)) for i in batch] for batch in batches]


def compare_with_all_claims(llm, batches: list, flag: str, candidate_claims: list[str], source: str, url: str,
                            candidate_kind: str = "patent claims") -> tuple[list[dict], list[int], list[str]]:
    """Compare one candidate with every group of reference claims.
    Returns (matches, reference indices that were checked, errors of groups that failed). Raises when no group
    could be compared, so the candidate is reported as failed instead of "no match"."""
    from src.analysis.llm_tasks import compare_claims

    best: dict[tuple, dict] = {}
    checked: set[int] = set()
    errors: list[str] = []
    for batch in batches:
        try:
            items = compare_claims(llm, [t for _, t in batch], [i for i, _ in batch], flag, candidate_claims,
                                   source, url, candidate_kind=candidate_kind)
        except Exception as exc:  # noqa: BLE001 - the other groups are still compared; reported below
            errors.append(f"claims {[i + 1 for i, _ in batch]}: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        checked.update(i for i, _ in batch)
        for item in items:                       # an independent claim can be in two groups: keep the best
            key = (int(item["ref_claim_index"]), item["claim"])
            if key not in best or item["similarity_score"] > best[key]["similarity_score"]:
                best[key] = item
    if not checked:
        raise RuntimeError(errors[0] if errors else "no reference claims to compare")
    return list(best.values()), sorted(checked), errors


def _comparison_note(bst: dict, pid: str, batches: list, checked: list[int], errors: list[str]) -> dict:
    """What was compared, stored with the candidate, so "no match" and "not checked" are never confused."""
    every = sorted(i for batch in batches for i, _ in batch)
    unchecked = [i for i in every if i not in checked]
    if errors:
        bst["warnings"].append(f"{pid}: claims {[i + 1 for i in unchecked]} could not be compared ({errors[0][:150]})")
    return {"checked_ref_claims": checked, "unchecked_ref_claims": unchecked}


def search_patents(case_id: str, bucket: str, extra_keywords: Optional[list] = None) -> dict:
    from src.analysis.patent_search import search_candidates
    from src.analysis.shortlist import rank_candidates

    bucket = _check_bucket(bucket)
    case = _need_prepared(case_id, "patent")
    _check_order(case_id, "patent", bucket)
    bst = _bucket_state(case_id, "patent", bucket)
    if bst["searches"] > SIMILARITY["search_retries"]:
        return {"success": False, "bucket": bucket,
                "error": f"Search limit reached for this bucket ({bst['searches']} searches)."}
    room = SIMILARITY["max_candidates"] - len(bst["candidates"])
    if room <= 0:
        return {"success": False, "bucket": bucket,
                "error": f"This bucket already has {len(bst['candidates'])} candidates (the maximum)."}
    if bst["searches"] == 0:
        _set_bucket_flag(case_id, "patent", bucket, "Started")

    # Backend: the CASE keywords, the same for every bucket. A second search may add the model's keywords.
    extra = [k.strip() for k in (extra_keywords or []) if isinstance(k, str) and k.strip()] if bst["searches"] else []
    keywords = list(dict.fromkeys(k.lower() for k in extra + list(case.get("keywords") or [])))
    known_ids, known_titles = _known(case_id, case, "patent")
       # fetch a larger pool, then keep the candidates whose claims are closest to this bucket's claims
    pool = room * SIMILARITY.get("candidate_pool", 2)
    candidates, stats = search_candidates(keywords, case.get("country") or "", known_ids, known_titles, pool)
    ref_texts, _ = claim_lib.normalize_reference_claim_entries(
        claim_lib.bucket_entries(case.get("claims"), bucket, flag="original"))
    stats["pool"] = len(candidates)
    candidates = rank_candidates(ref_texts, candidates, room)
   # candidates, stats = search_candidates(keywords, case.get("country") or "", known_ids, known_titles, room)
    bst["searches"] += 1
    bst["warnings"] += list(dict.fromkeys(stats.get("source_errors") or []))
    for cand in candidates:
        bst["candidates"][cand["_id"]] = cand
    bst["search_note"] = f"keywords: {', '.join(keywords[:12])}"
    return {"success": True, "bucket": bucket, "searches_used": bst["searches"],
            "searches_left": SIMILARITY["search_retries"] + 1 - bst["searches"],
            "keywords_used": keywords[:12], "stats": stats, "new_candidates": len(candidates),
            "candidates_in_bucket": len(bst["candidates"]),
            "candidates": [{"id": c["_id"], "title": c["title"][:140], "claims": len(c["claims"]),
                            "abstract": c["abstract"][:200]} for c in candidates]}


def compare_patents(case_id: str, bucket: str, candidate_ids: list, quality: str = "thorough") -> dict:
    from src.analysis.shortlist import shortlist_claims

    bucket = _check_bucket(bucket)
    case = _need_prepared(case_id, "patent")
    _check_order(case_id, "patent", bucket)
    bst = _bucket_state(case_id, "patent", bucket)
    batches = reference_batches(case, "original")             # ALL claims of the case, not only this bucket's
    texts = [t for batch in batches for _, t in batch]
    if not texts:
        return {"success": False, "error": "The case has no claims."}
    ids = [str(i).strip().upper() for i in candidate_ids or [] if str(i).strip()]
    unknown = [i for i in ids if i not in bst["candidates"]]
    ids = [i for i in ids if i in bst["candidates"] and i not in bst["compared"]][:SIMILARITY["max_compare_per_call"]]
    if not ids:
        return {"success": False, "error": "No new candidate ids to compare. Use ids from search_similar_patents.",
                "unknown_ids": unknown, "already_compared": sorted(bst["compared"])}
    task = "claim_comparison_fast" if quality == "fast" else "claim_comparison"
    llm = _model(task)
    rows = []
    for pid in ids:
        cand = bst["candidates"][pid]
        try:
            similar, checked, errors = compare_with_all_claims(
                llm, batches, "original", shortlist_claims(texts, cand["claims"]), cand["source"], cand["url"])
            similar = filter_similar_claims(similar)
            entry = {k: cand[k] for k in ("title", "abstract", "url", "source", "country", "owners", "case_id")}
            # no "infringements" key: scorer.py fills it (cases._can_serve_chart_from_stored_scores)
            # search_bucket: the bucket that FOUND the candidate; it was compared with every claim
            entry.update(claims=cand["claims"], similar_claims=similar,
                         search_bucket=bucket, _id=f"patent_{pid}_{datetime.now():%Y%m%d%H%M%S}",
                         **_comparison_note(bst, pid, batches, checked, errors))
            bst["results"][pid] = entry
            best = max((s["similarity_score"] for s in similar), default=0.0)
            rows.append({"id": pid, "matches": len(similar), "best_score": round(best, 2)})
        except Exception as exc:  # noqa: BLE001 - Backend: one bad candidate must not stop the others
            bst["errors"].append(f"{pid}: {type(exc).__name__}: {exc}")
            rows.append({"id": pid, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        bst["compared"].add(pid)
    left = [i for i in bst["candidates"] if i not in bst["compared"]]
    return {"success": True, "bucket": bucket, "model": _model_name(task), "results": rows,
            "not_compared_yet": left[:20], "unknown_ids": unknown}


# ---------------------------------------------------------------------------
# 3. products (Backend searchProductSources, once per retail search class)
# ---------------------------------------------------------------------------
def _product_id(url: str) -> str:
    from src.analysis.product_search import host_of
    return f"{host_of(url).replace('.', '-')}-{hashlib.sha1(url.encode()).hexdigest()[:8]}".upper()


def search_products(case_id: str, bucket: str) -> dict:
    from src.analysis.llm_tasks import extract_product_features
    from src.analysis.product_search import fetch_page_text, find_product_pages
    from src.analysis.product_evidence import assess, rank_hits

    bucket = _check_bucket(bucket)
    case = _need_prepared(case_id, "product")
    _check_order(case_id, "product", bucket)
    entries = claim_lib.bucket_entries(case.get("claims"), bucket, flag="original") + \
        claim_lib.bucket_entries(case.get("claims"), bucket, flag="market")
    bst = _bucket_state(case_id, "product", bucket)
    if bst["searches"] > SIMILARITY["search_retries"]:
        return {"success": False, "bucket": bucket, "error": "Search limit reached for this bucket."}
    room = SIMILARITY["max_products"] - len(bst["candidates"])
    if room <= 0:
        return {"success": False, "bucket": bucket, "error": "This bucket already has the maximum of products."}
    if bst["searches"] == 0:
        _set_bucket_flag(case_id, "product", bucket, "Started")

    features = []
    for e in entries:
        features += e.get("features") or [e["text"]]
    features = list(dict.fromkeys(features))
    owners = list(case.get("owners") or [])
    _known_ids, _titles = _known(case_id, case, "product")
    known_urls = {p["product_url"] for b in _state(case_id)["product"].values() for p in b["candidates"].values()}
    known_urls |= {str(i.get("product_url") or "") for i in case.get("infringements") or [] if isinstance(i, dict)}
    llm = _model("claim_extraction")
    found, skipped, links, how_found = [], 0, 0, []
    for param in _state(case_id)["retail_params"]:          # Backend: one product search per retail class
        if len(found) >= room:
            break
        hits, how = find_product_pages(param["retail_title"], features, param["retail_keywords"], owners, room)
        hits = rank_hits(hits, features)
        how_found.append(f"{param['retail_title']}: {how}")
        links += len(hits)
        for hit in hits:
            if len(found) >= room:
                break
            if hit["url"] in known_urls:
                continue
            text = fetch_page_text(hit["url"])
            details = extract_product_features(llm, text, hit["url"], case.get("title") or "", features) if text else None
            if details is None:
                skipped += 1
                continue
            ev = assess(llm, details.product_name, hit["url"], features, text)
            log(f"evidence {ev['supported']}/{ev['total']} ({ev['coverage']:.0%}) {ev['availability']} -> {ev['status']}: {hit['url']}")
            if ev["availability"] == "discontinued" or (SIMILARITY.get("drop_unsupported_products", False)
                                                         and ev["status"] == "rejected"):
                skipped += 1
                continue
            pid = _product_id(hit["url"])
            bst["candidates"][pid] = {"product_id": pid, "product_name": details.product_name,
                                      "product_url": hit["url"], "source": hit.get("seller") or hit["found_by"],
                                      "retail_class": param["retail_title"], "claims": details.features,
                                      "evidence": {k: ev[k] for k in ("coverage", "supported", "total", "availability", "status", "note")}}
            known_urls.add(hit["url"])
            found.append(pid)
    bst["searches"] += 1
    return {"success": True, "bucket": bucket, "found_with": how_found, "links_checked": links,
            "not_a_product_page": skipped,
            "products": [{"id": p, "name": bst["candidates"][p]["product_name"][:120],
                          "url": bst["candidates"][p]["product_url"],
                          "features": len(bst["candidates"][p]["claims"])} for p in found]}


def compare_products(case_id: str, bucket: str, product_ids: list, quality: str = "thorough") -> dict:
    bucket = _check_bucket(bucket)
    case = _need_prepared(case_id, "product")
    _check_order(case_id, "product", bucket)
    bst = _bucket_state(case_id, "product", bucket)
    batches = reference_batches(case, "market")               # ALL claims of the case, not only this bucket's
    texts = [t for batch in batches for _, t in batch]
    ids = [str(i).strip().upper() for i in product_ids or [] if str(i).strip()]
    unknown = [i for i in ids if i not in bst["candidates"]]
    ids = [i for i in ids if i in bst["candidates"] and i not in bst["compared"]][:SIMILARITY["max_compare_per_call"]]
    if not ids or not texts:
        return {"success": False, "error": "No new product ids to compare. Use ids from search_products.",
                "unknown_ids": unknown}
    task = "claim_comparison_fast" if quality == "fast" else "claim_comparison"
    llm = _model(task)
    rows = []
    for pid in ids:
        prod = bst["candidates"][pid]
        try:
            similar, checked, errors = compare_with_all_claims(
                llm, batches, "market", prod["claims"], prod["source"], prod["product_url"],
                candidate_kind="product features")
            similar = filter_similar_claims(similar)
            bst["results"][pid] = {**prod, "similar_claims": similar, "search_bucket": bucket,
                                   "_id": f"product_{pid}_{datetime.now():%Y%m%d%H%M%S}",
                                   **_comparison_note(bst, pid, batches, checked, errors)}
            rows.append({"id": pid, "matches": len(similar),
                         "best_score": round(max((s["similarity_score"] for s in similar), default=0.0), 2)})
        except Exception as exc:  # noqa: BLE001
            bst["errors"].append(f"{pid}: {type(exc).__name__}: {exc}")
            rows.append({"id": pid, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        bst["compared"].add(pid)
    return {"success": True, "bucket": bucket, "model": _model_name(task), "results": rows,
            "not_compared_yet": [i for i in bst["candidates"] if i not in bst["compared"]], "unknown_ids": unknown}


# ---------------------------------------------------------------------------
# 4. progress + saving (saving is called by the agent code, never by the model)
# ---------------------------------------------------------------------------
def progress(case_id: str) -> dict:
    """What has been done per category and bucket (the agent uses it to decide the calls it must make)."""
    st = _state(case_id)
    out: dict[str, Any] = {"prepared": dict(st["prepared"]), "buckets": list(st["buckets"])}
    for category in CATEGORIES:
        out[category] = {"current_bucket": current_bucket(case_id, category) if st["prepared"][category] else None}
        for b, s in st[category].items():
            out[category][b] = {"searches": s["searches"], "candidates": len(s["candidates"]),
                                "compared": len(s["compared"]),
                                "not_compared": [i for i in s["candidates"] if i not in s["compared"]],
                                "with_matches": sum(1 for r in s["results"].values() if r.get("similar_claims")),
                                "saved": s["saved"]}
    return out


def save_bucket(case_id: str, category: str, bucket: str) -> dict:
    """Backend, after each bucket: every compared candidate with at least one match becomes an infringement
    (infringements collection + case.infringements), the case's infringement_sources are updated, and the
    bucket flag becomes "Completed". Candidates without matches are not saved."""
    from src.structures import infringements as infringement_lib

    if category not in CATEGORIES:
        raise ValueError("category must be patent or product")
    bucket = _check_bucket(bucket)
    case_lib = _cases()
    bst = _bucket_state(case_id, category, bucket)
    if bst["saved"]:
        return {"success": True, "category": category, "bucket": bucket, "saved": 0, "already_saved": True}
    not_compared = len(bst["candidates"]) - len(bst["results"])
    if bst["candidates"] and not bst["results"]:
        # nothing was really compared: this must never look like "no matches"
        reason = f"none of the {len(bst['candidates'])} candidates could be compared"
        if bst["errors"]:
            reason += f" ({bst['errors'][0][:200]})"
        return skip_bucket(case_id, category, bucket, reason)
    if not_compared:
        bst["warnings"].append(f"{not_compared} of {len(bst['candidates'])} candidates could not be compared")
    saved, no_match, errors = [], 0, []
    for entry in bst["results"].values():
        if not entry.get("similar_claims"):
            no_match += 1
            continue
        entry = filter_infringement_entry(dict(entry))
        created = infringement_lib.create_infringement(dict(entry), parent_case_id=case_id)
        if created.get("success"):
            bst["saved_ids"].append(created["infringement_id"])
            saved.append(entry)
        else:
            errors.append(created.get("message", "create_infringement failed"))
    if saved:
        case_lib.update_infringements(case_id, saved)
        if category == "patent":                    # Backend: infringement_sources of the saved patents
            case = _get_case(case_id)
            sources = set(case.get("infringement_sources") or []) | {e.get("source", "") for e in saved}
            case_lib.update_case(case_id, {"infringement_sources": sorted(s for s in sources if s)})
    if errors:
        bst["warnings"].append(f"{len(errors)} matches could not be saved ({errors[0][:150]})")
    bst["saved"] = True
    _set_bucket_flag(case_id, category, bucket, "Completed")
    return {"success": not errors, "category": category, "bucket": bucket, "saved": len(saved),
            "without_matches": no_match, "candidates": len(bst["candidates"]), "errors": errors[:5],
            "candidate_errors": bst["errors"][:5]}


def skip_bucket(case_id: str, category: str, bucket: str, reason: str = "") -> dict:
    """A bucket whose search failed every time: nothing to compare or save. The bucket flag becomes
    "Error: <reason>" (Backend marks a failed bucket the same way) and the next bucket can start."""
    if category not in CATEGORIES:
        raise ValueError("category must be patent or product")
    bucket = _check_bucket(bucket)
    bst = _bucket_state(case_id, category, bucket)
    if bst["saved"]:
        return {"success": True, "category": category, "bucket": bucket, "already_saved": True}
    if bst["results"]:
        return save_bucket(case_id, category, bucket)
    bst["saved"] = True
    reason = (reason or "the search failed").strip()[:300]
    bst["failed"] = reason
    _set_bucket_flag(case_id, category, bucket, f"Error: {reason}")
    return {"success": True, "category": category, "bucket": bucket, "skipped": True, "reason": reason}


def save_results(case_id: str, category: str) -> dict:
    """Backend, after the last bucket: refresh the similarity scores (scorer.py) and write
    infringement_details (ids per bucket, search keywords, claim type). Buckets are saved by save_bucket."""
    if category not in CATEGORIES:
        raise ValueError("category must be patent or product")
    case_lib = _cases()
    st = _state(case_id)
    for bucket in st["buckets"]:                     # anything not saved yet (the run stopped early)
        bst = _bucket_state(case_id, category, bucket)
        if not bst["saved"] and (bst["results"] or bst["searches"]):
            save_bucket(case_id, category, bucket)
    score_error = None
    try:
        _chart, _p, _q, score_error = case_lib.refresh_case_infringement_scores(case_id)
    except Exception as exc:  # noqa: BLE001 - scores can be refreshed later from the API
        score_error = f"{type(exc).__name__}: {exc}"
    case = _get_case(case_id)
    labels: dict[str, int] = {}                     # match_label of each saved entry (set by the rescoring)
    for entry in case.get("infringements") or []:
        if isinstance(entry, dict) and bool(entry.get("product_id")) == (category == "product") \
                and entry.get("match_label"):
            labels[entry["match_label"]] = labels.get(entry["match_label"], 0) + 1
    ids_per_bucket = {b: list(_bucket_state(case_id, category, b)["saved_ids"]) for b in BUCKET_ORDER}
    details = dict(case.get("infringement_details") or {})
    details[f"{category}_ids"] = ids_per_bucket
    # compared with every claim, no match found: not saved as infringements, but recorded as checked
    details[f"{category}_checked_without_matches"] = {
        b: [{"id": r.get("case_id") or r.get("product_id") or pid, "title": r.get("title") or r.get("product_name"),
             "checked_ref_claims": r.get("checked_ref_claims") or []}
            for pid, r in _bucket_state(case_id, category, b)["results"].items() if not r.get("similar_claims")]
        for b in BUCKET_ORDER}
    details["search_keywords"] = case.get("keywords") or []
    details["claim_type"] = st.get("search_type", "bucketed")
    case_lib.update_case(case_id, {"infringement_details": details})
    saved = sum(len(v) for v in ids_per_bucket.values())
    without = sum(1 for b in st[category].values() for r in b["results"].values() if not r.get("similar_claims"))
    return {"success": True, "category": category, "saved": saved, "without_matches": without,
            "saved_per_bucket": {b: len(v) for b, v in ids_per_bucket.items() if v},
            "failed_buckets": {b: s["failed"] for b, s in st[category].items() if s["failed"]},
            "warnings": [f"{b}: {w}" for b, s in st[category].items() for w in s["warnings"]],
            "score_refresh": score_error or "ok", "match_labels": labels,
            "candidate_errors": [e for b in st[category].values() for e in b["errors"]][:10],
            "models": models_used()}


def models_used() -> dict:
    """The model the router chose for each task requested in THIS process (the MCP server):
    claim_extraction, claim_comparison, claim_comparison_fast, web_search (and who really answered, when the
    cloud backup was used). The orchestrator is chosen in the Flask process; controller.py merges both."""
    try:
        from ai_workflow.model_manager import model_manager
        return model_manager.get_status().get("task_choices", {})
    except Exception:  # noqa: BLE001 - reporting only; never fail a save over it
        return {}


def forget(case_id: str) -> None:
    _STATE.pop(case_id, None)
