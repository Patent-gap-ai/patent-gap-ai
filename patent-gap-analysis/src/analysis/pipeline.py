"""The similarity-analysis steps as plain functions (the MCP tools in src/mcp_tools/similarity_tools.py
wrap these; tests can call them directly).

State between steps (search results, comparisons) lives in _STATE, inside the MCP server process, the same
way fetch_by_id keeps _LAST_FETCH: the model only ever sees short summaries, never whole patents.

Every function returns a JSON-ready dict. Large lists are cut down before they are returned.
"""
from __future__ import annotations

import hashlib
import re
import sys
from datetime import datetime
from typing import Any, Optional

from settings import SIMILARITY
from src.analysis import claims as claim_lib
from src.analysis.infringement_score_filters import filter_infringement_entry, filter_similar_claims

CATEGORIES = ("patent", "product")
_STATE: dict[str, dict[str, Any]] = {}

_STOPWORDS = set("""a an the and or of for to in on at by with from into said wherein which that this
these those least one more plurality first second third device system method apparatus comprising
configured adapted claim claims user based portion data least such each further means""".split())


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
    return _STATE.setdefault(case_id, {"prepared": False, "patent": {}, "product": {}})


def _bucket_state(case_id: str, category: str, bucket: str) -> dict:
    return _state(case_id)[category].setdefault(bucket, {
        "searches": 0, "candidates": {}, "compared": set(), "results": {}, "errors": [], "search_note": ""})


def _check_bucket(bucket: str) -> str:
    bucket = (bucket or "").strip().lower().removesuffix("_claim").removesuffix("_claims")
    if bucket not in claim_lib.BUCKETS:
        raise ValueError(f"bucket must be one of {', '.join(claim_lib.BUCKETS)} (got {bucket!r})")
    return bucket


def _need_prepared(case_id: str) -> dict:
    if not _state(case_id)["prepared"]:
        raise RuntimeError("Call prepare_case_for_analysis first.")
    return _get_case(case_id)


def _model(task: str):
    from ai_workflow.model_manager import model_manager
    return model_manager.get_model_for_task(task)


def _model_name(task: str) -> str:
    from ai_workflow.model_manager import model_manager
    choice = model_manager.task_choices.get(task)
    return f"{choice.key}{' (degraded)' if choice.degraded else ''}" if choice else "?"


def _features_from_claim(text: str) -> list[str]:
    """Split a claim into its elements at ':' and ';' (cheap stand-in for Backend extract_claim_features)."""
    parts = [p.strip(" ,.") for p in re.split(r"[;:]", text or "")]
    return [p for p in parts if len(p) > 15][:12]


def _fallback_keywords(title: str, claims: list[tuple[int, str]]) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z\-]{3,}", f"{title} {claims[0][1] if claims else ''}".lower())
    seen, keywords = set(), []
    for word in words:
        if word not in _STOPWORDS and word not in seen:
            seen.add(word)
            keywords.append(word)
    return keywords[:8]


def bucket_terms(case: dict, bucket: str, limit: int = 3) -> list[str]:
    """Words that are frequent in this bucket's claims but not in the other buckets or the keywords,
    so each bucket searches a little differently (asserted keeps the plain case keywords)."""
    if bucket == "asserted":
        return []
    def words(text):
        return [w for w in re.findall(r"[a-z][a-z\-]{4,}", (text or "").lower()) if w not in _STOPWORDS]
    mine = [w for e in claim_lib.bucket_entries(case.get("claims"), bucket) for w in words(e["text"])]
    others = {w for b in claim_lib.BUCKETS if b != bucket
              for e in claim_lib.bucket_entries(case.get("claims"), b) for w in words(e["text"])}
    known = {w for k in case.get("keywords") or [] for w in str(k).lower().split()}
    counts: dict[str, int] = {}
    for w in mine:
        if w not in others and w not in known:
            counts[w] = counts.get(w, 0) + 1
    return [w for w, n in sorted(counts.items(), key=lambda kv: -kv[1]) if n >= 2][:limit]


def bucket_counts(case_claims) -> dict:
    return {b: len(claim_lib.bucket_entries(case_claims, b)) for b in claim_lib.BUCKETS}


def _set_bucket_flag(case_id: str, category: str, bucket: str, value: str) -> None:
    kwargs = {f"{bucket}_bucket": value}
    if bucket == "asserted":
        kwargs["generic_bucket"] = value
    _cases().update_infringement_analysis_status(case_id, update_type=category, **kwargs)


# ---------------------------------------------------------------------------
# 1. prepare the reference case
# ---------------------------------------------------------------------------
def prepare_case(case_id: str, overrides: Optional[dict] = None, relabel: bool = False) -> dict:
    """Make sure the case has typed claims, keywords, title, owners and country (what Backend reads).
    Claims are parsed from the fetched patent; an LLM (router task "claim_extraction") picks the claim
    types and writes market language. Without a usable LLM reply, rule-based types are used."""
    overrides = overrides or {}
    case = _get_case(case_id)
    update: dict[str, Any] = {}
    labelled_by = "existing case data"

    claims = overrides.get("claims") or case.get("claims")
    # Claims typed by rules at fetch time (claims_labelled_by "rules") are only a first draft: relabel them.
    typed = (isinstance(claims, dict) and case.get("claims_labelled_by") != "rules"
             and any(isinstance(c, dict) and c.get("claim_type") for c in claims.values()))
    rule_keywords = list(case.get("keywords") or []) if case.get("keywords_source") == "rules" else []
    keywords = overrides.get("keywords") or ([] if rule_keywords else case.get("keywords")) or []
    keywords = [k for k in keywords if isinstance(k, str) and k.strip()]
    reference = claim_lib.reference_from_fetched(case)
    title = case.get("title") or reference["title"]

    if overrides.get("claims") and isinstance(overrides["claims"], list):
        # a plain list from the request body counts as asserted claims (Backend "generic" search)
        claims = {str(i): {"documented_claim": t, "market_language_claim": t, "claim_type": "asserted_claim",
                           "features": _features_from_claim(t), "claim_number": i + 1}
                  for i, t in enumerate(claim_lib.claims_to_strings(overrides["claims"]))}
        typed = True
        labelled_by = "request body"

    if not typed or relabel:
        numbered = reference["claims"]
        if not numbered:
            raise RuntimeError("No claims found in the fetched patent data; fetch the patent again "
                               "or send claims in the request body.")
        labels = None
        try:
            from src.analysis.llm_tasks import label_reference_claims
            labels = label_reference_claims(_model("claim_extraction"), case_id, title,
                                            reference["abstract"], numbered)
            labelled_by = f"LLM {_model_name('claim_extraction')}"
        except Exception as exc:  # noqa: BLE001 - fall back to rules, never stop the analysis here
            log(f"{case_id}: claim labelling by LLM failed ({type(exc).__name__}: {exc}); using rules")
            labelled_by = "rules (LLM labelling failed)"
        by_index = {c.index: c for c in labels.claims} if labels else {}
        rule_types = claim_lib.default_claim_types(numbered)
        claims = {}
        for i, (number, text) in enumerate(numbered):     # Backend keys claims "0", "1", ...
            label = by_index.get(number)
            claim_type = (label.claim_type if label else rule_types.get(number)) or None
            claim_type = None if claim_type == "other" else claim_type
            market = (label.market_language_claim.strip() if label else "") or text
            claims[str(i)] = {"documented_claim": text, "market_language_claim": market,
                              "claim_type": claim_type, "features": _features_from_claim(text),
                              "claim_number": number}
        if labels and not title:
            title = labels.title
        if labels and not keywords:
            keywords = [k.strip() for k in labels.keywords if k.strip()][:10]
            update["keywords_source"] = "llm"
        update["claims"] = claims
        update["claim_features"] = {k: c["features"] for k, c in claims.items()}
        update["claims_labelled_by"] = labelled_by
    elif overrides.get("claims"):
        update["claims"] = claims

    if not keywords:
        keywords = rule_keywords or _fallback_keywords(title, reference["claims"])
    owners = overrides.get("owners") or case.get("owners") or list(case.get("current_assignee") or [])
    owners = [o.strip() for o in owners if isinstance(o, str) and o.strip()]
    country = overrides.get("country") or case.get("country") or reference["country"]

    update.update({"title": title, "keywords": keywords, "owners": owners, "country": country,
                   "abstract": case.get("abstract") or reference["abstract"],
                   "analysis_prepared_at": datetime.now()})
    _cases().update_case(case_id, update)

    counts = bucket_counts(claims)
    for category in CATEGORIES:                    # same flags as Backend: empty buckets are an error
        _cases().update_infringement_analysis_status(case_id, update_type=category, reset_flags=True)
        for bucket, n in counts.items():
            if n == 0:
                _set_bucket_flag(case_id, category, bucket, f"Error: No {bucket} claims provided")
    st = _state(case_id)
    st.update(prepared=True, title=title, keywords=keywords, owners=owners, country=country)
    return {"success": True, "case_id": case_id, "title": title, "keywords": keywords, "owners": owners,
            "country": country, "claims_total": len(claims or {}), "claims_per_bucket": counts,
            "buckets_to_analyse": [b for b, n in counts.items() if n > 0], "labelled_by": labelled_by}


# ---------------------------------------------------------------------------
# 2. patents
# ---------------------------------------------------------------------------
def search_patents(case_id: str, bucket: str, extra_keywords: Optional[list] = None) -> dict:
    from src.analysis.patent_search import search_candidates

    bucket = _check_bucket(bucket)
    case = _need_prepared(case_id)
    entries = claim_lib.bucket_entries(case.get("claims"), bucket)
    if not entries:
        return {"success": False, "bucket": bucket, "error": f"The case has no {bucket} claims."}
    bst = _bucket_state(case_id, "patent", bucket)
    if bst["searches"] > SIMILARITY["search_retries"]:
        return {"success": False, "bucket": bucket,
                "error": f"Search limit reached for this bucket ({bst['searches']} searches)."}
    _set_bucket_flag(case_id, "patent", bucket, "Started")

    extra = [k.strip() for k in (extra_keywords or []) if isinstance(k, str) and k.strip()]
    keywords = extra + bucket_terms(case, bucket) + list(case.get("keywords") or [])
    keywords = list(dict.fromkeys(k.lower() for k in keywords))
    known_ids = [case_id] + [str(i.get("case_id") or "") for i in case.get("infringements") or []
                             if isinstance(i, dict) and not i.get("product_id")]
    for other in _state(case_id)["patent"].values():   # Backend: hits of earlier buckets are not repeated
        known_ids += list(other["candidates"])
    known_titles = [case.get("title") or ""] + [str(i.get("title") or "") for i in case.get("infringements") or []
                                                if isinstance(i, dict)]
    candidates, stats = search_candidates(keywords, case.get("country") or "", known_ids, known_titles,
                                          SIMILARITY["max_candidates"])
    bst["searches"] += 1
    for cand in candidates:
        bst["candidates"][cand["_id"]] = cand
    bst["search_note"] = f"keywords: {', '.join(keywords[:12])}"
    return {"success": True, "bucket": bucket, "searches_used": bst["searches"],
            "searches_left": SIMILARITY["search_retries"] + 1 - bst["searches"],
            "keywords_used": keywords[:12], "stats": stats, "new_candidates": len(candidates),
            "candidates": [{"id": c["_id"], "title": c["title"][:140], "claims": len(c["claims"]),
                            "abstract": c["abstract"][:200]} for c in candidates]}


def compare_patents(case_id: str, bucket: str, candidate_ids: list, quality: str = "thorough") -> dict:
    from src.analysis.llm_tasks import compare_claims

    bucket = _check_bucket(bucket)
    case = _need_prepared(case_id)
    bst = _bucket_state(case_id, "patent", bucket)
    texts, indices = claim_lib.normalize_reference_claim_entries(
        claim_lib.bucket_entries(case.get("claims"), bucket, flag="original"))
    if not texts:
        return {"success": False, "error": f"The case has no {bucket} claims."}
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
            similar = compare_claims(llm, texts, indices, "original", cand["claims"], cand["source"], cand["url"])
            similar = filter_similar_claims(similar)
            entry = {k: cand[k] for k in ("title", "abstract", "url", "source", "country", "owners", "case_id")}
            # no "infringements" key: scorer.py fills it (cases._can_serve_chart_from_stored_scores)
            entry.update(claims=cand["claims"], similar_claims=similar,
                         search_bucket=bucket, _id=f"patent_{pid}_{datetime.now():%Y%m%d%H%M%S}")
            bst["results"][pid] = entry
            best = max((s["similarity_score"] for s in similar), default=0.0)
            rows.append({"id": pid, "matches": len(similar), "best_score": round(best, 2)})
        except Exception as exc:  # noqa: BLE001 - one bad candidate must not stop the others
            bst["errors"].append(f"{pid}: {type(exc).__name__}: {exc}")
            rows.append({"id": pid, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        bst["compared"].add(pid)
    left = [i for i in bst["candidates"] if i not in bst["compared"]]
    return {"success": True, "bucket": bucket, "model": _model_name(task), "results": rows,
            "not_compared_yet": left[:20], "unknown_ids": unknown}


# ---------------------------------------------------------------------------
# 3. products
# ---------------------------------------------------------------------------
def _product_id(url: str) -> str:
    from src.analysis.product_search import host_of
    return f"{host_of(url).replace('.', '-')}-{hashlib.sha1(url.encode()).hexdigest()[:8]}".upper()


def search_products(case_id: str, bucket: str) -> dict:
    from src.analysis.llm_tasks import extract_product_features
    from src.analysis.product_search import fetch_page_text, find_product_pages

    bucket = _check_bucket(bucket)
    case = _need_prepared(case_id)
    entries = claim_lib.bucket_entries(case.get("claims"), bucket, flag="market")
    if not entries:
        return {"success": False, "bucket": bucket, "error": f"The case has no {bucket} claims."}
    bst = _bucket_state(case_id, "product", bucket)
    if bst["searches"] > SIMILARITY["search_retries"]:
        return {"success": False, "bucket": bucket, "error": "Search limit reached for this bucket."}
    _set_bucket_flag(case_id, "product", bucket, "Started")

    features = []
    for e in entries:
        features += e.get("features") or [e["text"]]
    hits, how = find_product_pages(case.get("title") or "", features, list(case.get("keywords") or []),
                                   list(case.get("owners") or []), SIMILARITY["max_products"])
    bst["searches"] += 1
    known_urls = {p["product_url"] for b in _state(case_id)["product"].values() for p in b["candidates"].values()}
    known_urls |= {str(i.get("product_url") or "") for i in case.get("infringements") or [] if isinstance(i, dict)}
    llm = _model("claim_extraction")
    found, skipped = [], 0
    for hit in hits:
        if len(found) >= SIMILARITY["max_products"]:
            break
        if hit["url"] in known_urls:
            continue
        text = fetch_page_text(hit["url"])
        details = extract_product_features(llm, text, hit["url"], case.get("title") or "") if text else None
        if details is None:
            skipped += 1
            continue
        pid = _product_id(hit["url"])
        bst["candidates"][pid] = {"product_id": pid, "product_name": details.product_name,
                                  "product_url": hit["url"], "source": hit.get("seller") or hit["found_by"],
                                  "claims": details.features}
        known_urls.add(hit["url"])
        found.append(pid)
    return {"success": True, "bucket": bucket, "found_with": how, "links_checked": len(hits),
            "not_a_product_page": skipped,
            "products": [{"id": p, "name": bst["candidates"][p]["product_name"][:120],
                          "url": bst["candidates"][p]["product_url"],
                          "features": len(bst["candidates"][p]["claims"])} for p in found]}


def compare_products(case_id: str, bucket: str, product_ids: list, quality: str = "thorough") -> dict:
    from src.analysis.llm_tasks import compare_claims

    bucket = _check_bucket(bucket)
    case = _need_prepared(case_id)
    bst = _bucket_state(case_id, "product", bucket)
    texts, indices = claim_lib.normalize_reference_claim_entries(
        claim_lib.bucket_entries(case.get("claims"), bucket, flag="market"))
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
            similar = filter_similar_claims(compare_claims(
                llm, texts, indices, "market", prod["claims"], prod["source"], prod["product_url"],
                candidate_kind="product features"))
            bst["results"][pid] = {**prod, "similar_claims": similar, "search_bucket": bucket,
                                   "_id": f"product_{pid}_{datetime.now():%Y%m%d%H%M%S}"}
            rows.append({"id": pid, "matches": len(similar),
                         "best_score": round(max((s["similarity_score"] for s in similar), default=0.0), 2)})
        except Exception as exc:  # noqa: BLE001
            bst["errors"].append(f"{pid}: {type(exc).__name__}: {exc}")
            rows.append({"id": pid, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        bst["compared"].add(pid)
    return {"success": True, "bucket": bucket, "model": _model_name(task), "results": rows,
            "not_compared_yet": [i for i in bst["candidates"] if i not in bst["compared"]], "unknown_ids": unknown}


# ---------------------------------------------------------------------------
# 4. progress + save (called by the agent code, not by the model)
# ---------------------------------------------------------------------------
def progress(case_id: str) -> dict:
    """What has been done per category and bucket (used by the agent to decide forced calls)."""
    st = _state(case_id)
    out: dict[str, Any] = {"prepared": st["prepared"]}
    for category in CATEGORIES:
        out[category] = {b: {"searches": s["searches"], "candidates": len(s["candidates"]),
                             "compared": len(s["compared"]),
                             "not_compared": [i for i in s["candidates"] if i not in s["compared"]],
                             "with_matches": sum(1 for r in s["results"].values() if r.get("similar_claims"))}
                         for b, s in st[category].items()}
    return out


def save_results(case_id: str, category: str) -> dict:
    """Store every compared candidate that has at least one match: one document in the infringements
    collection, the same entry pushed onto case.infringements, then recompute the similarity scores
    (scorer.py) and record which ids came from which bucket (Backend _merge_infringement_details)."""
    from src.structures import infringements as infringement_lib

    if category not in CATEGORIES:
        raise ValueError("category must be patent or product")
    case_lib = _cases()
    st = _state(case_id)
    saved, no_match, errors, ids_per_bucket = [], 0, [], {}
    for bucket, bst in st[category].items():
        ids_per_bucket[bucket] = []
        for entry in bst["results"].values():
            if not entry.get("similar_claims"):
                no_match += 1
                continue
            entry = filter_infringement_entry(dict(entry))
            created = infringement_lib.create_infringement(dict(entry), parent_case_id=case_id)
            if created.get("success"):
                ids_per_bucket[bucket].append(created["infringement_id"])
                saved.append(entry)
            else:
                errors.append(created.get("message", "create_infringement failed"))
        if bst["compared"]:
            _set_bucket_flag(case_id, category, bucket, "Completed")
        elif bst["searches"]:
            _set_bucket_flag(case_id, category, bucket, "Completed (no candidates)")
    if saved:
        case_lib.update_infringements(case_id, saved)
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
    details = dict(case.get("infringement_details") or {})
    details[f"{category}_ids"] = {**(details.get(f"{category}_ids") or {}), **ids_per_bucket}
    details["search_keywords"] = case.get("keywords") or []
    details["claim_type"] = "bucketed"
    update = {"infringement_details": details}
    if category == "patent":
        update["infringement_sources"] = sorted({e.get("source", "") for e in saved if e.get("source")})
    case_lib.update_case(case_id, update)
    return {"success": not errors, "category": category, "saved": len(saved), "without_matches": no_match,
            "errors": errors[:5], "score_refresh": score_error or "ok", "match_labels": labels,
            "candidate_errors": [e for b in st[category].values() for e in b["errors"]][:10],
            "models": models_used()}


def models_used() -> dict:
    """The model the router chose for each task requested in THIS process (the MCP server):
    claim_extraction, claim_comparison, claim_comparison_fast, web_search. The orchestrator is chosen in
    the Flask process; controller.py merges both into the case's analysis_models."""
    try:
        from ai_workflow.model_manager import model_manager
        return model_manager.get_status().get("task_choices", {})
    except Exception:  # noqa: BLE001 - reporting only; never fail a save over it
        return {}


def forget(case_id: str) -> None:
    _STATE.pop(case_id, None)