"""Bridge from the analysis stage to memory (Chroma + Mongo). Called once, after an analysis run saved its results.

Reads the case's `infringements` list (written by pipeline.save_results + scorer) and remembers:
  * every patent / product the analysis found      -> remember_candidates   (kind "patent" / "product")
  * every scored claim-vs-candidate pair           -> save_finding          (kind "finding", status "suggestion")
Never raises: a memory problem must not break the analysis.
"""
from __future__ import annotations

import re

from memory import chromaDb


def _norm(text) -> str:
    return " ".join(str(text or "").lower().split())


def save_analysis_results(user_id: str, case_id: str, entries: list, claim_numbers: dict | None = None) -> dict:
    """entries: the case's infringements list. claim_numbers: {claim text: claim number} (optional)."""
    out = {"candidates": 0, "findings": 0}
    try:
        nums = {_norm(t): str(n) for t, n in (claim_numbers or {}).items()}
        by_kind = {"product": [], "patent": []}
        for e in entries or []:
            if not isinstance(e, dict):
                continue
            kind = "product" if e.get("product_id") else "patent"
            name = str(e.get("title") or e.get("product_name") or e.get("product_id") or e.get("case_id") or "unknown")
            url = str(e.get("url") or e.get("product_url") or "")
            found = [c for c in (e.get("claims") or []) if isinstance(c, str)]
            rows = [r for r in (e.get("infringements") or []) if isinstance(r, dict)
                    and isinstance(r.get("calculated_similarity_score"), (int, float))]
            if not found and not rows:
                continue   # nothing useful to remember about this entry
            by_kind[kind].append({"name": name, "text": f"{name}. " + " ".join(found), "url": url})
            why = {_norm(s.get("claim")): s.get("justification", "")                  # the model's reason, if any
                   for s in (e.get("similar_claims") or []) if isinstance(s, dict)}
            best = {}                    # one finding per (our claim, this candidate): keep the highest score
            for row in rows:
                ref = str(row.get("ref_claim", ""))
                label = nums.get(_norm(ref)) or re.sub(r"\s+", " ", ref)[:40] or "?"
                if label not in best or row["calculated_similarity_score"] > best[label]["calculated_similarity_score"]:
                    best[label] = row
            for label, row in best.items():
                claim = str(row.get("claim", ""))
                evidence = f"{why.get(_norm(claim), '')} | {claim}".strip(" |")
                r = chromaDb.save_finding(user_id, case_id, label, name, row["calculated_similarity_score"],
                                          evidence, url)
                out["findings"] += 1 if r.get("ok") else 0
        for kind, items in by_kind.items():
            if items:
                out["candidates"] += chromaDb.remember_candidates(user_id, case_id, kind, items)
    except Exception as ex:  # noqa: BLE001
        print(f"[memory] could not save analysis results for {case_id}: {type(ex).__name__}: {ex}", flush=True)
    return out


def save_case_analysis(case_id: str) -> dict:
    """Read the case from Mongo and remember its analysis. Call this after the analysis saved its results."""
    try:
        case_id = case_id.strip().upper()
        case = chromaDb.get_case(case_id) or {}
        numbers = {}
        for c in (case.get("claims") or {}).values():          # {"0": {documented_claim, market_language_claim, claim_number}}
            if isinstance(c, dict) and c.get("claim_number") is not None:
                for key in ("documented_claim", "market_language_claim"):
                    if c.get(key):
                        numbers[c[key]] = c["claim_number"]
        return save_analysis_results(case.get("created_by", ""), case_id, case.get("infringements") or [], numbers)
    except Exception as ex:  # noqa: BLE001
        print(f"[memory] could not read case {case_id} for memory: {type(ex).__name__}: {ex}", flush=True)
        return {"candidates": 0, "findings": 0}
