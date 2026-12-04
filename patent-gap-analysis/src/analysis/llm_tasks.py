"""The LLM steps of the analysis. Each function takes a model handle chosen by the router
(model_manager.get_model_for_task), so the same code runs on Ollama or Gemini.

Replaces these Backend Gemini() calls:
    extract_claims / extract_documented_claims / extract_patent_metadata  -> label_reference_claims
    analyze_product_infringements (patents and products)                  -> compare_claims
    get_product_details                                                   -> extract_product_features
    perform_google_search_from_claims (grounded)                          -> grounded_product_search
"""
from __future__ import annotations

import difflib
from typing import Optional

from ai_workflow.llm_clients import parse_json_reply
from ai_workflow.llm_json import LLMJsonError, ask_json
from src.analysis.claims import parent_claim
from src.analysis.prompts import (
    GROUNDED_PRODUCT_SEARCH,
    PRODUCT_FEATURE_EXTRACTOR,
    PRODUCT_INFRINGEMENT_ANALYZER,
    REFERENCE_CLAIM_LABELLER,
)
from src.analysis.schemas import (
    ProductFeatures,
    ProductHitList,
    ProductSimilarityClaimList,
    ReferenceCaseLabels,
)

MAX_CLAIM_CHARS = 1200          # one claim in a prompt
MAX_CANDIDATE_CLAIMS = 20       # candidate claims sent per comparison
MAX_PAGE_CHARS = 12000          # product page text sent for feature extraction


def _cut(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " ..."


# ---------------------------------------------------------------------------
def label_reference_claims(llm, patent_id: str, title: str, abstract: str,
                           claims: list[tuple[int, str]]) -> ReferenceCaseLabels:
    """Claim types, market language, keywords and title for the reference patent."""
    numbers = {n for n, _ in claims}
    lines = []
    for number, text in claims:
        parent = parent_claim(text)
        tag = f" (depends on claim {parent})" if parent else " (independent)"
        lines.append(f"{number}.{tag} {_cut(text, MAX_CLAIM_CHARS)}")
    prompt = (REFERENCE_CLAIM_LABELLER
              .replace("<patent_id_replacement>", patent_id)
              .replace("<title_replacement>", title or "")
              .replace("<abstract_replacement>", _cut(abstract, 1500))
              .replace("<claims_replacement>", "\n".join(lines)))

    def check(result: ReferenceCaseLabels) -> tuple[bool, str]:
        seen = {c.index for c in result.claims}
        unknown = seen - numbers
        if unknown:
            return False, f"claim numbers {sorted(unknown)} do not exist; use only {sorted(numbers)}"
        if sum(c.claim_type == "asserted_claim" for c in result.claims) != 1:
            return False, "exactly one claim must have claim_type asserted_claim"
        if len([k for k in result.keywords if k.strip()]) < 3:
            return False, "give at least 3 keywords"
        return True, ""

    return ask_json(llm, prompt, ReferenceCaseLabels, check=check)


# ---------------------------------------------------------------------------
def compare_claims(llm, ref_texts: list[str], ref_indices: list[int], flag: str,
                   candidate_claims: list[str], source: str, url: str,
                   candidate_kind: str = "patent claims") -> list[dict]:
    """Backend analyze_product_infringements: which candidate claims resemble which reference claims.
    Returns a list of ProductSimilarityClaim dicts (can be empty)."""
    flag = flag if flag in ("market", "original") else "original"
    candidates = [_cut(c, MAX_CLAIM_CHARS) for c in candidate_claims if c and c.strip()][:MAX_CANDIDATE_CLAIMS]
    if not ref_texts or not candidates:
        return []
    allowed = {int(i) for i in ref_indices}
    tagged = [f"[index={ref_indices[i]}] {_cut(t, MAX_CLAIM_CHARS)}" for i, t in enumerate(ref_texts)]
    prompt = (PRODUCT_INFRINGEMENT_ANALYZER
              .replace("<reference_claims_replacement>", "\n".join(tagged))
              .replace("<infringing_claims_replacement>", "\n".join(f"- {c}" for c in candidates))
              .replace("<ref_claim_flag_replacement>", flag)
              .replace("<candidate_kind_replacement>", candidate_kind)
              .replace("<source_replacement>", source or "unknown")
              .replace("<url_replacement>", url or ""))

    def check(result: ProductSimilarityClaimList) -> tuple[bool, str]:
        for item in result.items:
            item.ref_claim_flag = flag              # set by us, not trusted from the model
            item.source, item.url_to_claim = source or "unknown", url or ""
        ok, error = result.validate_product_similarity_claim_list()
        if not ok:
            return ok, error
        for n, item in enumerate(result.items, 1):
            if int(item.ref_claim_index) not in allowed:
                return False, (f"For claim item {n}: ref_claim_index {item.ref_claim_index} is not one of "
                               f"the reference indices {sorted(allowed)}")
        return True, ""

    result = ask_json(llm, prompt, ProductSimilarityClaimList, check=check)
    items = []
    for item in result.items:
        # The model must quote a real candidate claim; snap near-copies to the exact text, drop inventions.
        match = difflib.get_close_matches(item.claim, candidates, n=1, cutoff=0.6)
        if not match:
            continue
        data = item.model_dump()
        data["claim"] = match[0]
        items.append(data)
    return items


# ---------------------------------------------------------------------------
def extract_product_features(llm, page_text: str, url: str, patent_title: str) -> Optional[ProductFeatures]:
    """Product name and features from a product page; None if the page is not a single product."""
    prompt = (PRODUCT_FEATURE_EXTRACTOR
              .replace("<title_replacement>", patent_title or "")
              .replace("<url_replacement>", url)
              .replace("<page_text_replacement>", _cut(page_text, MAX_PAGE_CHARS)))
    try:
        result = ask_json(llm, prompt, ProductFeatures,
                          check=lambda r: (True, "") if (not r.is_single_product_page or r.features)
                          else (False, "a single product page must list at least one feature"))
    except LLMJsonError:
        return None
    if not result.is_single_product_page or not result.product_name.strip():
        return None
    result.features = [f.strip() for f in result.features if f and f.strip()]
    return result if result.features else None


# ---------------------------------------------------------------------------
def grounded_product_search(llm, title: str, features: list[str], keywords: list[str],
                            owners: list[str], max_results: int) -> list[dict]:
    """Ask a grounded model (Gemini + Google Search) for product pages. Only URLs on hosts that
    Google actually returned are kept, so invented links are dropped (Backend did the same)."""
    owners_line = (f"Exclude products made or sold by the patent owners: {', '.join(owners)}."
                   if owners else "")
    prompt = (GROUNDED_PRODUCT_SEARCH
              .replace("<owners_replacement>", owners_line)
              .replace("<title_replacement>", title or "")
              .replace("<features_replacement>", "\n".join(f"- {f}" for f in features[:12]))
              .replace("<keywords_replacement>", ", ".join(keywords[:10]))
              .replace("<max_replacement>", str(max_results)))
    reply = llm.grounded_search(prompt, options={"temperature": 0})
    try:
        hits = ProductHitList.model_validate(parse_json_reply(reply["text"])).products
    except Exception:  # noqa: BLE001 - an unusable reply means no hits from this source
        hits = []
    grounded_hosts = {s["host"] for s in reply.get("sources", []) if s.get("host")}
    from urllib.parse import urlparse

    results = []
    for hit in hits:
        host = (urlparse(hit.product_url).hostname or "").lower().removeprefix("www.")
        if grounded_hosts and not any(host == h or host.endswith("." + h) or h.endswith("." + host)
                                      for h in grounded_hosts):
            continue
        results.append({"name": hit.product_name, "url": hit.product_url, "seller": hit.seller,
                        "found_by": "gemini_grounded_search"})
    return results[:max_results]
