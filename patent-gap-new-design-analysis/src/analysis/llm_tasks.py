"""The LLM steps of the analysis. Each function takes a model handle chosen by the router
(model_manager.get_model_for_task), so the same code runs on Ollama or Gemini.

Replaces these Backend Gemini() calls:
    extract_claims (CLAIM_ISOLATOR, at fetch)                             -> isolate_claims
    extract_patent_metadata (its `keywords`)                              -> extract_keywords
    analyze_product_infringements (patents and products)                  -> compare_claims
    get_product_details                                                   -> extract_product_features
    perform_google_search_from_claims (grounded)                          -> grounded_product_search
"""
from __future__ import annotations

import difflib
import sys
from typing import Optional

from ai_workflow.llm_clients import parse_json_reply
from ai_workflow.llm_json import LLMJsonError, ask_json
from src.analysis.claims import parent_claim
from src.analysis.prompts import (
    CLAIM_TYPE_SELECTOR,
    CLAIM_ISOLATOR,
    GROUNDED_PRODUCT_SEARCH,
    KEYWORD_EXTRACTOR,
    PRODUCT_FEATURE_EXTRACTOR,
    PRODUCT_INFRINGEMENT_ANALYZER,
    RETAIL_SEARCH_PARAMS,
)
from src.analysis.schemas import (
    claim_type_schema,
    verify_claim_types,
    claim_batch_schema,
    PatentKeywords,
    ProductFeatures,
    ProductHitList,
    ProductSimilarityClaimList,
    RetailSearchParams,
)

MAX_CLAIM_CHARS = 1200          # one claim in a prompt
MAX_CANDIDATE_CLAIMS = 20       # candidate claims sent per comparison
MAX_PAGE_CHARS = 12000          # product page text sent for feature extraction


def _cut(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " ..."


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# claim isolation at fetch (Backend Gemini.extract_claims with CLAIM_ISOLATOR)
# ---------------------------------------------------------------------------
CLAIM_BATCH_SIZE = 4            # claims per isolation call (small answers suit local models)
OVERVIEW_CHARS = 160            # start of each claim shown as context
TYPE_CLAIM_CHARS = MAX_CLAIM_CHARS   # the whole claim (up to 1200 characters) when the claim types are chosen


def _claim_line(number: int, text: str, limit: int = MAX_CLAIM_CHARS) -> str:
    """"5. (depends on claim 4) The device of claim 4 ...". Standalone claims get no label: a label
    "(independent)" in front of every claim made small models answer independent_claim for all of them
    (all claims of old patents stand alone)."""
    parent = parent_claim(text)
    label = f"(depends on claim {parent}) " if parent and parent != number else ""
    return f"{number}. {label}{_cut(text, limit)}"


STRICT_FEATURE_REPLIES = 2      # replies held to the feature-quality checks before a reply is kept anyway


def _feature_check(texts: dict[int, str]):
    """The check for step 2. The first STRICT_FEATURE_REPLIES replies must also pass the feature-quality
    checks (features from the claim's own words, covering its elements); each failure is sent back to the
    model. A later reply only needs market language and features: the model's answer is then kept as it is
    (logged), so a fetch never fails just because a small model lists too few features."""
    seen = {"replies": 0}

    def check(reply):
        seen["replies"] += 1
        return reply.verify(texts, strict=seen["replies"] <= STRICT_FEATURE_REPLIES)
    return check


def _no_dependent_independent(types: dict[int, str], dependent: set[int]) -> dict[int, str]:
    """A dependent claim the model still called independent_claim becomes asserted_claim (Backend's default
    type), so a small model's mistake never stops a fetch. Logged when it happens."""
    wrong = sorted(n for n in dependent if types.get(n) == "independent_claim")
    if wrong:
        print(f"[claim isolation] claims {wrong} depend on another claim: changed independent_claim to "
              "asserted_claim", file=sys.stderr, flush=True)
        types = {**types, **{n: "asserted_claim" for n in wrong}}
    return types


def choose_claim_types(llm, claims: list[tuple[int, str]], title: str = "", abstract: str = "") -> dict[int, str]:
    """Step 1: the type of every claim, chosen by the LLM in ONE call with all claims in view (Backend's
    model also sees the whole patent at once). The answer has one required field per claim, limited to the
    allowed types (claim_type_schema), so every claim comes back exactly once. Checked as well: a dependent
    claim is never independent_claim (Backend's own definition). Raises LLMJsonError (no fallback)."""
    numbers = [n for n, _ in claims]
    dependent = {n for n, t in claims if (parent_claim(t) or n) != n}
    shape = "{" + ", ".join(f'"claim_{n}": "<claim_type>"' for n in numbers) + "}"
    prompt = (CLAIM_TYPE_SELECTOR
              .replace("<title_replacement>", title or "")
              .replace("<abstract_replacement>", _cut(abstract or "", 1500))
              .replace("<claims_replacement>", "\n".join(_claim_line(n, t, TYPE_CLAIM_CHARS) for n, t in claims))
              .replace("<shape_replacement>", shape))
    schema = claim_type_schema(numbers)                       # reads the answer
    offered = claim_type_schema(numbers, dependent)           # sent to the model: no independent for dependents
    replies = {"n": 0}

    def check(reply):
        # Strict for the first STRICT_FEATURE_REPLIES replies; a later reply is corrected by the code below
        # instead of failing the whole fetch.
        replies["n"] += 1
        if replies["n"] > STRICT_FEATURE_REPLIES:
            return True, ""
        return verify_claim_types(reply.types(), dependent)
    types = _no_dependent_independent(
        ask_json(llm, prompt, schema, check=check, answer_format=offered).types(), dependent)
    if len(types) >= 3 and len(set(types.values())) == 1:
        # Every claim got the same type (a small model often answers independent_claim for all): ask once
        # more with that said. The second answer is kept whatever it is, so this never fails a fetch.
        same = next(iter(types.values()))
        retry = (prompt + f"\n\nA first answer gave every claim the type {same}. The claims of a patent play "
                 "different roles: compare them and choose, for each claim, the type that fits it best.")
        replies["n"] = 0
        types = _no_dependent_independent(
            ask_json(llm, retry, schema, check=check, answer_format=offered).types(), dependent)
    if "independent_claim" not in types.values():
        # The model named no independent claim, but every patent has one: the first claim that stands alone.
        standalone = [n for n in numbers if n not in dependent]
        if standalone:
            types[standalone[0]] = "independent_claim"
    return types


def isolate_claims(llm, claims: list[tuple[int, str]], title: str = "", abstract: str = "",
                   batch_size: int = CLAIM_BATCH_SIZE) -> dict[int, dict]:
    """Every claim's type, market language and features, decided by the LLM like Backend's isolate_claims.

    `claims` are the claims split by code: [(1, "A device ..."), (2, "The device of claim 1 ...")].
    Step 1 (choose_claim_types): the types of all claims in one call, so the model can compare the claims.
    Step 2: market language and features `batch_size` claims at a time, with the start of every claim as
    context and each claim's type shown. The answer format has exactly one field per claim of the batch
    (claim_batch_schema), and each claim needs a market-language text and features (Backend's checks); ask_json asks again with the error, and switches to the cloud backup when the local model
    keeps failing. The types of step 1 are kept.
    Returns {claim number: {"claim_type", "market_language_claim", "features"}}.
    Raises LLMJsonError when a step gets no valid answer (no code fallback)."""
    if not claims:
        raise ValueError("there are no claims to isolate")
    types = choose_claim_types(llm, claims, title, abstract)
    overview = "\n".join(_claim_line(n, t, OVERVIEW_CHARS) for n, t in claims)
    result: dict[int, dict] = {}
    size = max(1, int(batch_size))
    for start in range(0, len(claims), size):
        batch = claims[start:start + size]
        numbers = [n for n, _ in batch]
        lines = "\n".join(f"{_claim_line(n, t)}\n   claim_type: {types[n]}" for n, t in batch)
        shape = "{" + ", ".join(f'"claim_{n}": {{"market_language_claim": "<string>", "features": ["<string>", "..."]}}'
                               for n in numbers) + "}"
        prompt = (CLAIM_ISOLATOR
                  .replace("<title_replacement>", title or "")
                  .replace("<abstract_replacement>", _cut(abstract or "", 1500))
                  .replace("<overview_replacement>", overview)
                  .replace("<batch_replacement>", lines)
                  .replace("<shape_replacement>", shape))
        texts = dict(batch)
        answer = ask_json(llm, prompt, claim_batch_schema(numbers), check=_feature_check(texts))
        ok, note = answer.verify(texts)
        if not ok:
            print(f"[claim isolation] kept after {STRICT_FEATURE_REPLIES} tries: {note}", file=sys.stderr, flush=True)
        for number, claim in answer.texts().items():
            result[number] = {"claim_type": types[number],
                              "market_language_claim": claim.market_language_claim.strip(),
                              "features": claim.features}
    return result


def extract_keywords(llm, title: str, abstract: str, claims: list[tuple[int, str]]) -> list[str]:
    """Backend extract_patent_metadata's `keywords`: technical keywords and phrases describing the invention.
    Raises LLMJsonError when no valid answer comes back (no code fallback)."""
    independent = [(n, t) for n, t in claims if not parent_claim(t)] or claims[:1]
    prompt = (KEYWORD_EXTRACTOR
              .replace("<title_replacement>", title or "")
              .replace("<abstract_replacement>", _cut(abstract or "", 1500))
              .replace("<claims_replacement>", "\n".join(f"{n}. {_cut(t, MAX_CLAIM_CHARS)}" for n, t in independent)))

    def check(result: PatentKeywords) -> tuple[bool, str]:
        words = [k.strip() for k in result.keywords if isinstance(k, str) and k.strip()]
        if len(words) < 3:
            return False, "Return at least 3 keywords"
        result.keywords = list(dict.fromkeys(words))
        return True, ""

    return ask_json(llm, prompt, PatentKeywords, check=check).keywords[:10]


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
def extract_product_features(llm, page_text: str, url: str, patent_title: str,
                             claim_features: Optional[list] = None) -> Optional[ProductFeatures]:
    """Product name and features from a product page; None if the page is not a single product."""
    if claim_features and len(page_text) > MAX_PAGE_CHARS // 2:     # a long document: read the entry that fits the claims
        from src.analysis.shortlist import best_passage
        page_text = best_passage(page_text, claim_features)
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
#def grounded_product_search(llm, title: str, features: list[str], keywords: list[str],
                     #       owners: list[str], max_results: int) -> list[dict]:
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

def grounded_product_search(llm, title: str, features: list[str], keywords: list[str],
                            owners: list[str], max_results: int) -> list[dict]:
    """Ask Gemini (with Google Search) for product pages. The prompt is plain text on purpose: asking for
    "JSON only" made Gemini skip the web search and write links from memory. Candidates are only the pages
    Google really returned (reply["sources"]) and links in the answer that are on those same hosts."""
    import re
    from urllib.parse import urlparse

    owners_line = f"Do not include products made or sold by: {', '.join(owners)}. " if owners else ""
    prompt = (f"Search the web for specific commercial products sold today of this type: {title or ''} "
              f"({', '.join(keywords[:8])}). {owners_line}"
              f"List up to {max_results} specific models from manufacturers, each with the link to its "
              f"product page or datasheet.")
    reply = llm.grounded_search(prompt, options={"temperature": 0})
    sources = reply.get("sources") or []
    if not sources:        # no real search happened: links written from memory cannot be trusted
        return []
    host = lambda u: (urlparse(u).hostname or "").lower().removeprefix("www.")  # noqa: E731
    found = [(s["url"], s.get("title") or s.get("host", "")) for s in sources]
    hosts = {s.get("host") for s in sources if s.get("host")}
    for url in re.findall(r"https?://[^\s)\]>\"']+", reply.get("text") or ""):
        if any(host(url) == h or host(url).endswith("." + h) for h in hosts):
            found.append((url.rstrip(".,;"), host(url)))
    results, seen = [], set()
    for url, name in found:
        key = url.split("#")[0].rstrip("/").lower()
        if key in seen:
            continue
        seen.add(key)
        results.append({"name": name, "url": url, "seller": host(url), "found_by": "gemini_grounded_search"})
    return results[:max_results]

# ---------------------------------------------------------------------------
# product analysis: retail search classes (Backend Gemini.generate_product_retail_search_params)
# ---------------------------------------------------------------------------
def generate_retail_search_params(llm, product_name: str, keywords: list[str], reference_claims: list[str],
                                  companies: list[str]) -> RetailSearchParams:
    """1-5 retail product classes (title, shopper keywords, sites) to search for products.
    Raises LLMJsonError when no valid answer comes back (no code fallback)."""
    prompt = (RETAIL_SEARCH_PARAMS
              .replace("<product_name_replacement>", product_name or "")
              .replace("<keywords_replacement>", ", ".join(keywords or []))
              .replace("<reference_claims_replacement>",
                       "\n".join(f"- {_cut(c, 600)}" for c in reference_claims[:12]))
              .replace("<companies_replacement>", ", ".join(companies or []) or "(none)"))
    return ask_json(llm, prompt, RetailSearchParams, check=lambda r: r.verify())
