import time
import json
import sys
import threading
import requests
from urllib.parse import urlparse
from tqdm import tqdm
from bs4 import BeautifulSoup
from datetime import datetime
from file_controller import readFromXmlUrl, readFromPdfUrl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ai_workflow.orchestration import get_ai_client as _get_ai_client

def Gemini():
    """Factory compatible with legacy Gemini() call sites."""
    return _get_ai_client()
import src.models.infringements as infringement_model
import src.models.cases as case_model
from infringement_score_filters import (
    filter_infringement_entry,
    filter_similar_claims,
)
from models.live_search_results import (
    ProductRetailSearchParams,
    ProductTargetSources,
    blocked_product_url_reason,
    is_dummy_product_value,
    is_product_listing_url,
    is_valid_product_url,
)
from live_search.googleSearch import (
    is_google_custom_search_configured, 
    productGoogleSearch
    )
from live_search.apifySearch import (
    Apify,
    is_apify_configured,
    is_apify_enabled_for_case,
    search_limitations_excluding_apify_hosts,
)
from live_search.searchUrlBuilder import (
    SearchUrlBuilderByKeywords,
    chunk_keywords_for_search,
    KEYWORD_SEARCH_MAX_URLS,
)
from live_search.caseDataUrlFromSearchResults import CaseDataUrlFromSearchResults

from web_scraper.free_patents_online import FreePatentsOnline
from web_scraper.google_patents import GooglePatents
from web_search import check_html_for_runtime_errors

#*********product relevance/search limits and retry constants.********

TITLE_SIMILARITY_THRESHOLD = 0.85
PRODUCT_TITLE_SIMILARITY_THRESHOLD = 0.10
PRODUCT_REFERENCE_KEYWORD_LIMIT = 10
PRODUCT_CLAIMS_FOR_RELEVANCE_LIMIT = 12
PRODUCT_CLAIM_CHARS_FOR_RELEVANCE = 250
TITLE_SIMILARITY_THRESHOLD = 0.85
MAX_SEARCH_ATTEMPTS = 5
# Gemini search calls per outer discovery round (1st batch + bulk replacements).
INNER_GEMINI_BULK_RETRIES = 5
DEFAULT_PRODUCT_SEARCH_MAX_RESULTS = 30
MIN_PRODUCT_SEARCH_MAX_RESULTS = 3
MAX_PRODUCT_SEARCH_MAX_RESULTS = 100
SESSION_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.9',
    'Accept-Encoding': 'gzip, deflate, br',
    'Connection': 'keep-alive',
    'Upgrade-Insecure-Requests': '1',
    'Sec-Fetch-Dest': 'document',
    'Sec-Fetch-Mode': 'navigate',
    'Sec-Fetch-Site': 'none',
    'Sec-Fetch-User': '?1'
}

def _tqdm(iterable, **kwargs):
    """Avoid tqdm OSError [Errno 22] in Flask background threads on Windows."""
    disable = kwargs.pop('disable', None)
    if disable is None:
        disable = not sys.stdout.isatty() or threading.current_thread() is not threading.main_thread()
    return tqdm(iterable, disable=disable, **kwargs)


#*********product relevance, reference-text, URL-normalization, and URL-deduplication helpers********

def calculate_product_relevance_similarity(text1: str, text2: str) -> float:
    """Char n-gram cosine for short patent title/keyword vs product name matching."""
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    vectors = vectorizer.fit_transform([text1, text2])
    return cosine_similarity(vectors[0], vectors[1])[0][0]


def build_patent_reference_text(
    patent_title: str,
    keywords: list[str],
    max_keywords: int = PRODUCT_REFERENCE_KEYWORD_LIMIT,
) -> str:
    parts = []
    if isinstance(patent_title, str) and patent_title.strip():
        parts.append(patent_title.strip())
    for keyword in (keywords or [])[:max_keywords]:
        if isinstance(keyword, str) and keyword.strip():
            parts.append(keyword.strip())
    return " ".join(parts)


def build_product_reference_text(
    product_name: str,
    product_claims: list[str] | None = None,
    max_claims: int = PRODUCT_CLAIMS_FOR_RELEVANCE_LIMIT,
    max_chars_per_claim: int = PRODUCT_CLAIM_CHARS_FOR_RELEVANCE,
) -> str:
    parts = []
    if isinstance(product_name, str) and product_name.strip():
        parts.append(product_name.strip())
    for claim in (product_claims or [])[:max_claims]:
        if isinstance(claim, str) and claim.strip():
            parts.append(claim.strip()[:max_chars_per_claim])
    return " ".join(parts)


def product_matches_patent_context(
    patent_title: str,
    keywords: list[str],
    product_name: str,
    product_claims: list[str] | None = None,
    threshold: float = PRODUCT_TITLE_SIMILARITY_THRESHOLD,
) -> tuple[bool, float]:
    reference_text = build_patent_reference_text(patent_title, keywords)
    if not reference_text:
        return False, 0.0
    name_text = (product_name or "").strip()
    full_text = build_product_reference_text(product_name, product_claims)
    scores = []
    try:
        if name_text:
            scores.append(
                float(calculate_product_relevance_similarity(reference_text, name_text))
            )
        if full_text and (not name_text or full_text != name_text):
            scores.append(
                float(calculate_product_relevance_similarity(reference_text, full_text))
            )
    except ValueError:
        return False, 0.0
    if not scores:
        return False, 0.0
    score = max(scores)
    return score >= threshold, score


def normalize_product_url(url: str) -> str:
    """Normalize URL for cross-bucket deduplication (host + path, no query/fragment)."""
    if not isinstance(url, str) or not url.strip():
        return ""
    parsed = urlparse(url.strip().lower())
    host = parsed.netloc
    if host.startswith("www."):
        host = host[4:]
    path = (parsed.path or "").rstrip("/")
    return f"{host}{path}"


def product_url_already_saved(
    url: str,
    product_details_list: list,
    saved_product_urls: set | None = None,
) -> bool:
    norm = normalize_product_url(url)
    if not norm:
        return False
    if saved_product_urls is not None and norm in saved_product_urls:
        return True
    for product in product_details_list:
        other_url = (
            product.get("product_url")
            if isinstance(product, dict)
            else getattr(product, "product_url", None)
        )
        if normalize_product_url(other_url) == norm:
            return True
    return False

def normalize_reference_claim_entries(claims) -> tuple[list[str], list[int]]:
    """Split reference claim entries into texts + case claim indices.

    Accepts list[str] or list[{"ref_claim_index"|"index", "text"|...}].
    """
    texts: list[str] = []
    indices: list[int] = []
    if not claims:
        return texts, indices
    for i, entry in enumerate(claims):
        if isinstance(entry, str):
            text = entry.strip()
            if not text:
                continue
            texts.append(text)
            indices.append(i)
            continue
        if isinstance(entry, dict):
            text = (
                entry.get("text")
                or entry.get("documented_claim")
                or entry.get("market_language_claim")
                or ""
            )
            text = text.strip() if isinstance(text, str) else ""
            if not text:
                continue
            raw_idx = entry.get("ref_claim_index", entry.get("index", i))
            try:
                idx = int(raw_idx)
            except (TypeError, ValueError):
                idx = i
            texts.append(text)
            indices.append(idx)
    return texts, indices

def performSearch(url:str, session:requests.Session = None):
    if session is None:
        session = requests.Session()
        session.headers.update(SESSION_HEADERS)
    response = session.get(url, timeout=SEARCH_TIMEOUT)
    response.raise_for_status()
    html_content = response.text
    return html_content

#*********product deduplication, discovery, extraction, analysis, and persistence helpers.********

def performInfringementAnalysis(reference_claims:list[str], infringing_claims:list[str], context:str):
    infringement_analysis = Gemini().analyze_infringements(reference_claims, infringing_claims, context)
    return infringement_analysis

def alreadyExistsInProductDetailsList(product_detail, product_details_list: list):
    pid = getattr(product_detail, "product_id", None) or (
        product_detail.get("product_id") if isinstance(product_detail, dict) else None
    )
    purl = getattr(product_detail, "product_url", None) or (
        product_detail.get("product_url") if isinstance(product_detail, dict) else None
    )
    norm_url = normalize_product_url(purl) if purl else ""
    for product in product_details_list:
        other_pid = getattr(product, "product_id", None) or (
            product.get("product_id") if isinstance(product, dict) else None
        )
        other_url = getattr(product, "product_url", None) or (
            product.get("product_url") if isinstance(product, dict) else None
        )
        if pid and other_pid and pid == other_pid:
            return True
        if norm_url and normalize_product_url(other_url) == norm_url:
            return True
    return False


def _focus_urls_from_search_limitations(search_limitations: dict) -> list[str]:
    urls = []
    for entry in search_limitations.get("priority_target_sources") or []:
        if isinstance(entry, dict) and entry.get("url"):
            urls.append(entry["url"])
        elif isinstance(entry, str) and entry.strip():
            urls.append(entry.strip())
    for entry in search_limitations.get("urls") or []:
        if isinstance(entry, str) and entry.strip():
            urls.append(entry.strip())
    return list(dict.fromkeys(urls))


def _normalize_search_result_url(result) -> str:
    raw = getattr(result, "url", None)
    if raw is None and isinstance(result, dict):
        raw = result.get("url")
    return str(raw or "").strip().lower()


def _process_product_search_results(
    results,
    *,
    max_product_results: int,
    error_results: dict,
    extracted: list,
    accepted_urls: set,
    session: requests.Session,
    desc: str = "Fetching Product Details",
) -> int:
    """
    Process a full search-result batch (no early stop at 3).

    Skips URLs already in error_results / accepted_urls. Records fetch,
    guardrail, and get_product_details failures into error_results.
    Returns how many new URLs were attempted this call.
    """
    attempted = 0
    results_to_process = list(results or [])[: max(1, int(max_product_results))]
    for result in _tqdm(results_to_process, desc=desc):
        url = _normalize_search_result_url(result)
        if not url:
            continue
        if url in error_results or url in accepted_urls:
            continue
        attempted += 1
        if is_product_listing_url(url):
            print(f"LOG: Skipping listing/category URL: {url}")
            error_results[url] = "Category or listing page URL"
            continue
        blocked = blocked_product_url_reason(url)
        if blocked:
            print(f"LOG: Skipping blocked product URL: {url} — {blocked}")
            error_results[url] = blocked
            continue
        try:
            html_content = performSearch(url, session)
        except (
            ConnectionResetError,
            requests.exceptions.ConnectionError,
            requests.exceptions.HTTPError,
        ) as e:
            print(f"\nERROR: Error getting HTML content for URL: {url} — {str(e)}")
            error_results[url] = str(e)
            continue
        except Exception as e:
            print(f"\nERROR: Error getting HTML content for URL: {url} — {str(e)}")
            error_results[url] = str(e)
            continue
        is_error_page, error_keyword = check_html_for_runtime_errors(html_content, url=url)
        if is_error_page:
            print(f"\nERROR: Blocked page content for URL: {url} — {error_keyword}")
            error_results[url] = "Bot check blocked page content"
            continue
        try:
            product_details = Gemini().get_product_details(html_content)
        except Exception as e:
            print(f"\nERROR: Product details extraction failed for {url}: {str(e)}")
            error_results[url] = f"Product details extraction failed: {e}"
            continue
        if alreadyExistsInProductDetailsList(product_details, extracted):
            accepted_urls.add(url)
            product_url = str(getattr(product_details, "product_url", "") or "").strip().lower()
            if product_url:
                accepted_urls.add(product_url)
            continue
        extracted.append(product_details)
        accepted_urls.add(url)
        product_url = str(getattr(product_details, "product_url", "") or "").strip().lower()
        if product_url:
            accepted_urls.add(product_url)
    return attempted


def _success_urls_from_extracted(extracted: list) -> list[str]:
    """Collect product URLs already extracted successfully (for strategy regen)."""
    urls: list[str] = []
    seen: set[str] = set()
    for product in extracted or []:
        for attr in ("product_url", "url"):
            raw = str(getattr(product, attr, "") or "").strip()
            if not raw:
                continue
            key = raw.lower()
            if key in seen:
                continue
            seen.add(key)
            urls.append(raw)
    return urls


def _apply_regenerated_search_strategy(
    param,
    search_limitations: dict,
) -> tuple[str, dict]:
    """Apply one ProductRetailSearchParam onto product_name + search_limitations."""
    title = str(getattr(param, "retail_title", "") or "").strip()
    keywords = [
        keyword.strip()
        for keyword in (getattr(param, "retail_keywords", None) or [])
        if isinstance(keyword, str) and keyword.strip()
    ]
    # Fold a few keywords into the search framing so claims-search sees the new angle.
    if title and keywords:
        product_name = f"{title}: {'; '.join(keywords[:5])}"
    else:
        product_name = title
    wrapper = ProductRetailSearchParams(params=[param])
    updated_limitations = wrapper.apply_to_search_limitations(
        param, search_limitations
    )
    return product_name, updated_limitations


def _discover_products_via_gemini(
    product_name: str,
    reference_claims: list[str],
    owners: list[str],
    search_limitations: dict,
    max_product_results: int,
):
    """
    Gemini product discovery with error carryover and outer strategy refresh.

    Per outer round (≤ MAX_SEARCH_ATTEMPTS): up to INNER_GEMINI_BULK_RETRIES
    Gemini searches, each processing the full result list. Pass previous_errors
    so replacements avoid known-bad URLs. On outer ≥ 2, regenerate product_name /
    site focus from accumulated failures before searching. Outer loop only
    re-runs when extracted < MIN_PRODUCT_SEARCH_MAX_RESULTS.
    Infringement analysis / persist happens after discovery returns.
    """
    print(
        "LOG: Gemini product search (full bucket claims; no query-generation LLM)"
    )
    error_results: dict = {}
    extracted: list = []
    accepted_urls: set = set()
    outer = 0
    # Mutable strategy for this discovery call (regen updates these in place).
    active_product_name = product_name
    active_limitations = dict(search_limitations or {})
    gemini = Gemini()
    session = requests.Session()
    session.headers.update(SESSION_HEADERS)

    while (
        outer < MAX_SEARCH_ATTEMPTS
        and len(extracted) < MIN_PRODUCT_SEARCH_MAX_RESULTS
    ):
        outer += 1
        print(
            f"LOG: Gemini discovery outer round {outer}/{MAX_SEARCH_ATTEMPTS} "
            f"(extracted={len(extracted)}, errors={len(error_results)})"
        )
        # Retry outers: rebuild search framing from failures before searching again.
        if outer >= 2:
            try:
                print(
                    "LOG: Regenerating product search strategy for outer "
                    f"{outer} (errors={len(error_results)})"
                )
                strategy = gemini.regenerate_product_search_strategy(
                    product_name=active_product_name,
                    reference_claims=reference_claims,
                    search_limitations=active_limitations,
                    previous_errors=error_results,
                    success_urls=_success_urls_from_extracted(extracted),
                )
                active_product_name, active_limitations = (
                    _apply_regenerated_search_strategy(
                        strategy, active_limitations
                    )
                )
                print(
                    "LOG: Regenerated search strategy: "
                    f"title={active_product_name!r} "
                    f"sites={active_limitations.get('urls')}"
                )
            except Exception as e:
                print(
                    "LOG: Strategy regen failed; keeping prior search params "
                    f"({type(e).__name__}: {e})"
                )

        for inner in range(1, INNER_GEMINI_BULK_RETRIES + 1):
            try:
                google_search_results = gemini.perform_google_search_from_claims(
                    product_name=active_product_name,
                    reference_claims=reference_claims,
                    owners=owners,
                    search_limitations=active_limitations,
                    max_results=max_product_results,
                    previous_errors=error_results,
                )
            except Exception as e:
                print(
                    f"LOG: Gemini search failed outer={outer} inner={inner}: "
                    f"{type(e).__name__}: {e}"
                )
                break
            print(
                f"LOG: Gemini returned {len(google_search_results)} search result(s) "
                f"(outer={outer} inner={inner}/{INNER_GEMINI_BULK_RETRIES})"
            )
            attempted = _process_product_search_results(
                google_search_results,
                max_product_results=max_product_results,
                error_results=error_results,
                extracted=extracted,
                accepted_urls=accepted_urls,
                session=session,
                desc=(
                    f"Fetching products (outer {outer}, "
                    f"inner {inner}/{INNER_GEMINI_BULK_RETRIES})"
                ),
            )
            print(
                f"LOG: Processed {attempted} new URL(s); "
                f"extracted={len(extracted)} errors={len(error_results)}"
            )
            # Full batch done and we already meet the outer gate — no more replacements.
            if len(extracted) >= MIN_PRODUCT_SEARCH_MAX_RESULTS:
                break
            # No new URLs to try → further Gemini calls would only reshuffle denylist.
            if attempted == 0:
                break
            # Replacements only help if Gemini has failures to repair.
            if not error_results:
                break

        print(
            f"LOG: Outer round {outer} complete; "
            f"extracted={len(extracted)} (min={MIN_PRODUCT_SEARCH_MAX_RESULTS})"
        )

    print(
        f"LOG: Gemini discovery extracted {len(extracted)} product(s) "
        f"after {outer} outer round(s); carried_errors={len(error_results)}"
    )
    return extracted, error_results


def _persist_extracted_products(
    extracted_products,
    reference_claims: list,
    parent_case_id: str,
    product_details_list: list,
    created_ids: list,
    sites_searched: dict,
    patent_title: str = "",
    keywords: list[str] | None = None,
    saved_product_urls: set | None = None,
    ref_claim_flag: str = "market",
):
    ref_texts, ref_indices = normalize_reference_claim_entries(reference_claims)
    flag = str(ref_claim_flag or "market").strip().lower()
    if flag not in ("market", "original"):
        flag = "market"
    for product_details in extracted_products:
        website_searched = product_details.source or "unknown"
        sites_searched[website_searched] = sites_searched.get(website_searched, 0) + 1
        try:
            product_id = product_details.product_id
            product_url = product_details.product_url
            if alreadyExistsInProductDetailsList(product_details, product_details_list):
                continue
            if (
                is_dummy_product_value(product_id)
                or is_dummy_product_value(product_url)
                or is_dummy_product_value(product_details.product_name)
                or is_dummy_product_value(product_details.source)
            ):
                continue
            if not is_valid_product_url(product_url):
                continue
            if is_product_listing_url(product_url):
                print(f"LOG: Skipping listing/category product URL: {product_url}")
                continue
            blocked = blocked_product_url_reason(product_url)
            if blocked:
                print(f"LOG: Skipping blocked product URL: {product_url} — {blocked}")
                continue
            if product_url_already_saved(
                product_url, product_details_list, saved_product_urls
            ):
                print(f"LOG: Skipping duplicate product URL: {product_url}")
                continue
            is_relevant, relevance_score = product_matches_patent_context(
                patent_title,
                keywords or [],
                product_details.product_name,
                product_claims=product_details.claims,
            )
            if not is_relevant:
                print(
                    "LOG: Skipping product with low relevance "
                    f"({relevance_score:.3f} < {PRODUCT_TITLE_SIMILARITY_THRESHOLD}): "
                    f"{product_details.product_name!r}"
                )
                continue
            print(f"LOG: Product ID: {product_id}")
            print(f"LOG: Product URL: {product_url}")
            # Enrich with verified instruction/repair manuals before comparison.
            if parent_case_id:
                try:
                    from live_search.product_manuals import enrich_product_with_manuals
                    from structures.cases import get_case_by_id as _get_case_for_manuals

                    _case = _get_case_for_manuals(parent_case_id) or {}
                    _actor = (
                        _case.get("created_by")
                        or _case.get("owner")
                        or _case.get("assigned_to")
                        or ""
                    )
                    if _actor:
                        product_details = enrich_product_with_manuals(
                            product_details,
                            user_id=_actor,
                            case_id=parent_case_id,
                        )
                except Exception as manual_err:
                    print(
                        "LOG: product manual enrichment skipped "
                        f"({type(manual_err).__name__}: {manual_err})"
                    )
            infringement_analysis = Gemini().analyze_product_infringements(
                ref_texts,
                product_details.claims,
                ref_claim_indices=ref_indices,
                ref_claim_flag=flag,
            )
            product_details.similar_claims = [
                item.model_dump() if hasattr(item, "model_dump") else item
                for item in infringement_analysis
            ]
            product_details.similar_claims = filter_similar_claims(product_details.similar_claims)
            payload = product_details.model_dump()
            payload = filter_infringement_entry(payload)
            payload["_id"] = (
                "product_"
                + str(product_id)
                + "_"
                + str(datetime.now().strftime("%Y%m%d%H%M%S"))
            )
            creation_result = infringement_model.create_infringement(
                payload,
                parent_case_id=parent_case_id or None,
            )
            if creation_result["success"]:
                created_ids.append(creation_result["infringement_id"])
                if saved_product_urls is not None:
                    saved_product_urls.add(normalize_product_url(product_url))
            product_details_list.append(payload)
        except Exception as e:
            print(f"\nERROR: Error analyzing product infringements: {str(e)}")
            continue

        #***********product search configuration and searchProductSources*******

        def resolve_product_search_max_results(search_limitations: dict | None) -> int:
    """Max product URLs to fetch/analyze; override via search_limitations.max_product_results."""
    if not search_limitations:
        return DEFAULT_PRODUCT_SEARCH_MAX_RESULTS
    raw = search_limitations.get('max_product_results', DEFAULT_PRODUCT_SEARCH_MAX_RESULTS)
    try:
        n = int(raw)
    except (TypeError, ValueError):
        n = DEFAULT_PRODUCT_SEARCH_MAX_RESULTS
    return max(1, min(n, MAX_PRODUCT_SEARCH_MAX_RESULTS))


def normalize_search_limitations(search_limitations) -> dict:
    if isinstance(search_limitations, dict):
        return dict(search_limitations)
    if isinstance(search_limitations, list):
        if search_limitations and isinstance(search_limitations[0], dict):
            return dict(search_limitations[0])
        return {}
    return {}


def resolve_product_target_sources_for_analysis(
    reference_claims: list[str],
    search_limitations: dict | None = None,
) -> dict:
    """Merge reachable default retailer URLs into search_limitations (no LLM)."""
    del reference_claims
    search_limitations = normalize_search_limitations(search_limitations)
    fallback = ProductTargetSources.default_catalog().filter_reachable()
    print(
        "LOG: Product target sources (catalog, no LLM):",
        [source.url for source in fallback.target_sources],
    )
    return fallback.merge_urls_into_search_limitations(search_limitations)


def searchProductSources(
    product_name: str,
    keywords:list[str],
    owners:list[str],
    reference_claims:list,
    search_limitations:dict,
    parent_case_id: str = '',
    saved_product_urls: set | None = None,
    seen_apify_runs: set | None = None,
    apify_limit_flag: set | None = None,
    ref_claim_flag: str = "market",
):
    search_limitations = normalize_search_limitations(search_limitations)
    max_product_results = resolve_product_search_max_results(search_limitations)
    ref_texts, _ref_indices = normalize_reference_claim_entries(reference_claims)
    print(f"LOG: Product search max results: {max_product_results}")
    print(f"LOG: Reference claims in bucket: {len(ref_texts)} flag={ref_claim_flag}")
    sites_searched = {}
    product_details_list = []
    created_ids = []

    # Gemini/CSE: drop Apify marketplace hosts when Apify will cover them.
    # Apify keeps the full search_limitations (including Amazon/eBay/etc.).
    gemini_limitations = search_limitations
    if is_apify_configured() and is_apify_enabled_for_case(search_limitations):
        gemini_limitations = search_limitations_excluding_apify_hosts(search_limitations)
        print(
            "LOG: Stripped Apify catalog hosts from Gemini/CSE limitations; "
            f"urls={gemini_limitations.get('urls')}"
        )

    focus_urls = _focus_urls_from_search_limitations(gemini_limitations)

    extracted_products, discovery_errors = _discover_products_via_gemini(
        product_name,
        ref_texts,
        owners,
        gemini_limitations,
        max_product_results,
    )
    _persist_extracted_products(
        extracted_products,
        reference_claims,
        parent_case_id,
        product_details_list,
        created_ids,
        sites_searched,
        patent_title=product_name,
        keywords=keywords,
        saved_product_urls=saved_product_urls,
        ref_claim_flag=ref_claim_flag,
    )

    if is_apify_configured() and is_apify_enabled_for_case(search_limitations):
        print("LOG: Running Apify retail product search")
        apify_products = Apify().search(
            reference_claims=ref_texts,
            search_limitations=search_limitations,
            keywords=keywords,
            product_name=product_name,
            max_results=max_product_results,
            seen_runs=seen_apify_runs,
            limit_flag=apify_limit_flag,
        )
        _persist_extracted_products(
            apify_products,
            reference_claims,
            parent_case_id,
            product_details_list,
            created_ids,
            sites_searched,
            patent_title=product_name,
            keywords=keywords,
            saved_product_urls=saved_product_urls,
            ref_claim_flag=ref_claim_flag,
        )

    if not product_details_list and is_google_custom_search_configured():
        print(
            "LOG: Gemini found no products; falling back to Google Custom Search "
            "(claim-derived terms)"
        )
        extracted_products = productGoogleSearch(
            ref_texts,
            focus_urls,
            owners=owners,
            max_results=max_product_results,
            skip_urls=set(discovery_errors or {}),
        )
        _persist_extracted_products(
            extracted_products,
            reference_claims,
            parent_case_id,
            product_details_list,
            created_ids,
            sites_searched,
            patent_title=product_name,
            keywords=keywords,
            saved_product_urls=saved_product_urls,
            ref_claim_flag=ref_claim_flag,
        )
    elif not product_details_list:
        print("LOG: No products found via Gemini; CSE not configured")

    print(f"LOG: Product Search Sources: {json.dumps(sites_searched, indent=4)}")
    print(f"LOG: Products Found: {len(product_details_list)}")
    return product_details_list, created_ids

