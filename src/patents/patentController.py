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
import models.infringements as infringement_model
import models.cases as case_model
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

#******************patent search constants, request headers, and SOURCES configuration.*************

TITLE_SIMILARITY_THRESHOLD = 0.85
TITLE_SIMILARITY_THRESHOLD = 0.85
MAX_SEARCH_ATTEMPTS = 5

SEARCH_TIMEOUT = 10
DEFAULT_LLM_DELAY = 3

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

#******************tqdm, cosine similarity, title deduplication, and _live_result_to_dict.**********'
def _tqdm(iterable, **kwargs):
    """Avoid tqdm OSError [Errno 22] in Flask background threads on Windows."""
    disable = kwargs.pop('disable', None)
    if disable is None:
        disable = not sys.stdout.isatty() or threading.current_thread() is not threading.main_thread()
    return tqdm(iterable, disable=disable, **kwargs)

SOURCES = [
    {
        'title': 'Free Patents Online',
        'search_url': 'https://www.freepatentsonline.com/result.html',
        'url_builder_selector': 'free-patents-online',
        'parameters': ['keywords'],
        'scope': ['United States'],
        'search_tags': {
            'case_data': 'a',
            'match_score': 'td-3',
            'patent_id': 'td-1',
            'title': 'td-2'
        },
        'search_ids' : {},
        'search_classes_to_drop': [],
        'details_tag': {},
        'details_ids': {},
        'details_class_to_isolate': ['fixed-width document-details-wrapper'],
        'details_id_to_isolate': [],
        'use_gemini_for_details': True
    },
    {
        'title': 'Google Patents',
        'search_url': 'https://patents.google.com',
        'url_builder_selector': 'google-patents',
        'parameters': ['keywords'],
        'scope': ['United States', 'Europe'],
        'search_tags' : {},
        'search_ids' : {
            'case_data': 'link'
        },
        'search_classes_to_drop': ['header', 'pageFooter'],
        'details_tag': {},
        'details_ids': {
            'claims': 'text'
        },
        'details_class_to_isolate': [],
        'details_id_to_isolate': ['wrapper'],
        'use_gemini_for_details': True
    }
]

def calculate_cosine_similarity(text1: str, text2: str) -> float:
    """Calculate cosine similarity between two text strings."""
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([text1, text2])
    return cosine_similarity(vectors[0], vectors[1])[0][0]

def checkSimilarTitleExists(title1:str, references: list[str]):
    for reference in references:
        similarity = calculate_cosine_similarity(title1, reference)
        if similarity > TITLE_SIMILARITY_THRESHOLD:
            return True
    return False

def _live_result_to_dict(obj, case_id: str = ''):
    """Convert LiveSearchResults (or similar) to a JSON-serializable dict for API and alreadyExists()."""
    if obj is None:
        return None
    if hasattr(obj, 'model_dump'):
        d = obj.model_dump()
    elif hasattr(obj, 'dict'):
        d = obj.dict()
    else:
        d = dict(obj) if isinstance(obj, dict) else obj
    if not isinstance(d, dict):
        return d
    if isinstance(d.get('claims'), dict) and 'claims' in d['claims']:
        d['claims'] = d['claims']['claims']
    # Pydantic v2 omits leading-underscore fields from model_dump; use patent id from URL.
    patent_id = case_id or d.get('case_id') or d.get('_id') or ''
    if patent_id:
        d['case_id'] = patent_id
        d['_id'] = patent_id
    return d
#************claim-string conversion and patent metadata/claim extraction helpers.************

def claims_to_strings(claims) -> list[str]:
    """Normalize case claims (list[str], list[dict], or dict of SingleClaim) to plain strings for Gemini."""
    if not claims:
        return []
    if isinstance(claims, list):
        strings = []
        for c in claims:
            if isinstance(c, str) and c.strip():
                strings.append(c.strip())
            elif isinstance(c, dict):
                text = (
                    c.get("text")
                    or c.get("documented_claim")
                    or c.get("market_language_claim")
                    or ""
                )
                if isinstance(text, str) and text.strip():
                    strings.append(text.strip())
        return strings
    if isinstance(claims, dict):
        strings = []
        for claim_data in claims.values():
            if isinstance(claim_data, dict):
                documented = (claim_data.get('documented_claim') or '').strip()
                if documented:
                    strings.append(documented)
            elif isinstance(claim_data, str) and claim_data.strip():
                strings.append(claim_data.strip())
        return strings
    return []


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

def _normalize_isolated_claims_for_import(isolated_claims):
    """Backfill missing claim fields so portfolio import validation can pass."""
    allowed = frozenset({
        "asserted_claim", "independent_claim", "core_claim", "pivotal_claim",
    })
    for i, claim in enumerate(isolated_claims.claims):
        if not str(claim.market_language_claim or "").strip():
            claim.market_language_claim = claim.documented_claim
        if str(claim.claim_type or "").strip().lower() not in allowed:
            claim.claim_type = "independent_claim" if i == 0 else "pivotal_claim"
        # Keep features list typed; empty lists are filled later via extract.
        if not isinstance(getattr(claim, "features", None), list):
            claim.features = []

def passToGeminiForMetadata(
    text: str,
    claims_content: str | None = None,
    max_attempts: int = 3,
    base_delay: float = 2.0,
    attempt: int = 0,
    claims_mode: str = "parent",
    default_source: str = None,
    ):
    """
    Call Gemini to extract metadata and claims with simple retry/backoff.

    ``claims_mode``:
      - ``parent``: full SingleClaim dict (documented + market + claim_type) for portfolio import.
      - ``infringement_candidate``: plain list[str] of documented claims for live-search hits.
    """
    last_error: Exception | None = None
    metadata_content = str(text)
    claim_source = claims_content.strip() if claims_content and claims_content.strip() else metadata_content
    while attempt < max_attempts:
        try:
            case_data = Gemini().extract_patent_metadata(
                patent_content=metadata_content, 
                default_source=default_source
                )
            title = case_data.title
            filing_date = case_data.filingDate
            if (title.strip() == "") or (filing_date.strip() == ""):
                print(f"Error: Failed to extract patent metadata after {max_attempts} attempts. {last_error}")
                raise Exception("Error: Failed to extract patent metadata after 3 attempts")

            if claims_mode == "infringement_candidate":
                documented = Gemini().extract_documented_claims(patent_content=claim_source)
                case_data.claims = documented.claims
            else:
                isolated_claims = Gemini().extract_claims(patent_content=claim_source)
                _normalize_isolated_claims_for_import(isolated_claims)
                validated, error_message = isolated_claims.verify_isolated_claims()
                if not validated:
                    print(f"Error: Failed to extract claims after {max_attempts} attempts. {error_message}")
                    raise Exception(f"Error: Failed to extract claims after {max_attempts} attempts. {error_message}")
                final_claims = {}
                for i in range(len(isolated_claims.claims)):
                    claim = isolated_claims.claims[i]
                    final_claims[str(i)] = claim.model_dump()
                from feature_matrix import fill_missing_features_on_claims
                fill_missing_features_on_claims(final_claims)
                case_data.claims = final_claims
            return case_data
        except Exception as e:
            last_error = e
            attempt += 1
            if hasattr(e, 'message'):
                message = e.message
            else:
                message = str(e)
            print(f"\nLOG: Attempt {attempt} failed: {message} : {last_error}")
            if attempt >= max_attempts:
                print(f"\nMAX_ATTEMPTS_ERROR: Failed to extract patent metadata after {max_attempts} attempts")
                return None
            time.sleep(base_delay * attempt)
            return passToGeminiForMetadata(
                text=metadata_content,
                claims_content=claims_content,
                max_attempts=max_attempts,
                base_delay=base_delay,
                attempt=attempt,
                claims_mode=claims_mode,
                default_source=default_source
            )

#**********patent page fetch, parsing, and search-URL collection helpers.**************

def htmlToText(html:str, selector:str):
    soup = BeautifulSoup(html, "html.parser")
    text_content = soup.get_text(separator='\n', strip=True)
    return text_content

def performSearch(url:str, session:requests.Session = None):
    if session is None:
        session = requests.Session()
        session.headers.update(SESSION_HEADERS)
    response = session.get(url, timeout=SEARCH_TIMEOUT)
    response.raise_for_status()
    html_content = response.text
    return html_content

def fetchCaseData(url:str, session:requests.Session = None, selector:str = ''):
    if session is None:
        session = requests.Session()
        session.headers.update(SESSION_HEADERS)
    response = session.get(url, timeout=SEARCH_TIMEOUT)
    response.raise_for_status()
    html_content = response.text
    text_content = htmlToText(html_content, selector)
    return text_content

def get_case_datas(
    urlIsolatorInstance: CaseDataUrlFromSearchResults, 
    case_data_url:str, 
    session:requests.Session = None, 
    selector:str = '',
    count:int = 0):
    try:
        if 'patents.google.com' in case_data_url:
            html_content = performSearch(case_data_url, session)
            gp = GooglePatents()
            sections = gp.isolate_patent_sections(html_content)
            metadata_content = gp.content_for_metadata_extraction(sections)
            claims_content = gp.content_for_claims_extraction(sections)
            caseData = passToGeminiForMetadata(
                metadata_content,
                claims_content=claims_content,
                default_source="Google Patents",
                claims_mode="infringement_candidate",
            )
        else:
            caseDataHtml = fetchCaseData(case_data_url, session, selector)
            caseData = passToGeminiForMetadata(
                str(caseDataHtml),
                default_source="Free Patents Online",
                claims_mode="infringement_candidate",
            )
        if caseData is None:
            return None
        return caseData
    except (ConnectionResetError, requests.exceptions.ConnectionError) as e:
        print(f"\nERROR: Connection reset error ({count + 1} of 3): {str(e)}")
        if count >= 2:  # after 3 attempts (count 0,1,2) give up
            raise e
        time.sleep(2)
        session.close()
        session = requests.Session()
        session.headers.update(SESSION_HEADERS)
        return get_case_datas(urlIsolatorInstance, case_data_url, session, selector, count + 1)
    except Exception as e:
        print(f"\nERROR: Error getting case data: {str(e)}")
        raise e

def _is_fpo_result_list_url(url: str) -> bool:
    """Skip FPO pagination / result-index links; keep patent detail pages."""
    if not url:
        return True
    return "result.html" in url.split("?", 1)[0]


def _collect_case_data_urls_for_keyword_groups(
    keywords: list[str],
    source: dict,
    count: int = 0,
) -> tuple[list[str], CaseDataUrlFromSearchResults | None]:
    """
    Run one search per keyword chunk, merge unique result URLs.

    Returns (urls, last_isolator). Isolator may be None if every chunk failed
    before producing HTML; callers should still handle empty urls.
    """
    selector = source.get("url_builder_selector", "")
    keyword_groups = chunk_keywords_for_search(keywords)
    if not keyword_groups:
        print("LOG: No usable keywords for patent search")
        return [], None

    url_builder = SearchUrlBuilderByKeywords(url=source.get("search_url", ""))
    seen_urls: set[str] = set()
    case_data_urls: list[str] = []
    last_isolator = None
    connection_errors = 0

    for group_idx, group in enumerate(keyword_groups, start=1):
        try:
            search_url = url_builder.build_url(
                keywords=group,
                country="",
                selector=selector,
            )
        except Exception as e:
            print(f"\nERROR: Error building {source.get('title')} URL (group {group_idx}): {e}")
            raise

        session = requests.Session()
        session.headers.update(SESSION_HEADERS)
        try:
            search_results_html = performSearch(search_url, session)
            isolator = CaseDataUrlFromSearchResults(
                html_content=search_results_html,
                ids=source.get("search_ids", {}),
                classes=source.get("search_classes", []),
                tags=source.get("search_tags", {}),
                drop_list=source.get("search_classes_to_drop", []),
            )
            last_isolator = isolator
            group_urls = isolator.isolate_case_data_urls(
                selector=selector,
                base_url=source.get("search_url", ""),
            )
            added = 0
            for url in group_urls:
                if not url or url in seen_urls:
                    continue
                if selector == "free-patents-online" and _is_fpo_result_list_url(url):
                    continue
                if len(case_data_urls) >= KEYWORD_SEARCH_MAX_URLS:
                    break
                seen_urls.add(url)
                case_data_urls.append(url)
                added += 1
            print(
                f"LOG: {source.get('title')} group {group_idx}/{len(keyword_groups)} "
                f"-> {len(group_urls)} raw URLs, {added} new "
                f"(total unique {len(case_data_urls)})"
            )
            if len(case_data_urls) >= KEYWORD_SEARCH_MAX_URLS:
                print(
                    f"LOG: Reached KEYWORD_SEARCH_MAX_URLS={KEYWORD_SEARCH_MAX_URLS}; "
                    f"stopping further keyword groups for {source.get('title')}"
                )
                break
        except (ConnectionResetError, requests.exceptions.ConnectionError) as e:
            connection_errors += 1
            print(f"\nERROR: Connection reset on {source.get('title')} group {group_idx}: {e}")
            if count >= 2:
                raise
        except Exception as e:
            print(f"\nERROR: Error searching {source.get('title')} group {group_idx}: {e}")
            raise
        finally:
            session.close()

        time.sleep(1)

    if not case_data_urls and connection_errors and count < 2:
        time.sleep(2)
        return _collect_case_data_urls_for_keyword_groups(keywords, source, count + 1)

    print(f"LOG: Case Data URLs List ({source.get('title')}):")
    for index, case_data_url in enumerate(case_data_urls, start=1):
        print(f"LOG: {index}: {case_data_url}")
    print(f"Case Data URLs Length: {len(case_data_urls)}")
    return case_data_urls, last_isolator

#*************Free Patents Online/Google Patents search, deduplication, live search, and patent infringement helper.*****

def searchFreePatentsOnline(keywords: list[str], count: int = 0):
    resultCasesList = []
    selector = SOURCES[0].get("url_builder_selector", "")
    source = SOURCES[0]

    try:
        caseDataUrlsList, caseDataUrlIsolator = _collect_case_data_urls_for_keyword_groups(
            keywords=keywords,
            source=source,
            count=count,
        )
    except (ConnectionResetError, requests.exceptions.ConnectionError) as e:
        print(f"\nERROR: Connection reset error: {str(e)}")
        if count >= 2:
            raise e
        time.sleep(2)
        return searchFreePatentsOnline(keywords, count + 1)
    except Exception as e:
        print(f"\nERROR: Error performing search for free patents online: {str(e)}")
        raise e

    if not caseDataUrlsList:
        print("LOG: Result Cases List: 0")
        return resultCasesList
    if caseDataUrlIsolator is None:
        caseDataUrlIsolator = CaseDataUrlFromSearchResults(
            html_content="",
            ids=source.get("search_ids", {}),
            classes=source.get("search_classes", []),
            tags=source.get("search_tags", {}),
            drop_list=source.get("search_classes_to_drop", []),
        )

    session = requests.Session()
    session.headers.update(SESSION_HEADERS)
    for caseDataUrl in _tqdm(caseDataUrlsList, desc="Fetching Case Data for free patents Urls"):
        try:
            caseData = get_case_datas(caseDataUrlIsolator, caseDataUrl, session, selector)
            if caseData is None:
                print(f"\nWARN: No case data for URL: {caseDataUrl}")
                continue
            patent_id = str(caseDataUrl.split("/")[-1]).split(".")[0]
            caseDataDict = _live_result_to_dict(caseData, case_id=patent_id)
            caseDataDict["url"] = caseDataUrl
            caseDataDict["source"] = "free_patents_online"
            resultCasesList.append(caseDataDict)
            time.sleep(DEFAULT_LLM_DELAY)
        except (ConnectionResetError, requests.exceptions.ConnectionError) as e:
            print(f"\nERROR: Skipping URL after retries: {caseDataUrl} — {str(e)}")
        except Exception as e:
            print(f"\nERROR: Skipping URL: {caseDataUrl} — {str(e)}")
    session.close()
    print(f"LOG: Result Cases List: {len(resultCasesList)}")
    return resultCasesList


def searchGooglePatents(keywords: list[str], count: int = 0):
    resultCasesList = []
    selector = SOURCES[1].get("url_builder_selector", "")
    source = SOURCES[1]

    try:
        caseDataUrlsList, caseDataUrlIsolator = _collect_case_data_urls_for_keyword_groups(
            keywords=keywords,
            source=source,
            count=count,
        )
    except (ConnectionResetError, requests.exceptions.ConnectionError) as e:
        print(f"\nERROR: Connection reset error: {str(e)}")
        if count >= 2:
            raise e
        time.sleep(2)
        return searchGooglePatents(keywords, count + 1)
    except Exception as e:
        print(f"\nERROR: Error performing search for Google Patents: {str(e)}")
        raise e

    if not caseDataUrlsList:
        print("LOG: Result Cases List: []")
        return resultCasesList
    if caseDataUrlIsolator is None:
        caseDataUrlIsolator = CaseDataUrlFromSearchResults(
            html_content="",
            ids=source.get("search_ids", {}),
            classes=source.get("search_classes", []),
            tags=source.get("search_tags", {}),
            drop_list=source.get("search_classes_to_drop", []),
        )

    session = requests.Session()
    session.headers.update(SESSION_HEADERS)
    for caseDataUrl in _tqdm(caseDataUrlsList, desc="Fetching Case Data for google patents Urls"):
        try:
            caseData = get_case_datas(caseDataUrlIsolator, caseDataUrl, session, selector)
            if caseData is None:
                print(f"\nWARN: No case data for URL: {caseDataUrl}")
                continue
            if "/en" in caseDataUrl:
                patent_id = str(caseDataUrl.split("/")[-2])
            else:
                patent_id = str(caseDataUrl.split("/")[-1])
            caseDataDict = _live_result_to_dict(caseData, case_id=patent_id)
            caseDataDict["url"] = caseDataUrl
            caseDataDict["source"] = "google_patents"
            resultCasesList.append(caseDataDict)
            time.sleep(DEFAULT_LLM_DELAY)
        except (ConnectionResetError, requests.exceptions.ConnectionError) as e:
            print(f"\nERROR: Skipping URL after retries: {caseDataUrl} — {str(e)}")
        except Exception as e:
            print(f"\nERROR: Skipping URL: {caseDataUrl} — {str(e)}")
    session.close()
    print(f"LOG: Result Cases List: {len(resultCasesList)}")
    return resultCasesList

def alreadyExists(patent:dict, merged_results:list[dict]):
    patent_id = patent.get('_id') or patent.get('case_id')
    patent_title = patent.get('title')
    for result in merged_results:
        result_id = result.get('_id') or result.get('case_id')
        if patent_id and result_id and result_id == patent_id:
            return True
        if patent_title and result.get('title') == patent_title:
            return True
        if patent.get('case_id') and result.get('case_id') == patent.get('case_id'):
            return True
        if patent.get('patent_id') and result.get('patent_id') == patent.get('patent_id'):
            return True
    return False

def performLiveSearch(
    keywords:list[str], 
    country:str, 
    ref_case_title: str = '', 
    ref_case_id: str = '',
    titles: list[str] = [],
    ids: list[str] = [],
    ):
    """
    Run live patent discovery on Free Patents Online and Google Patents, then merge
    and deduplicate results.

    Searches both sources with the given keywords. Each source's hits are filtered
    before merge so the reference case and prior hits are not returned again.

    Checks performed on each candidate result (per source):
        - Exact title match against ``titles`` (includes ``ref_case_title`` and titles
          accepted from earlier hits in this run).
        - Exact case id match against ``ids`` (includes ``ref_case_id`` and ids from
          earlier hits; case id is normalized via the last ``_`` segment).
        - Near-duplicate title via ``checkSimilarTitleExists`` (cosine similarity >
          ``TITLE_SIMILARITY_THRESHOLD``, 0.85).

    After both searches, Free Patents Online results are kept as the base list. Google
    Patents results are appended only when ``alreadyExists`` finds no duplicate by
    ``_id``, ``title``, ``case_id``, or ``patent_id`` in the merged list.

    Connection and other errors from either source are logged; the other source's
    results are still returned when possible.

    Args:
        keywords: Search terms passed to both scrapers.
        country: Reserved for scope filtering (not applied in this function yet).
        ref_case_title: Reference case title excluded from results.
        ref_case_id: Reference case id excluded from results.
        titles: Seed list of titles to skip (mutated in place as new titles are accepted).
        ids: Seed list of case ids to skip (mutated in place as new ids are accepted).

    Returns:
        list[dict]: Merged, deduplicated patent case dicts ready for infringement analysis.
    """
    free_patents_results = []
    titles.append(ref_case_title)
    ids.append(ref_case_id)
    try:
        free_patents_results = searchFreePatentsOnline(keywords)
        for result in free_patents_results:
            title = result['title'].strip()
            case_id = result.get('case_id', '').strip().split('_')[-1]
            if (title in titles) or (case_id in ids) or checkSimilarTitleExists(title, titles):
                free_patents_results.remove(result)
                continue
            titles.append(title)
            ids.append(case_id)
    except (ConnectionResetError, requests.exceptions.ConnectionError) as e:
        print(f"\nERROR: Free Patents Online search failed after retries: {str(e)}")
    except Exception as e:
        print(f"\nERROR: Free Patents Online search failed: {str(e)}")

    google_patents_results = []
    try:
        google_patents_results = searchGooglePatents(keywords)
        for result in google_patents_results:
            title = result['title'].strip()
            case_id = result.get('case_id', '').strip().split('_')[-1]
            if (title in titles) or (case_id in ids) or checkSimilarTitleExists(title, titles):
                google_patents_results.remove(result)
                continue
            titles.append(title)
            ids.append(case_id)
    except (ConnectionResetError, requests.exceptions.ConnectionError) as e:
        print(f"\nERROR: Google Patents search failed after retries: {str(e)}")
    except Exception as e:
        print(f"\nERROR: Google Patents search failed: {str(e)}")
    # TODO: Change to all results when new version is ready
    merged_results = list(free_patents_results)
    for patent in google_patents_results:
        if not alreadyExists(patent, merged_results):
            merged_results.append(patent)
    return merged_results

def performInfringementAnalysis(reference_claims:list[str], infringing_claims:list[str], context:str):
    infringement_analysis = Gemini().analyze_infringements(reference_claims, infringing_claims, context)
    return infringement_analysis

def searchPatentSources(
    keywords:list[str], 
    country:str, 
    reference_claims:list, 
    ref_case_title: str = '', 
    ref_case_id: str = '',
    titles_to_avoid: list[str] = [],
    ids_to_avoid: list[str] = [],
    search_type: str = 'generic',
    case_id: str = '',
    ref_claim_flag: str = 'original',
    ):
    searchResults = []
    infringement_analysis_results = []
    created_ids = []
    status_key = f"{search_type}_claims_patent_analysis"
    ref_texts, ref_indices = normalize_reference_claim_entries(reference_claims)
    flag = str(ref_claim_flag or 'original').strip().lower()
    if flag not in ('market', 'original'):
        flag = 'original'
    if not ref_texts:
        print(f'\nLOG: Skipping patent search ({search_type}) — no reference claims')
        return [], []
    if case_id:
        from database import getDataById, connect_to_database
        from env_controller import getCaseDatabaseName
        existing_case = getDataById(connect_to_database(), getCaseDatabaseName(), case_id)
        for inf in (existing_case or {}).get('infringements') or []:
            if inf.get('product_id'):
                continue
            cid = str(inf.get('case_id') or '').strip()
            if not cid and str(inf.get('_id', '')).startswith('patent_'):
                cid = str(inf['_id']).split('_')[1]
            if cid:
                ids_to_avoid.append(cid)
                ids_to_avoid.append(cid.split('_')[-1])
            title = str(inf.get('title') or '').strip()
            if title:
                titles_to_avoid.append(title)
    # Perform Live Patent Search
    try:
        found_ids = []
        results = performLiveSearch(
            keywords=keywords, 
            country=country, 
            ref_case_title=ref_case_title, 
            ref_case_id=ref_case_id,
            titles=titles_to_avoid,
            ids=ids_to_avoid
            )
        for result in results:
            foundId = result.get('_id') or result.get('case_id')
            if not foundId:
                continue
            foundTitle = result.get('title', '')
            if foundId in ids_to_avoid:
                continue
            if foundTitle in titles_to_avoid:
                continue
            found_ids.append(foundId)
            searchResults.append(result)
        patent_sources = Gemini().get_patent_sources(found_ids)
        for patent in patent_sources.patents:
            for result in searchResults:
                result_id = result.get('_id') or result.get('case_id')
                if patent.id == result_id:
                    result['source'] = patent.source
                    result['country'] = patent.country
                    break
    except Exception as e:
        print(f'\nERROR: LiveSearch: Error performing live search: {str(e)}')
        case_model.update_infringement_analysis_flags(
            case_id=case_id,
            update_type='error',
            error_message='Live SearchError: ' + str(e)
        )
        raise e
    # Perform Infringement Analysis (same shape as products: similar_claims + justification)
    try:
        sources = []
        for result in searchResults:
            try:
                infringing_claims = claims_to_strings(result.get('claims', []))
                if not infringing_claims:
                    print(f"\nLOG: Skipping patent {result.get('_id')} — no extractable claims")
                    continue
                infringement_analysis = Gemini().analyze_product_infringements(
                    ref_texts,
                    infringing_claims,
                    ref_claim_indices=ref_indices,
                    ref_claim_flag=flag,
                )
                result['similar_claims'] = [
                    item.model_dump() if hasattr(item, 'model_dump') else item
                    for item in infringement_analysis
                ]
                result['similar_claims'] = filter_similar_claims(result['similar_claims'])
                result.pop('gemini_infringement', None)
                result['infringements'] = []
                result['claims'] = infringing_claims

                result['_id'] = 'patent_' + str(result.get('_id', '')) + '_' + str(datetime.now().strftime('%Y%m%d%H%M%S'))
                result = filter_infringement_entry(result)
                creation_result = infringement_model.create_infringement(
                    result,
                    parent_case_id=case_id or None,
                )
                if creation_result['success']:
                    created_ids.append(creation_result['infringement_id'])
                    sources.append(result.get('source', ''))
                infringement_analysis_results.append(result)
                if case_id:
                    case_model.update_case(case_id, {'infringement_sources': sources})
            except Exception as e:
                print(f'\nERROR: Error analyzing patent infringements: {str(e)}')
                continue
        return infringement_analysis_results, created_ids
    except Exception as e:
        print(f'\nERROR: LiveSearch: Error performing infringement analysis: {str(e)}')
        case_model.update_infringement_analysis_flags(
            case_id=case_id,
            update_type='error',
            error_message='Live SearchError: ' + str(e)
        )
        raise e
    return [], []

# New Search Functions

def searchPatentSourcesNew(
    keywords:list[str], 
    country:str, 
    reference_claims:list[str], 
    context:str):
    
    all_patent_details = []
    # TODO: Perform Live Patent Search
    try:
        # Patent Search
        google_patents = GooglePatents()
        google_patents_urls = google_patents.initial_search_results(keywords)
        print(f"LOG: Google Patents URLs({len(google_patents_urls)})")
        search_urls = []
        for data in _tqdm(google_patents_urls, desc="Fetching Google Patents Details"):
            search_urls.append(data['case_data'])
            case_details = google_patents.get_single_patent_details(data['case_data'])
            if case_details is not None:
                data['url'] = data['case_data']
                data['case_data'] = case_details
                all_patent_details.append(data)
            else:
                continue
        if len(all_patent_details) > 0:
            print(f"LOG: Google Patents Details({len(all_patent_details)})")
        else:
            print(f"LOG: Google Patents Details({len(all_patent_details)})")
        free_patents = FreePatentsOnline()
        free_patents_urls = free_patents.initial_search_results(keywords)
        print(f"LOG: Free Patents Online URLs({len(free_patents_urls)})")
        search_urls = []
        for data in _tqdm(free_patents_urls, desc="Fetching Free Patents Online Details"):
            search_urls.append(data['case_data'])
            case_details = free_patents.get_single_patent_details(data['case_data'])
            if case_details is not None:
                data['url'] = data['case_data']
                data['case_data'] = case_details
                all_patent_details.append(data)
            else:
                continue
        if len(all_patent_details) > 0:
            print(f"LOG: Free Patents Online Details({len(all_patent_details)})")
        else:
            print(f"LOG: Free Patents Online Details({len(all_patent_details)})")
        # Get Details using Gemini
        patent_details_final = []
        for data in _tqdm(all_patent_details, desc="Isolating MetaData"):
            case_details = passToGeminiForMetadata(str(data['case_data']))
            if case_details is not None:
                data.pop('case_data')
                for key, value in case_details.model_dump().items():
                    data[key] = value
                patent_details_final.append(data)
            else:
                continue
        if len(patent_details_final) > 0:
            print(f"LOG: Processed Patents with MetaData({len(patent_details_final)}) : {json.dumps(patent_details_final[0], indent=4)}")
        else:
            print(f"LOG: Processed Patents with MetaData({len(patent_details_final)})")
        return patent_details_final
        #TODO: Infringement Analysis
    except Exception as e:
        print(f'\nERROR: LiveSearch: Error performing live search: {str(e)}')
        raise e

