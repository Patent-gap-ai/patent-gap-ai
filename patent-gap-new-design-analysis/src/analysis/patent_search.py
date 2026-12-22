"""Live search for patents similar to the reference patent (Backend performLiveSearch, without the LLM).

1. Search Google Patents (JSON endpoint, HTML scraper as fallback) and Free Patents Online with the
   keywords, a few keywords per query (like Backend chunk_keywords_for_search).
2. Merge, drop the reference patent, patents already on the case and near-duplicate titles.
3. Fetch each remaining patent's page from Google Patents and split its claims with rules.
Backend sent every hit to Gemini for metadata + claims; that is no longer needed.
"""
from __future__ import annotations

import html
import re
import sys
import time
from difflib import SequenceMatcher
from urllib.parse import quote

import requests

from web_scraper.web_scraper import TimeoutSession

from src.analysis.claims import clean_text, country_from_id, split_claims, title_from_sections

GOOGLE_PATENTS = "https://patents.google.com"
KEYWORDS_PER_QUERY = 3
MAX_QUERIES = 4
RESULTS_PER_QUERY = 20
TITLE_SIMILARITY_THRESHOLD = 0.85
REQUEST_DELAY_S = 1.0
TIMEOUT_S = 15
BUSY_STATUS = (429, 503)          # the site asks us to slow down
BUSY_WAIT_S = 45                  # wait once this long, then try one more time
MAX_FAILED_PAGES_IN_A_ROW = 5     # candidate pages that could not be read: stop asking the site
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"),
    "Accept-Language": "en-US,en;q=0.9",
}


class PatentSearchFailed(RuntimeError):
    """The search did not work (blocked, network error). This is NOT the same as "0 patents found"."""


# Every bucket searches with the same case keywords, so each search is sent once per analysis and its result is
# reused. A source that refused a request is not asked again in this analysis.
_HITS: dict = {}                  # (source, keywords, country) -> hits
_REFUSED: dict[str, str] = {}     # source -> error


def reset_search_state() -> None:
    """Start of a new analysis (pipeline.prepare_case)."""
    _HITS.clear()
    _REFUSED.clear()


def _search_once(source: str, group: list[str], country: str, search) -> list[dict]:
    key = (source, tuple(group), country)
    if key not in _HITS:
        if source in _REFUSED:
            raise PatentSearchFailed(_REFUSED[source])
        try:
            _HITS[key] = search()
        except PatentSearchFailed as exc:
            _REFUSED[source] = str(exc)
            raise
        finally:
            time.sleep(REQUEST_DELAY_S)
    return _HITS[key]


def log(message: str) -> None:
    # stderr: stdout is the MCP channel when this runs inside the tool server
    print(f"[patent-search] {message}", file=sys.stderr, flush=True)


def normalize_id(patent_id: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (patent_id or "").upper())


def base_number(patent_id: str) -> str:
    """US9710058B2 -> 9710058 (to match the same patent across sources and kind codes)."""
    match = re.match(r"^[A-Z]{0,2}(\d+)", normalize_id(patent_id))
    return match.group(1).lstrip("0") if match else normalize_id(patent_id)


def keyword_groups(keywords: list[str]) -> list[list[str]]:
    words = [k.strip() for k in keywords if isinstance(k, str) and k.strip()]
    groups = [words[i:i + KEYWORDS_PER_QUERY] for i in range(0, len(words), KEYWORDS_PER_QUERY)]
    return groups[:MAX_QUERIES]


def _strip_tags(text: str) -> str:
    return clean_text(html.unescape(re.sub(r"<[^>]+>", " ", text or "")))


# -- search sources -----------------------------------------------------------
def search_google_patents(session: requests.Session, group: list[str], country: str = "") -> list[dict]:
    query = "q=" + "+".join(f"({quote(k)})" for k in group) + f"&num={RESULTS_PER_QUERY}"
    if country:
        query += f"&country={country}"
    url = f"{GOOGLE_PATENTS}/xhr/query?url={quote(query, safe='')}&exp="
    hits = []
    json_error = ""
    try:
        response = session.get(url, timeout=TIMEOUT_S)
        if response.status_code in BUSY_STATUS:
            log(f"Google Patents is busy ({response.status_code}); waiting {BUSY_WAIT_S} seconds")
            time.sleep(BUSY_WAIT_S)
            response = session.get(url, timeout=TIMEOUT_S)
            if response.status_code in BUSY_STATUS:
                raise PatentSearchFailed(f"Google Patents is refusing searches for now (HTTP {response.status_code}, "
                                         "too many requests). Wait a few hours before the next analysis")
        response.raise_for_status()
        for cluster in (response.json().get("results") or {}).get("cluster") or []:
            for item in cluster.get("result") or []:
                patent = item.get("patent") or {}
                pid = patent.get("publication_number") or ""
                if not pid and item.get("id"):                    # "patent/US9710058B2/en"
                    parts = str(item["id"]).split("/")
                    pid = parts[1] if len(parts) > 1 else ""
                pid = normalize_id(pid)
                if pid:
                    hits.append({"_id": pid, "title": _strip_tags(patent.get("title", "")),
                                 "source": "google_patents", "owners": [_strip_tags(patent.get("assignee", ""))]})
        return hits
    except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
        json_error = f"{type(exc).__name__}: {str(exc)[:150]}"
        log(f"Google Patents JSON search failed ({exc}); trying the HTML scraper")
    try:
        from web_scraper.google_patents import GooglePatents
        for item in GooglePatents().initial_search_results(group) or []:
            pid = normalize_id(item.get("patent_id", ""))
            if pid:
                hits.append({"_id": pid, "title": item.get("title", ""), "source": "google_patents",
                             "owners": item.get("owners") or []})
    except Exception as exc:  # noqa: BLE001 - one failed source must not stop the other
        log(f"Google Patents HTML search failed: {exc}")
    if not hits:
        raise PatentSearchFailed(f"Google Patents: {json_error}")
    return hits


def search_free_patents_online(group: list[str]) -> list[dict]:
    hits = []
    try:
        from web_scraper.free_patents_online import FreePatentsOnline
        for item in FreePatentsOnline().initial_search_results(group) or []:
            raw = normalize_id(item.get("patent_id", ""))
            if not raw:
                continue
            pid = raw if re.match(r"^[A-Z]{2}", raw) else "US" + raw
            hits.append({"_id": pid, "title": item.get("title", ""), "source": "free_patents_online",
                         "url": item.get("case_data", "")})
    except Exception as exc:  # noqa: BLE001
        log(f"Free Patents Online search failed: {exc}")
        raise PatentSearchFailed(f"Free Patents Online: {type(exc).__name__}: {str(exc)[:150]}") from exc
    return hits


# -- details ------------------------------------------------------------------
def fetch_patent_claims(patent_id: str) -> dict | None:
    """Title, abstract and numbered claims of one patent from its Google Patents page."""
    try:
        from web_scraper.google_patents import GooglePatents
        gp = GooglePatents()
        data = gp.search_by_id(patent_id)
        url = gp.get_patent_page_url(patent_id) or f"{GOOGLE_PATENTS}/patent/{patent_id}/en"
    except Exception as exc:  # noqa: BLE001
        log(f"{patent_id}: details failed ({exc})")
        return None
    if not data:
        return None
    sections = data.get("sections") or {}
    claims = [text for _n, text in split_claims(sections.get("claims") or data.get("claims_content") or "")]
    if not claims:
        return None
    return {"title": title_from_sections(sections, patent_id),
            "abstract": clean_text(re.sub(r"^\s*Abstract\s*", "", sections.get("abstract") or ""))[:2000],
            "claims": claims, "url": url}


# -- the whole search -----------------------------------------------------------
def similar_title(title: str, titles: list[str]) -> bool:
    t = title.strip().lower()
    return any(SequenceMatcher(None, t, other.strip().lower()).ratio() > TITLE_SIMILARITY_THRESHOLD
               for other in titles if other)


def search_candidates(keywords: list[str], country: str, exclude_ids: list[str], exclude_titles: list[str],
                      max_results: int) -> tuple[list[dict], dict]:
    """Return (candidates with claims, stats). Each candidate:
    {"_id", "case_id", "title", "abstract", "claims", "url", "source", "country", "owners"}."""
    session = TimeoutSession()
    session.headers.update(HEADERS)
    stats = {"queries": 0, "hits": 0, "skipped_known": 0, "skipped_duplicate": 0, "no_claims": 0,
             "source_errors": []}
    excluded = {base_number(i) for i in exclude_ids if i}
    titles = [t for t in exclude_titles if t]

    # Backend performLiveSearch: Free Patents Online is searched first and its hits are the base list; Google
    # Patents hits are appended after them (duplicates are removed below), for every keyword group.
    fpo_hits: list[dict] = []
    google_hits: list[dict] = []
    for group in keyword_groups(keywords):
        stats["queries"] += 1
        try:
            fpo_hits += _search_once("free_patents_online", group, "", lambda: search_free_patents_online(group))
        except PatentSearchFailed as exc:
            stats["source_errors"].append(str(exc))
        try:
            google_hits += _search_once("google_patents", group, country,
                                        lambda: search_google_patents(session, group, country))
        except PatentSearchFailed as exc:
            stats["source_errors"].append(str(exc))
    merged = fpo_hits + google_hits
    if not merged and stats["source_errors"]:
        session.close()
        raise PatentSearchFailed("; ".join(dict.fromkeys(stats["source_errors"])))
    stats["hits"] = len(merged)

    picked: list[dict] = []
    for hit in merged:
        number = base_number(hit["_id"])
        if number in excluded:
            stats["skipped_known"] += 1
            continue
        if hit.get("title") and similar_title(hit["title"], titles):
            stats["skipped_duplicate"] += 1
            continue
        excluded.add(number)
        if hit.get("title"):
            titles.append(hit["title"])
        picked.append(hit)

    candidates: list[dict] = []
    failed_in_a_row = 0
    for hit in picked:
        if len(candidates) >= max_results:
            break
        if failed_in_a_row >= MAX_FAILED_PAGES_IN_A_ROW:
            stats["source_errors"].append(f"Google Patents: {failed_in_a_row} patent pages in a row could not be read")
            break
        details = fetch_patent_claims(hit["_id"])
        time.sleep(REQUEST_DELAY_S)
        if not details:
            stats["no_claims"] += 1
            failed_in_a_row += 1
            continue
        failed_in_a_row = 0
        candidates.append({
            "_id": hit["_id"], "case_id": hit["_id"],
            "title": details["title"] or hit.get("title", ""),
            "abstract": details["abstract"], "claims": details["claims"],
            "url": details["url"] or hit.get("url", ""), "source": hit["source"],
            "country": country_from_id(hit["_id"]),
            "owners": [o for o in hit.get("owners") or [] if o],
        })
    session.close()
    if picked and not candidates:
        raise PatentSearchFailed(f"{len(picked)} patents were found, but the claims of none could be read")
    return candidates, stats