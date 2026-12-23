"""Find product pages that may use the patented technology (lean port of Backend searchProductSources).

Where product links come from, in order:
  1. a grounded cloud model chosen by the router for the "web_search" task (Gemini + Google Search)
  2. Google Custom Search, when GOOGLE_API_KEY and GOOGLE_CSE_ID are in .env and step 1 left
     fewer usable links than needed
A local Ollama model cannot search the web, so with neither of these the product side is skipped
with a clear message instead of guessing links.

Quality and evidence (so only commercially credible, documented products go forward):
  - links to homepages, news/about/careers pages, search/category pages, marketplaces, social,
    reference and patent sites are dropped before any page is loaded
  - a loaded page must look like a real product page (model number, technical data, datasheet or
    manual links, buy/quote signals, spec values) and mention enough of the patent keywords
  - fetch_page_evidence() returns the page text plus datasheet/manual links and commercial
    availability signals; qualification_status() turns that plus the claim match score into
    "qualified" or "needs_review"

Not ported yet from Backend: Apify retail search, retail search-parameter generation,
product manuals enrichment, search-strategy regeneration.
"""
from __future__ import annotations

import re
import sys
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from src.envController import getEnvKey

CSE_ENDPOINT = "https://www.googleapis.com/customsearch/v1"
TIMEOUT_S = 15
MIN_PAGE_CHARS = 300
MIN_PAGE_SCORE = 6           # below this a loaded page is not treated as a product page
MIN_CLAIM_TERM_RATIO = 0.2   # share of patent keywords that must appear on the page
MIN_TERMS_FOR_RELEVANCE = 4  # with fewer keywords the relevance check is skipped
MATCH_THRESHOLD = 85         # claim match % needed for "qualified"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"),
    "Accept-Language": "en-US,en;q=0.9",
}
# marketplaces, social media and reference sites are not product pages of a maker
BLOCKED_HOSTS = (
    "amazon.", "ebay.", "walmart.", "aliexpress.", "alibaba.", "etsy.", "temu.", "wish.com",
    "youtube.", "facebook.", "instagram.", "linkedin.", "reddit.", "twitter.", "x.com", "pinterest.",
    "tiktok.", "quora.", "medium.com", "crunchbase.", "glassdoor.", "bloomberg.",
    "wikipedia.", "patents.google.", "freepatentsonline.", "patents.justia.", "uspto.gov", "espacenet.",
    "wipo.int", "epo.org", "prv.se",
)
LISTING_PATH = re.compile(r"/(search|category|categories|collections?|c|s)(/|$)|/(shop|catalog)/?$|[?&](q|query|search)=",
                          re.IGNORECASE)
NON_PRODUCT_PATH = re.compile(
    r"/(news|blogs?|press|press-releases|newsroom|careers?|jobs|investors?|investor-relations|about|"
    r"about-us|om-oss|contact|contact-us|kontakt|events|sustainability|privacy|cookies|terms|legal)(/|$)",
    re.IGNORECASE)
# path parts that still mean "homepage": /en/, /en-us/, /home, /index.html ...
HOMEPAGE_SEGMENT = re.compile(r"^([a-z]{2}([-_][a-z]{2})?|home|start|index\.(html?|php)|default\.aspx?)$",
                              re.IGNORECASE)
MODEL_NUMBER = re.compile(
    r"\b(?:model|part|article|art\.?|item|type|sku|mpn|ref\.?|order|artikel)\s*(?:no\.?|nr\.?|number|code|#)?"
    r"\s*[:#.\-]?\s*([A-Z0-9][A-Z0-9\-/.]{2,})", re.IGNORECASE)
SPEC_VALUE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s?(?:mm|cm|kg|w|kw|v|ma|hz|khz|mhz|ghz|°c|bar|psi|l/min|rpm|db|lm|mah|wh|nm|gb|mbps)\b",
    re.IGNORECASE)
DISCONTINUED = re.compile(r"\b(discontinued|end[\s-]of[\s-]life|no longer available|no longer in production|"
                          r"utgått|utgående)\b", re.IGNORECASE)
BOT_CHECK = re.compile(r"captcha|verify you are (a )?human|are you a robot|access denied|"
                       r"enable javascript and cookies", re.IGNORECASE)
TECH_TERMS = ("datasheet", "data sheet", "specification", "technical data", "technical details", "tech specs",
              "dimensions", "user manual", "installation guide", "datablad", "tekniska data",
              "specifikationer", "bruksanvisning", "technische daten", "datenblatt")
COMMERCE_TERMS = ("add to cart", "add to basket", "buy now", "buy online", "in stock", "price",
                  "request a quote", "request quote", "get a quote", "where to buy", "find a dealer",
                  "distributor", "order now", "lägg i varukorgen", "pris", "i lager", "in den warenkorb", "preis")
DOC_TYPES = (
    ("datasheet", re.compile(r"data[\s_-]?sheet|datenblatt|datablad|produktblad|product[\s_-]?sheet", re.I)),
    ("manual", re.compile(r"manual|handbook|bruksanvisning|instructions?|user[\s_-]?guide|anleitung", re.I)),
    ("installation_guide", re.compile(r"install(ation)?[\s_-]?(guide|instructions?)|montage|mounting", re.I)),
    ("specification", re.compile(r"specifications?|tech(nical)?[\s_-]?(data|specs?)", re.I)),
    ("certificate", re.compile(r"certificate|declaration[\s_-]?of[\s_-]?conformity", re.I)),
    ("brochure", re.compile(r"brochure|catalog(ue)?|leaflet", re.I)),
)
STOPWORDS = {"wherein", "comprising", "comprises", "configured", "plurality", "having", "first", "second",
             "third", "further", "according", "which", "where", "being", "thereof", "therein", "whereby",
             "said", "such", "about", "between", "within", "method", "system", "device", "apparatus",
             "claim", "includes", "including", "provided", "arranged", "adapted", "respective", "other",
             "these", "those", "their", "there", "based", "least", "each", "into", "from", "with"}


class ProductSearchUnavailable(RuntimeError):
    """No grounded model and no Google Custom Search key: products cannot be searched."""


def log(message: str) -> None:
    print(f"[product-search] {message}", file=sys.stderr, flush=True)


def host_of(url: str) -> str:
    return (urlparse(url).hostname or "").lower().removeprefix("www.")


def blocked_reason(url: str, owners: list[str]) -> str | None:
    parsed = urlparse(url or "")
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return "not an http(s) URL"
    host = host_of(url)
    if any(f".{b}" in f".{host}" for b in BLOCKED_HOSTS):   # whole domain parts: serax.com is not x.com
        return "marketplace, social or reference site"
    if LISTING_PATH.search(parsed.path + ("?" + parsed.query if parsed.query else "")):
        return "search or category page"
    if NON_PRODUCT_PATH.search(parsed.path):
        return "news, about or other non-product page"
    segments = [s for s in parsed.path.split("/") if s]
    if not parsed.query and all(HOMEPAGE_SEGMENT.match(s) for s in segments):
        return "generic homepage"
    for owner in owners:
        token = re.sub(r"[^a-z0-9]", "", (owner or "").lower().split(" ")[0])
        if len(token) >= 4 and token in host.replace(".", ""):
            return f"site of the patent owner ({owner})"
    return None


def google_cse_configured() -> bool:
    return bool(getEnvKey("google") and getEnvKey("google_cse"))


def cse_search(query: str, num: int = 10) -> list[dict]:
    response = requests.get(CSE_ENDPOINT, timeout=TIMEOUT_S, params={
        "key": getEnvKey("google"), "cx": getEnvKey("google_cse"), "q": query, "num": min(num, 10)})
    response.raise_for_status()
    return [{"name": item.get("title", ""), "url": item.get("link", ""), "seller": item.get("displayLink", ""),
             "found_by": "google_custom_search"} for item in response.json().get("items") or []]


def cse_queries(title: str, keywords: list[str]) -> list[str]:
    """Up to 2 keyword groups as product queries, plus one query aimed at datasheets/spec pages."""
    groups = [" ".join(keywords[i:i + 4]) for i in range(0, min(len(keywords), 8), 4)] or [title]
    return [f"{g} product" for g in groups] + [f"{groups[0]} datasheet specifications"]


def _keep_usable(hits: list[dict], owners: list[str], kept: list[dict], seen: set) -> None:
    for hit in hits:
        url = (hit.get("url") or "").split("#")[0]
        key = url.rstrip("/").lower()
        if not url or key in seen:
            continue
        seen.add(key)
        reason = blocked_reason(url, owners)
        if reason:
            log(f"skip {url}: {reason}")
            continue
        kept.append({**hit, "url": url})


def find_product_pages(title: str, features: list[str], keywords: list[str], owners: list[str],
                       max_results: int) -> tuple[list[dict], str]:
    """Return (hits, how) where each hit is {"name", "url", "seller", "found_by"}."""
    from ai_workflow.llm_router import NoModelAvailable
    from ai_workflow.model_manager import model_manager
    from src.analysis.llm_tasks import grounded_product_search

    hits: list[dict] = []
    how = ""
    try:
        llm = model_manager.get_model_for_task("web_search")
        if hasattr(llm, "grounded_search"):
            for attempt in (1, 2):  # one retry: grounded search often fails on rate limits/timeouts
                try:
                    hits = grounded_product_search(llm, title, features, keywords, owners, max_results * 2)
                    how = f"grounded search with {llm.key}"
                    break
                except Exception as exc:  # noqa: BLE001 - retry, then fall through to Custom Search
                    log(f"grounded search failed (attempt {attempt}): {exc}")
                    if attempt == 1:
                        time.sleep(3)
    except NoModelAvailable:
        pass
    except Exception as exc:  # noqa: BLE001 - fall through to Custom Search
        log(f"grounded search failed: {exc}")

    kept: list[dict] = []
    seen: set = set()
    _keep_usable(hits, owners, kept, seen)

    # judged on usable links: 10 homepages from grounded search no longer block the fallback
    if len(kept) < max_results and google_cse_configured():
        cse_hits = 0
        for query in cse_queries(title, keywords):
            try:
                found = cse_search(query)
                cse_hits += len(found)
                _keep_usable(found, owners, kept, seen)
            except requests.RequestException as exc:
                log(f"Custom Search failed for {query!r}: {exc}")
        how = (how + " + " if how else "") + f"Google Custom Search ({cse_hits} links)"
    if not how:
        raise ProductSearchUnavailable(
            "No way to search the web for products: add GEMINI_API_KEY (grounded search) or "
            "GOOGLE_API_KEY + GOOGLE_CSE_ID (Custom Search) to .env.")
    log(f"{len(kept)} usable product link(s) via {how}")
    return kept[: max_results * 2], how          # extra links: some pages will fail to load or be rejected


def _document_links(soup: BeautifulSoup, base_url: str, limit: int = 20) -> list[dict]:
    """Datasheet, manual, spec and certificate links on a product page."""
    docs, seen = [], set()
    for a in soup.find_all("a", href=True):
        url = urljoin(base_url, a["href"].split("#")[0].strip())
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        label = " ".join(a.get_text(" ", strip=True).split())[:200]
        haystack = f"{url} {label}".lower()
        is_pdf = urlparse(url).path.lower().endswith(".pdf")
        doc_type = next((name for name, pattern in DOC_TYPES if pattern.search(haystack)), None)
        # a non-PDF link only counts if it clearly is a document download
        if not is_pdf and not (doc_type and ("download" in haystack or doc_type in ("datasheet", "manual"))):
            continue
        seen.add(url)
        docs.append({"url": url, "type": doc_type or "pdf", "label": label})
        if len(docs) >= limit:
            break
    return docs


def _claim_terms(keywords: list[str] | None, features: list[str] | None, limit: int = 25) -> list[str]:
    """Patent keywords; without them, the most frequent technical words of the claim features."""
    terms = [k.strip().lower() for k in keywords or [] if k and len(k.strip()) > 2]
    if not terms:
        counts: dict[str, int] = {}
        for feature in features or []:
            for word in re.findall(r"[a-z][a-z\-]{4,}", str(feature).lower()):
                if word not in STOPWORDS:
                    counts[word] = counts.get(word, 0) + 1
        terms = sorted(counts, key=counts.get, reverse=True)
    return list(dict.fromkeys(terms))[:limit]


def fetch_page_evidence(url: str, keywords: list[str] | None = None,
                        features: list[str] | None = None) -> dict:
    """Load a product page and judge it.

    Returns {"url", "text", "rejected_reason", "page_score", "model_number", "documents",
    "commercial", "claim_terms_matched", "claim_term_coverage"}.
    "text" is None whenever "rejected_reason" is set.
    """
    evidence: dict = {"url": url, "text": None, "rejected_reason": None, "documents": [], "commercial": {}}
    try:
        response = requests.get(url, headers=HEADERS, timeout=TIMEOUT_S)
    except requests.RequestException as exc:
        log(f"{url}: {exc}")
        evidence["rejected_reason"] = "could not load page"
        return evidence
    if response.status_code != 200 or "html" not in response.headers.get("Content-Type", "html"):
        evidence["rejected_reason"] = f"not an HTML page (status {response.status_code})"
        return evidence
    # discontinued products often redirect to the homepage or a category page
    if response.url and response.url.rstrip("/") != url.rstrip("/"):
        redirect_reason = blocked_reason(response.url, [])
        if redirect_reason:
            evidence["rejected_reason"] = f"redirected to {redirect_reason}"
            return evidence

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav"]):
        tag.decompose()
    text = re.sub(r"\n\s*\n+", "\n", soup.get_text(separator="\n", strip=True))
    if len(text) < MIN_PAGE_CHARS:
        evidence["rejected_reason"] = "page nearly empty"
        return evidence
    if len(text) < 3000 and BOT_CHECK.search(text):
        evidence["rejected_reason"] = "bot check page"
        return evidence

    documents = _document_links(soup, response.url or url)
    lower = text.lower()
    models = [m for m in MODEL_NUMBER.findall(text) if any(c.isdigit() for c in m)]
    commerce = [term for term in COMMERCE_TERMS if term in lower]
    discontinued = bool(DISCONTINUED.search(lower))
    product_path = bool(re.search(r"/(products?|produkte?r?|produits?|p|item|model)/", urlparse(url).path, re.I))
    score = (3 * bool(models) + 3 * any(t in lower for t in TECH_TERMS) + 2 * bool(documents)
             + 2 * bool(commerce) + 2 * product_path + 2 * (len(SPEC_VALUE.findall(text)) >= 5))
    terms = _claim_terms(keywords, features)
    matched = [t for t in terms if t in lower]
    coverage = len(matched) / len(terms) if terms else 1.0

    evidence.update(
        page_score=score,
        model_number=models[0] if models else None,
        documents=documents,
        commercial={"available": bool(commerce) and not discontinued, "signals": commerce[:8],
                    "discontinued": discontinued},
        claim_terms_matched=matched,
        claim_term_coverage=round(coverage, 3),
    )
    if score < MIN_PAGE_SCORE:
        evidence["rejected_reason"] = f"weak product evidence (score {score} < {MIN_PAGE_SCORE})"
    elif len(terms) >= MIN_TERMS_FOR_RELEVANCE and coverage < MIN_CLAIM_TERM_RATIO:
        evidence["rejected_reason"] = f"low claim relevance ({len(matched)}/{len(terms)} keywords on page)"
    else:
        evidence["text"] = text
    if evidence["rejected_reason"]:
        log(f"reject {url}: {evidence['rejected_reason']}")
    return evidence


def fetch_page_text(url: str, keywords: list[str] | None = None) -> str | None:
    """Visible text of a product page, or None if it cannot be loaded or is not a credible product page."""
    return fetch_page_evidence(url, keywords)["text"]


def qualification_status(evidence: dict, match_score: float | None = None) -> dict:
    """"qualified" only with a verified page, technical documents, availability and a match >= 85%.

    match_score is the best claim match for this product, in percent (0-100).
    """
    issues = []
    if not evidence.get("text"):
        issues.append("product page not verified")
    if not evidence.get("documents"):
        issues.append("no datasheet or manual found")
    commercial = evidence.get("commercial") or {}
    if commercial.get("discontinued"):
        issues.append("possibly discontinued")
    elif not commercial.get("available"):
        issues.append("commercial availability not confirmed")
    if match_score is None:
        issues.append("no claim match score")
    elif match_score < MATCH_THRESHOLD:
        issues.append(f"claim match {match_score:.0f}% < {MATCH_THRESHOLD}%")
    return {"status": "needs_review" if issues else "qualified", "blocking_issues": issues}
