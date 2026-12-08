"""Find product pages that may use the patented technology (lean port of Backend searchProductSources).

Where product links come from, in order:
  1. a grounded cloud model chosen by the router for the "web_search" task (Gemini + Google Search)
  2. Google Custom Search, when GOOGLE_API_KEY and GOOGLE_CSE_ID are in .env
A local Ollama model cannot search the web, so with neither of these the product side is skipped
with a clear message instead of guessing links.

Not ported yet from Backend: Apify retail search, retail search-parameter generation,
product manuals enrichment, search-strategy regeneration.
"""
from __future__ import annotations

import re
import sys
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from src.envController import getEnvKey

CSE_ENDPOINT = "https://www.googleapis.com/customsearch/v1"
TIMEOUT_S = 15
MIN_PAGE_CHARS = 300
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"),
    "Accept-Language": "en-US,en;q=0.9",
}
# marketplaces, social media and reference sites are not product pages of a maker
BLOCKED_HOSTS = (
    "amazon.", "ebay.", "walmart.", "aliexpress.", "alibaba.", "etsy.", "temu.", "wish.com",
    "youtube.", "facebook.", "instagram.", "linkedin.", "reddit.", "twitter.", "x.com", "pinterest.",
    "wikipedia.", "patents.google.", "freepatentsonline.", "patents.justia.", "uspto.gov", "espacenet.",
)
LISTING_PATH = re.compile(r"/(search|category|categories|collections?|shop|catalog|c|s)(/|$)|[?&](q|query|search)=",
                          re.IGNORECASE)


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
    if any(b in host for b in BLOCKED_HOSTS):
        return "marketplace, social or reference site"
    if LISTING_PATH.search(parsed.path + ("?" + parsed.query if parsed.query else "")):
        return "search or category page"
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
            hits = grounded_product_search(llm, title, features, keywords, owners, max_results * 2)
            how = f"grounded search with {llm.key}"
    except NoModelAvailable:
        pass
    except Exception as exc:  # noqa: BLE001 - fall through to Custom Search
        log(f"grounded search failed: {exc}")

    if len(hits) < max_results and google_cse_configured():
        queries = [" ".join(keywords[i:i + 4]) + " product" for i in range(0, min(len(keywords), 8), 4)]
        cse_hits = 0
        for query in queries or [title]:
            try:
                found = cse_search(query)
                hits += found
                cse_hits += len(found)
            except requests.RequestException as exc:
                log(f"Custom Search failed for {query!r}: {exc}")
        how = (how + " + " if how else "") + f"Google Custom Search ({cse_hits} links)"
    if not how:
        raise ProductSearchUnavailable(
            "No way to search the web for products: add GEMINI_API_KEY (grounded search) or "
            "GOOGLE_API_KEY + GOOGLE_CSE_ID (Custom Search) to .env.")

    kept, seen = [], set()
    for hit in hits:
        url = (hit.get("url") or "").split("#")[0]
        key = url.rstrip("/").lower()
        if not url or key in seen:
            continue
        reason = blocked_reason(url, owners)
        if reason:
            log(f"skip {url}: {reason}")
            continue
        seen.add(key)
        kept.append({**hit, "url": url})
    return kept[: max_results * 2], how          # extra links: some pages will fail to load


def fetch_page_text(url: str) -> str | None:
    """Visible text of a product page, or None if it cannot be loaded or is nearly empty."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=TIMEOUT_S)
    except requests.RequestException as exc:
        log(f"{url}: {exc}")
        return None
    if response.status_code != 200 or "html" not in response.headers.get("Content-Type", "html"):
        return None
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav"]):
        tag.decompose()
    text = re.sub(r"\n\s*\n+", "\n", soup.get_text(separator="\n", strip=True))
    return text if len(text) >= MIN_PAGE_CHARS else None
