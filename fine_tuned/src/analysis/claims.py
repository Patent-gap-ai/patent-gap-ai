"""Plain-code helpers for patent claims (no LLM).

Backend sent every patent page to Gemini to pull out the title and claims. Google Patents pages already
have a clean claims section, so here the claims are split with rules, and an LLM is used only for the
parts that need judgement (claim types, market language, keywords; see llm_tasks.py).
"""
from __future__ import annotations

import re
from typing import Any

from bs4 import BeautifulSoup

CLAIM_TYPES = ("asserted_claim", "independent_claim", "core_claim", "pivotal_claim")
# claim_type -> bucket name used by the search/compare tools and the status flags
BUCKET_OF_TYPE = {"asserted_claim": "asserted", "independent_claim": "independent",
                  "core_claim": "core", "pivotal_claim": "pivotal"}
BUCKETS = ("asserted", "independent", "core", "pivotal")

_STATUS_WORDS = {"active", "expired", "pending", "abandoned", "withdrawn", "ceased", "lapsed",
                 "active, expires", "expired - lifetime", "expired - fee related", "application"}
_PARENT_RE = re.compile(r"\bclaims?\s+(\d{1,3})\b", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Join the one-word-per-line text that BeautifulSoup gives for Google Patents into normal prose."""
    text = re.sub(r"\s+", " ", text or "").strip()
    text = re.sub(r"\s+([,.;:)])", r"\1", text)       # "claim 1 , further" -> "claim 1, further"
    text = re.sub(r"\(\s+", "(", text)
    return text


_CLAIMS_END_RE = re.compile(r"\b(In testimony whereof|In witness whereof|Witnesses:?\s)", re.IGNORECASE)
# Where the claims start. Old patents word it many ways: "I claim:", "What I claim is:", "Having thus described
# my invention, what I claim as new and desire to secure by Letters Patent is:", "The invention claimed is:".
_CLAIMS_MARKER_RE = re.compile(
    r"(?:\bwhat\s+(?:i|we)\s+claim(?:\s+as\s+(?:new|my\s+invention)[^:]{0,120}?)?\s+(?:is|are)"
    r"|\b(?:i|we)\s+claim(?:\s+as\s+(?:new|my\s+invention)[^:]{0,120}?)?"
    r"|\bwhat\s+is\s+claimed\s+(?:is|as\s+new[^:]{0,120}?)"
    r"|\bthe\s+invention\s+claimed\s+is"
    r"|\bclaims?\s*\(\d+\)"
    r"|\bclaims?\s*(?=:))\s*[:.\-]?\s*",
    re.IGNORECASE)
_DESCRIPTION_FALLBACK = "Patent Description (claims section not found"


def split_claims(claims_text: str) -> list[tuple[int, str]]:
    """'1. A device ... 2. The device of claim 1 ...' -> [(1, 'A device ...'), (2, 'The device ...')].

    Numbers must run 1, 2, 3 ... so a number inside a claim ('of claim 2.') does not start a new claim.
    A single unnumbered claim after "I claim:" (patents from the early 1900s) becomes claim 1.
    """
    text = clean_text(claims_text)
    from_description = text.startswith(_DESCRIPTION_FALLBACK)
    # the LAST marker: in a whole description, earlier mentions ("pointed out in the appended claim") are not it
    # a bare "I claim" counts only with its colon; "What I claim is" also without (scans lose the colon)
    markers = [m for m in _CLAIMS_MARKER_RE.finditer(text)
               if m.group(0).rstrip().endswith((":", ")", "-")) or m.group(0).lower().startswith("claim")
               or re.search(r"\s(is|are)\s*$", m.group(0).lower())]
    marker = markers[-1] if markers else None
    if marker:
        text = text[marker.end():]
    elif from_description:
        # Google Patents had no claims section and the description names no start of the claims: numbers in
        # the description ("Fig. 1. ...", "rib 2. For ...") must never be taken for claims
        return []
    # old patents: the claims end where the signature part starts
    end = _CLAIMS_END_RE.search(text)
    if end:
        text = text[:end.start()].strip()
    starts: list[tuple[int, int, int]] = []      # (claim number, match start, text start)
    expected, pos = 1, 0
    while True:
        # the next number, or the one after it: scans sometimes lose a claim number ("1. ... 3. ...")
        found = [m for m in (re.compile(rf"(?:^|(?<=[\s.;]))({n})\s*[.)]\s*(?=[A-Z])").search(text, pos)
                             for n in (expected, expected + 1)) if m]
        if not found:
            break
        match = min(found, key=lambda m: m.start())
        number = int(match.group(1))
        starts.append((number, match.start(), match.end()))
        expected, pos = number + 1, match.end()
    if not starts:
        # Old patents with a single claim do not number it: "I claim: As an article of manufacture, a paper
        # clip ..." Only after a claims marker, so a description without claims never becomes a claim.
        single = re.sub(r"\.\s+[A-Z]$", ".", text.strip(" ;:"))      # OCR leftovers such as "... arms. I"
        single = re.sub(r"^\S{1,3}[.)]\s+(?=[A-Z])", "", single)        # a scanned claim number: "zl. A soft ..."
        return [(1, single)] if marker and len(single) >= 40 and single[:1].isupper() else []
    claims = []
    for i, (number, _start, text_start) in enumerate(starts):
        end = starts[i + 1][1] if i + 1 < len(starts) else len(text)
        body = text[text_start:end].strip()
        if body:
            claims.append((number, body))
    return claims


def parent_claim(claim_text: str) -> int | None:
    """The claim number a dependent claim refers to ('The device of claim 1, ...' -> 1), else None."""
    match = _PARENT_RE.search(claim_text or "")
    return int(match.group(1)) if match else None


def country_from_id(patent_id: str) -> str:
    match = re.match(r"([A-Z]{2})", (patent_id or "").strip().upper())
    return match.group(1) if match else ""


def title_from_sections(sections: dict, patent_id: str = "") -> str:
    """Google Patents 'metadata' section lines are: application no., dates, TITLE, status, ... Pick the title."""
    pid = (patent_id or "").upper()
    for line in (sections.get("metadata") or "").split("\n"):
        line = line.strip()
        if (len(line) < 4 or not re.search(r"[A-Za-z]{3}", line) or line.lower() in _STATUS_WORDS
                or line.upper() == pid or re.fullmatch(r"[A-Z]{2}[\d/,.\-A-Z]+", line)):
            continue
        return line
    return ""


def _html_text(html: Any) -> str:
    if isinstance(html, list):
        html = "\n".join(str(h) for h in html)
    return BeautifulSoup(str(html or ""), "html.parser").get_text(separator="\n", strip=True)


def reference_from_fetched(case: dict) -> dict:
    """Title, abstract, country and numbered claims of a case created by fetch-by-id.

    Reads case["fetched_data"]["sources"]: Google Patents first, then Free Patents Online, then USPTO.
    Returns {"title", "abstract", "country", "claims": [(number, text)], "source"}.
    """
    patent_id = str(case.get("_id") or "")
    sources = ((case.get("fetched_data") or {}).get("sources") or {})
    result = {"title": "", "abstract": "", "country": country_from_id(patent_id), "claims": [], "source": ""}

    google = sources.get("google_patents") or {}
    sections = google.get("sections") or {}
    if sections:
        result["title"] = title_from_sections(sections, patent_id)
        result["abstract"] = clean_text(re.sub(r"^\s*Abstract\s*", "", sections.get("abstract") or ""))
        result["claims"] = split_claims(sections.get("claims") or google.get("claims_content") or "")
        result["source"] = "google_patents"

    if not result["claims"] and sources.get("free_patents_online"):
        text = _html_text(sources["free_patents_online"])
        claims_part = re.split(r"\bClaims:?\s*\n", text, maxsplit=1)
        result["claims"] = split_claims(claims_part[-1])
        result["source"] = result["source"] or "free_patents_online"
        if not result["title"]:
            result["title"] = clean_text(text.split("\n", 1)[0])[:200]

    uspto = sources.get("uspto")
    if isinstance(uspto, dict):
        for key in ("inventionTitle", "title", "patentTitle"):
            if not result["title"] and isinstance(uspto.get(key), str):
                result["title"] = uspto[key].strip()
        if not result["claims"] and isinstance(uspto.get("claims"), (str, list)):
            raw = uspto["claims"] if isinstance(uspto["claims"], str) else "\n".join(map(str, uspto["claims"]))
            result["claims"] = split_claims(raw)
            result["source"] = result["source"] or "uspto"

    # A case created by hand (/api/create-patent) may already carry claims and a title.
    if not result["claims"] and case.get("claims"):
        result["claims"] = [(i + 1, t) for i, t in enumerate(claims_to_strings(case.get("claims")))]
    result["title"] = result["title"] or str(case.get("title") or "")
    return result


def claims_to_strings(claims) -> list[str]:
    """Case claims (list[str], list[dict] or dict of claim objects) -> plain claim strings (Backend helper)."""
    if not claims:
        return []
    if isinstance(claims, dict):
        claims = [claims[k] for k in sorted(claims, key=_key_order)]
    strings = []
    for c in claims:
        if isinstance(c, str) and c.strip():
            strings.append(c.strip())
        elif isinstance(c, dict):
            text = c.get("text") or c.get("documented_claim") or c.get("market_language_claim") or ""
            if isinstance(text, str) and text.strip():
                strings.append(text.strip())
    return strings


def _key_order(key):
    try:
        return (0, int(key))
    except (TypeError, ValueError):
        return (1, str(key))


def bucket_entries(case_claims, bucket: str, flag: str = "original") -> list[dict]:
    """Reference claims of one bucket in the Backend shape: [{"ref_claim_index", "text", "features"}].

    flag "original" uses documented_claim, "market" uses market_language_claim (falls back to documented).
    A case whose claims are a plain list has no types: every claim counts as "asserted" (Backend 'generic').
    """
    entries = []
    if isinstance(case_claims, list):
        if bucket != "asserted":
            return []
        for i, text in enumerate(claims_to_strings(case_claims)):
            entries.append({"ref_claim_index": i + 1, "text": text})
        return entries
    if not isinstance(case_claims, dict):
        return []
    wanted = f"{bucket}_claim"
    for key in sorted(case_claims, key=_key_order):
        data = case_claims[key]
        if not isinstance(data, dict) or data.get("claim_type") != wanted:
            continue
        documented = (data.get("documented_claim") or "").strip()
        market = (data.get("market_language_claim") or "").strip()
        text = (market or documented) if flag == "market" else documented
        if not text:
            continue
        try:
            index = int(key)
        except (TypeError, ValueError):
            index = len(entries)
        entry = {"ref_claim_index": index, "text": text}
        features = data.get("features")
        if isinstance(features, list) and features:
            entry["features"] = [f for f in features if isinstance(f, str) and f.strip()]
        entries.append(entry)
    return entries


def normalize_reference_claim_entries(claims) -> tuple[list[str], list[int]]:
    """[{"ref_claim_index", "text"}] -> (texts, indices) (Backend helper, unchanged behaviour)."""
    texts: list[str] = []
    indices: list[int] = []
    for i, entry in enumerate(claims or []):
        if isinstance(entry, str):
            if entry.strip():
                texts.append(entry.strip())
                indices.append(i)
            continue
        if isinstance(entry, dict):
            text = entry.get("text") or entry.get("documented_claim") or entry.get("market_language_claim") or ""
            text = text.strip() if isinstance(text, str) else ""
            if not text:
                continue
            try:
                idx = int(entry.get("ref_claim_index", entry.get("index", i)))
            except (TypeError, ValueError):
                idx = i
            texts.append(text)
            indices.append(idx)
    return texts, indices
