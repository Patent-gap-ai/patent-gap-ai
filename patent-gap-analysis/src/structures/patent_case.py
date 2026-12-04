"""Turn a fetch-by-id result into a case document with the same fields as Backend's cases, and check it.

Backend (controller.fetchById) built the case from USPTO, else Google Patents, else Free Patents Online,
and used Gemini to read titles, dates and claims out of the page text. Here the same fields are read
with rules from what fetch_by_id already returned (Google Patents pages are well structured), and all
three sources are merged: USPTO first, then Google Patents, then Free Patents Online, field by field.

Fields (Backend name -> where it comes from):
  title, status, description, currentStatusCode, currentStatusDate, filingDate, documents, document_urls,
  keywords, claims, claim_features, attorneys, inventors, applicant, current_assignee, mailingAddresses,
  other_ids, source, current_status, created_by, created_date, references, infringements,
  infringement_details, search_limitations
plus patentgap fields: patent_id, abstract, country, priorityDate, expirationDate, sources_used,
  claims_labelled_by, keywords_source, fetch_status, fetched_data (raw fetch, used by the search index),
  validation.

Differences from Backend, on purpose:
  * _id is the plain patent id (US9710058B2), not "googlepatents_<user>_<id>": patentgap keeps one case
    per patent (fetch-by-id refuses duplicates).
  * claims are split with rules and typed with rules first (claims_labelled_by = "rules"). The similarity
    analysis relabels them with an LLM and writes real market language. A claim that is in no search
    bucket has claim_type null (Backend forced every claim into a bucket).
  * description is the abstract. Backend's USPTO path put the status text there, and later replaced it
    with a Gemini summary.

Rebuild cases that are already stored:  python -m src.structures.patent_case            (dry run)
                                         python -m src.structures.patent_case --write
"""
from __future__ import annotations

import re
import sys
from datetime import datetime
from typing import Any

from bs4 import BeautifulSoup

from src.analysis.claims import clean_text, country_from_id, default_claim_types, split_claims

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ID_LIKE_RE = re.compile(r"^[A-Z]{2}[\dA-Z/,.\-]*\d[\dA-Z/,.\-]*$")
STATUS_RE = re.compile(r"^(active|expired|pending|abandoned|withdrawn|ceased|lapsed|revoked|application)\b", re.I)
_STOPWORDS = set("""a an the and or of for to in on at by with from into said wherein which that this these those
least one more plurality first second third device system method apparatus comprising configured adapted
claim claims user based portion data such each further means having being least includes including""".split())

# Required for a usable case: Backend's validate_metadata refused cases without these.
REQUIRED_FIELDS = ("title", "filingDate", "claims", "source")
# Expected, but a case is still usable without them (sources often lack them): reported as warnings.
EXPECTED_FIELDS = ("status", "description", "inventors", "current_assignee")


# ---------------------------------------------------------------------------
# reading each source
# ---------------------------------------------------------------------------
def parse_google_metadata(text: str) -> dict:
    """Google Patents 'metadata' section, one value per line, always in this order:
    application number, priority date, filing date, title, status, [expiry date], current publication."""
    lines = [l.strip() for l in (text or "").split("\n") if l.strip() and l.strip() not in "()"]
    out = {"application_number": "", "priority_date": "", "filing_date": "", "title": "", "status": "",
           "expiration_date": "", "publication_number": ""}
    dates_before_title: list[str] = []
    for line in lines:
        if not out["application_number"] and ID_LIKE_RE.match(line) and not out["title"]:
            out["application_number"] = line
        elif DATE_RE.match(line):
            if not out["title"]:
                dates_before_title.append(line)
            elif not out["expiration_date"]:
                out["expiration_date"] = line
        elif not out["title"] and re.search(r"[A-Za-z]{2}", line) and not ID_LIKE_RE.match(line):
            out["title"] = line
        elif out["title"] and not out["status"] and STATUS_RE.match(line):
            out["status"] = line
        elif out["title"] and ID_LIKE_RE.match(line) and not out["publication_number"]:
            out["publication_number"] = line
    if dates_before_title:
        out["priority_date"] = dates_before_title[0]
        out["filing_date"] = dates_before_title[-1]
    return out


def _labelled_fields(text: str) -> dict[str, str]:
    """'Inventors:\\nJane Doe\\nFiling Date:\\n...' -> {"inventors": "Jane Doe", "filing date": ...}."""
    fields: dict[str, list[str]] = {}
    label = None
    for line in (text or "").split("\n"):
        line = line.strip()
        if not line:
            continue
        match = re.match(r"^([A-Z][A-Za-z ./&]{2,40}):\s*(.*)$", line)
        if match:
            label = match.group(1).strip().lower()
            fields.setdefault(label, [])
            if match.group(2):
                fields[label].append(match.group(2))
        elif label:
            fields[label].append(line)
    return {k: "\n".join(v).strip() for k, v in fields.items()}


def parse_fpo(html: Any) -> dict:
    """Free Patents Online detail page (list of HTML blocks from FreePatentsOnline.search_by_id)."""
    if isinstance(html, list):
        html = "\n".join(str(h) for h in html)
    text = BeautifulSoup(str(html or ""), "html.parser").get_text(separator="\n", strip=True)
    if not text:
        return {}
    fields = _labelled_fields(text)

    def names(value: str) -> list[str]:
        parts = re.split(r"\n|;|\s{2,}", value or "")
        return [clean_text(re.sub(r"\(.*?\)", "", p)) for p in parts if len(p.strip()) > 2][:20]

    date = ""
    for key in ("filing date", "application date", "date filed"):
        found = re.search(r"\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}", fields.get(key, ""))
        if found:
            date = found.group(0)
            if "/" in date:
                month, day, year = date.split("/")
                date = f"{year}-{month}-{day}"
            break
    claims_text = fields.get("claims", "")
    return {"title": clean_text(fields.get("title", "")),
            "abstract": clean_text(fields.get("abstract", "")),
            "inventors": names(fields.get("inventors", "")),
            "assignees": names(fields.get("assignee", "") or fields.get("assignees", "")),
            "filing_date": date,
            "application_number": clean_text(fields.get("application number", "")),
            "claims": split_claims(claims_text) if claims_text else []}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _first(*values):
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, (list, dict)) and value:
            return value
        if isinstance(value, (int, float)) and value:
            return value
    return None


def _unique(values) -> list:
    out = []
    for value in values or []:
        value = value.strip() if isinstance(value, str) else value
        if value and value not in out:
            out.append(value)
    return out


def rule_keywords(title: str, claims: list[tuple[int, str]], limit: int = 8) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z\-]{3,}", f"{title} {claims[0][1] if claims else ''}".lower())
    return _unique(w for w in words if w not in _STOPWORDS)[:limit]


def claim_features(text: str) -> list[str]:
    """Split a claim into its elements at ':' and ';' (Backend asked Gemini for these)."""
    parts = [p.strip(" ,.") for p in re.split(r"[;:]", text or "")]
    return [p for p in parts if len(p) > 15][:12] or [clean_text(text)[:300]]


def current_status_of(status: str, publication: str) -> str:
    low = (status or "").lower()
    if "abandon" in low or "withdrawn" in low:
        return "Abandoned"
    if re.search(r"B\d?$", publication or "") or "expired" in low:
        return "Granted"
    if low.startswith("active") or low.startswith("pending"):
        return "Pending" if not re.search(r"B\d?$", publication or "") else "Granted"
    return "Granted"          # Backend's default for Google Patents / Free Patents Online cases


# ---------------------------------------------------------------------------
# the case document
# ---------------------------------------------------------------------------
def build_case_document(patent_id: str, fetched: dict, user_id: str) -> dict:
    """fetched = the JSON that fetch_by_id returned ({"patent_id", "sources", "source_errors", ...})."""
    pid = (patent_id or fetched.get("patent_id") or "").strip().upper()
    sources = fetched.get("sources") or {}
    uspto = sources.get("uspto") if isinstance(sources.get("uspto"), dict) else {}
    google = sources.get("google_patents") if isinstance(sources.get("google_patents"), dict) else {}
    sections = google.get("sections") or {}
    meta = google.get("page_meta") or {}
    gmeta = parse_google_metadata(sections.get("metadata") or sections.get("application") or "")
    fpo = parse_fpo(sources.get("free_patents_online")) if sources.get("free_patents_online") else {}

    google_claims = split_claims(sections.get("claims") or google.get("claims_content") or "")
    claims_list = google_claims or fpo.get("claims") or []
    abstract = _first(clean_text(re.sub(r"^\s*Abstract\s*", "", sections.get("abstract") or "")),
                      fpo.get("abstract")) or ""
    title = _first(uspto.get("title"), meta.get("title"), gmeta["title"], fpo.get("title")) or ""
    status = _first(uspto.get("status"), gmeta["status"]) or ""

    types = default_claim_types(claims_list)
    claims: dict[str, dict] = {}
    features_by_key: dict[str, list[str]] = {}
    for i, (number, text) in enumerate(claims_list):
        key = str(i)                                   # Backend keys claims "0", "1", ...
        features = claim_features(text)
        claims[key] = {"documented_claim": text, "market_language_claim": text,
                       "claim_type": types.get(number), "features": features, "claim_number": number}
        features_by_key[key] = features

    documents, document_urls = [], []
    for doc in uspto.get("documents") or []:
        if isinstance(doc, dict) and doc.get("url"):
            documents.append({"url": doc["url"], "source": doc.get("source") or "uspto"})
    google_url = google.get("url") or (f"https://patents.google.com/patent/{pid}/en" if sections else "")
    for url, source in ((google_url, "google_patents"), (meta.get("pdf_url"), "google_patents")):
        if url:
            documents.append({"url": url, "source": source})
    for doc in documents:
        if doc["url"] not in document_urls:
            document_urls.append(doc["url"])

    other_ids = [dict(o) for o in uspto.get("other_ids") or [] if isinstance(o, dict)]

    def add_id(title_: str, value: str):
        value = (value or "").strip()
        if not value:
            return
        for entry in other_ids:
            if entry.get("title") == title_:
                if value not in entry.setdefault("value", []):
                    entry["value"].append(value)
                return
        other_ids.append({"title": title_, "value": [value]})

    add_id("Publication Number", pid)
    add_id("Application Number", gmeta["application_number"] or meta.get("application_number") or
           fpo.get("application_number", ""))
    if gmeta["publication_number"] and gmeta["publication_number"] != pid:
        add_id("Patent Number" if re.search(r"B\d?$", gmeta["publication_number"]) else "Publication Number",
               gmeta["publication_number"])

    inventors = _unique(_first(uspto.get("inventors"), meta.get("inventors"), fpo.get("inventors")) or [])
    assignees = _unique(_first(uspto.get("current_assignee"), meta.get("assignees"), fpo.get("assignees")) or [])
    used = [name for name, data in (("uspto", uspto), ("google_patents", google), ("free_patents_online", fpo))
            if data]

    return {
        "_id": pid,
        "patent_id": pid,
        "title": title,
        "status": status,
        "current_status": current_status_of(status, gmeta["publication_number"] or pid),
        "description": abstract,
        "abstract": abstract,
        "currentStatusCode": uspto.get("currentStatusCode") or 0,
        "currentStatusDate": uspto.get("currentStatusDate") or "",
        "filingDate": _first(uspto.get("filing_date"), uspto.get("filingDate"), gmeta["filing_date"],
                             meta.get("filing_date"), fpo.get("filing_date")) or "",
        "priorityDate": gmeta["priority_date"],
        "expirationDate": gmeta["expiration_date"],
        "documents": documents,
        "document_urls": document_urls,
        "keywords": rule_keywords(title, claims_list),
        "keywords_source": "rules",
        "claims": claims,
        "claim_features": features_by_key,
        "claims_labelled_by": "rules",
        "attorneys": list(uspto.get("attorneys") or []),
        "inventors": inventors,
        "applicant": _first(uspto.get("applicant"), assignees[0] if assignees else "") or "",
        "current_assignee": assignees,
        "mailingAddresses": list(uspto.get("mailingAddresses") or []),
        "other_ids": other_ids,
        "country": country_from_id(pid),
        "source": used[0] if used else "",
        "sources_used": used,
        "created_by": user_id,
        "created_date": datetime.now().strftime("%Y-%m-%d"),
        "references": [],
        "infringements": [],
        "infringement_details": {},
        "search_limitations": {},
        "fetch_status": "fetched",
    }


def validate_case_document(doc: dict) -> dict:
    """Backend validate_metadata, on the built case: required fields block creation, expected fields
    are warnings. Returns {"valid", "missing_fields", "warnings", "summary"}."""
    def filled(value) -> bool:
        return bool(value.strip()) if isinstance(value, str) else bool(value)

    missing = [f for f in REQUIRED_FIELDS if not filled(doc.get(f))]
    warnings = [f"{f} is empty" for f in EXPECTED_FIELDS if not filled(doc.get(f))]
    if doc.get("filingDate") and not DATE_RE.match(str(doc["filingDate"])[:10]):
        warnings.append(f"filingDate is not YYYY-MM-DD ({doc['filingDate']})")
    claims = doc.get("claims") or {}
    if claims and not any((c or {}).get("claim_type") for c in claims.values()):
        missing.append("claim types")
    return {"valid": not missing, "missing_fields": missing, "warnings": warnings,
            "summary": {"title": doc.get("title", ""), "filingDate": doc.get("filingDate", ""),
                        "claims": len(claims), "inventors": len(doc.get("inventors") or []),
                        "current_assignee": doc.get("current_assignee") or [], "source": doc.get("source", ""),
                        "sources_used": doc.get("sources_used") or []}}


# ---------------------------------------------------------------------------
# rebuild cases that were stored before this change
# ---------------------------------------------------------------------------
def rebuild_stored_cases(write: bool = False) -> list[dict]:
    """Add the Backend fields to every fetched case that only has fetched_data. Analysis results, owner
    and dates already on a case are kept. With write=False nothing is changed (dry run)."""
    from memory.mongoDb import connect_to_database
    from src.dbControllers.caseControllers import _collection

    collection = connect_to_database()[_collection()]
    report = []
    for case in collection.find({"fetch_status": "fetched", "fetched_data": {"$exists": True}}):
        built = build_case_document(case["_id"], case.get("fetched_data") or {}, case.get("created_by", ""))
        check = validate_case_document(built)
        keep = {"_id", "created_by", "created_date", "fetch_status"}
        if case.get("claims_labelled_by") and case.get("claims_labelled_by") != "rules":
            keep |= {"claims", "claim_features", "claims_labelled_by", "keywords", "keywords_source"}
        for field in ("infringements", "infringement_details", "search_limitations", "references"):
            if case.get(field):
                keep.add(field)
        update = {k: v for k, v in built.items() if k not in keep}
        update["validation_fields"] = check
        report.append({"case_id": case["_id"], "valid": check["valid"], "missing": check["missing_fields"],
                       "warnings": check["warnings"], "title": built["title"], "claims": len(built["claims"])})
        if write:
            collection.update_one({"_id": case["_id"]}, {"$set": update})
    return report


if __name__ == "__main__":
    do_write = "--write" in sys.argv
    rows = rebuild_stored_cases(write=do_write)
    for row in rows:
        mark = "OK " if row["valid"] else "BAD"
        print(f"{mark} {row['case_id']:<18} claims={row['claims']:<3} {row['title'][:50]!r}"
              + (f"  missing: {', '.join(row['missing'])}" if row["missing"] else "")
              + (f"  ({'; '.join(row['warnings'])})" if row["warnings"] else ""))
    print(f"\n{len(rows)} case(s) {'updated' if do_write else 'checked (dry run, add --write to update them)'}")
