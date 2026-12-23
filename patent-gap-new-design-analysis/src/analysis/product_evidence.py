"""Evidence check for product matches: how many elements of a claim are really supported by the product document.

The comparison model gives scores that cannot be trusted on their own (a 1.5B model scored 0.80 for nearly every
product feature, and its reasons named things the claim does not say). This check is done by code:
each claim element must find a sentence in the product text that shares most of its technical words. That
sentence is the evidence quote, so every "yes" can be checked by a person.

shortcut: word overlap finds literal wording only; a product that says the same thing in other words gets a lower
coverage. Upgrade: let the model propose a quote per element and keep it only if it appears in the text (verify_quote).
"""
import re

_STOP = set("""about above also and any are been before being between both can could does each for from had has have having
into its more most must not only other over per same shall should some such than that the their them then there
these they this those thus through under upon used using was were when where which while will with within would
comprising comprises comprise including includes include wherein configured adapted said first second third
portion element elements according claim claims""".split())


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def terms(text: str) -> set:
    """The technical words of a text: lower case, no stop words, plural/-ing/-ed endings removed."""
    return {_stem(w) for w in re.findall(r"[a-z][a-z0-9]{2,}", (text or "").lower()) if w not in _STOP}


def sentences(text: str) -> list:
    """Sentences and short lines of a page, plus every pair of neighbouring pieces. Product pages are full of short
    lines like "Ratchet mechanism", and one fact is often split over two of them."""
    parts = [p.strip() for p in re.split(r"(?<=[.;:!?])\s+|\n+", text or "") if len(p.strip()) >= 8]
    return parts + [f"{a} {b}" for a, b in zip(parts, parts[1:])]


def element_coverage(elements: list, doc_text: str, min_share: float = 0.5) -> dict:
    """For each claim element: the best sentence of the document and the share of the element's words found in it.
    An element counts as supported when that share is at least min_share (and 2 or more words match).
    Returns {"coverage": 0..1, "supported": n, "total": n, "rows": [{"element", "share", "supported", "evidence"}]}."""
    sents = [(s, terms(s)) for s in sentences(doc_text)]
    rows = []
    for element in elements or []:
        words = terms(element)
        best, share = "", 0.0
        for s, st in sents:
            found = len(words & st)
            if words and found / len(words) > share:
                best, share = s, found / len(words)
        ok = bool(words) and share >= min_share and round(share * len(words)) >= min(2, len(words))
        rows.append({"element": element, "share": round(share, 2), "supported": ok, "evidence": best[:240] if ok else ""})
    n = sum(r["supported"] for r in rows)
    return {"coverage": round(n / len(rows), 2) if rows else 0.0, "supported": n, "total": len(rows), "rows": rows}


# ---------------------------------------------------------------------------
# Model version: code finds the candidate sentence, the model only judges it, so a quote can never be invented.
from pydantic import BaseModel

from ai_workflow.llm_json import ask_json, LLMJsonError


class _Says(BaseModel):
    says_it: bool            # true only if the sentence clearly states the element


_PROMPT = """A patent claim element and a sentence from a product document.

ELEMENT: {element}

SENTENCE: {sentence}

Does the sentence clearly state that the product has this element? Answer true only if it is stated,
false if the sentence only mentions something related or says nothing about it.
Return JSON: {{"says_it": true}} or {{"says_it": false}}"""


def model_coverage(llm, elements: list, doc_text: str) -> dict:
    """Same result shape as element_coverage. For each element, code picks the document sentence that shares the
    most technical words (at least 2); the model then judges that one sentence (true/false). The quote is always a
    real sentence of the document. If the model fails on an element, that element is not supported.
    shortcut: one candidate sentence per element, so a fact spread over two sentences is missed; upgrade by
    joining neighbouring sentences."""
    sents = [(s, terms(s)) for s in sentences(doc_text)]
    rows = []
    for element in elements or []:
        words = terms(element)
        best, found = "", 0
        for s, st in sents:
            n = len(words & st)
            if n > found:
                best, found = s, n
        if not words or found < min(2, len(words)):
            rows.append({"element": element, "supported": False, "evidence": "", "why_not": "no matching sentence"})
            continue
        try:
            says = ask_json(llm, _PROMPT.format(element=element[:400], sentence=best[:600]), _Says).says_it
        except LLMJsonError as e:
            print(f"LOG: evidence check: model gave no valid JSON ({str(e)[:120]})")
            says = False
        rows.append({"element": element, "supported": says, "evidence": best[:240] if says else "",
                     "why_not": "" if says else "model: sentence does not state it"})
    n = sum(r["supported"] for r in rows)
    return {"coverage": round(n / len(rows), 2) if rows else 0.0, "supported": n, "total": len(rows), "rows": rows}


# ---------------------------------------------------------------------------
# Ranking, availability, status and review note
CREDIBLE_AT = 0.85       # proposal for the team's 85% rule: agree with Jinsy
REJECT_BELOW = 0.30      # proposal: below this the product is not kept (fewer false positives)
MAX_ELEMENTS = 6         # fewer model calls per page

_BUY = re.compile(r"add to (cart|basket)|buy now|in stock|where to buy|find a (dealer|distributor|retailer)|"
                  r"order now|request a quote|get a quote|part number|\bprice\b|[€$£]\s?\d|\d\s?(€|eur|usd|sek|kr)\b", re.I)
_GONE = re.compile(r"discontinued|no longer (available|produced|manufactured)|end of life|obsolete|"
                   r"out of production|superseded by|replaced by", re.I)


def rank_hits(hits: list, features: list) -> list:
    """Read the links that look most like the claim first. Uses only the link's name and address."""
    want = terms(" ".join(features or []))
    def score(h):
        return len(want & terms(f"{h.get('name', '')} {re.sub(r'[/_.-]+', ' ', h.get('url', ''))}"))
    return sorted(hits, key=score, reverse=True)       # sorted() is stable: equal scores keep their order


def availability(text: str) -> str:
    """discontinued / verified (sold or orderable) / unverified.
    shortcut: phrases on the page only, no seller or stock check; upgrade with a retailer lookup."""
    t = text or ""
    if _GONE.search(t[:6000]):
        return "discontinued"
    return "verified" if _BUY.search(t) else "unverified"


def status_of(coverage: float, avail: str) -> str:
    if avail == "discontinued" or coverage < REJECT_BELOW:
        return "rejected"
    return "credible" if coverage >= CREDIBLE_AT else "needs_review"


def review_note(name: str, url: str, ev: dict, avail: str, status: str) -> str:
    """A short note for the reviewer, made from the verified quotes only (no model text)."""
    lines = [f"{name}: {ev['supported']} of {ev['total']} claim elements have a quote in the product document "
             f"({ev['coverage']:.0%}); availability {avail}; status {status}.", f"Source: {url}"]
    lines += [f'- "{r["evidence"]}" supports: {r["element"][:100]}' for r in ev["rows"] if r["supported"]][:5]
    missing = [r["element"][:100] for r in ev["rows"] if not r["supported"]]
    if missing:
        lines.append("Not found in the document: " + "; ".join(missing[:4]))
    return "\n".join(lines)


def assess(llm, name: str, url: str, elements: list, text: str) -> dict:
    """The whole check for one product. Never raises."""
    elements = list(elements or [])[:MAX_ELEMENTS]
    try:
        ev = model_coverage(llm, elements, text)
    except Exception as e:  # noqa: BLE001 - a failed check must not stop the search
        ev = {"coverage": 0.0, "supported": 0, "total": len(elements),
              "rows": [{"element": x, "supported": False, "evidence": "", "why_not": f"check failed: {type(e).__name__}"}
                       for x in elements]}
    avail = availability(text)
    status = status_of(ev["coverage"], avail)
    return {"coverage": ev["coverage"], "supported": ev["supported"], "total": ev["total"], "rows": ev["rows"],
            "availability": avail, "status": status, "note": review_note(name, url, ev, avail, status)}
