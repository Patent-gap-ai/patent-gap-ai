"""Combine the two similarity scores of a match into one label the UI can show.

Every match (one item of an infringement's similar_claims) has two scores for the same claim pair:
  - similarity_score:            the comparison LLM's judgement of meaning (0-1)
  - calculated_similarity_score: scorer.py's word-overlap score (TF-IDF cosine, 0-1), stored separately in
                                 the infringement's "infringements" rows

The two measure different things, so they are not merged into one number. Instead each match gets:
  - word_similarity_score: the word score of the same pair (None when the scorer kept no row for it)
  - word_overlap:          "high" | "some" | "low"
  - match_label:           "strong" | "verify_paraphrased" | "verify_wording_only" | "weak"
and the infringement entry gets match_label / best_similarity_score from its best match (highest LLM score).

  LLM score   word score   label                  meaning
  high        high         strong                 same meaning and same words
  high        low          verify_paraphrased     same idea in other words, or an overconfident LLM
  low         high         verify_wording_only    shared vocabulary, possibly a different invention
  low         low          weak

The thresholds below are a first guess: tune them once attorneys have reviewed real matches.
"""
from __future__ import annotations

from typing import Any, Optional

AI_HIGH = 0.60        # LLM similarity_score at or above this counts as high
WORDS_HIGH = 0.40     # word score at or above this: "high" overlap
WORDS_SOME = 0.20     # word score at or above this (and below WORDS_HIGH): "some" overlap

LABELS = ("strong", "verify_paraphrased", "verify_wording_only", "weak")


def word_overlap(score: Optional[float]) -> str:
    if score is None or score < WORDS_SOME:
        return "low"
    return "high" if score >= WORDS_HIGH else "some"


def match_label(ai_score: Optional[float], word_score: Optional[float]) -> str:
    ai_high = (ai_score or 0.0) >= AI_HIGH
    words_high = (word_score or 0.0) >= WORDS_HIGH
    if ai_high:
        return "strong" if words_high else "verify_paraphrased"
    return "verify_wording_only" if words_high else "weak"


def reference_texts(case_claims: Any, flag: str = "original") -> dict[int, str]:
    """ref_claim_index -> reference claim text, numbered the same way as claims.bucket_entries (which is
    what the comparison LLM's ref_claim_index refers to). flag "market" uses the market-language text."""
    texts: dict[int, str] = {}
    if isinstance(case_claims, list):                 # plain list: indices start at 1
        for i, text in enumerate(case_claims):
            if isinstance(text, str) and text.strip():
                texts[i + 1] = text.strip()
        return texts
    if not isinstance(case_claims, dict):
        return texts
    for key, data in case_claims.items():
        if not isinstance(data, dict):
            continue
        try:
            index = int(key)
        except (TypeError, ValueError):
            continue
        documented = (data.get("documented_claim") or "").strip()
        market = (data.get("market_language_claim") or "").strip()
        text = (market or documented) if flag == "market" else documented
        if text:
            texts[index] = text
    return texts


def _norm(text: Any) -> str:
    return " ".join(str(text or "").split()).lower()


def _same_claim(quoted: Any, full: Any) -> bool:
    """The LLM's claim is the candidate claim as sent in the prompt, which cuts claims over 1,200
    characters and adds " ..." (llm_tasks._cut). So a cut quote matches the start of the full claim."""
    q, f = _norm(quoted), _norm(full)
    if not q or not f:
        return False
    if q == f:
        return True
    return q.endswith("...") and f.startswith(q[:-3].rstrip())


def _word_score(rows: list, ref_text: str, claim: Any) -> Optional[float]:
    ref = _norm(ref_text)
    best = None
    for row in rows:
        if not isinstance(row, dict) or _norm(row.get("ref_claim")) != ref:
            continue
        if not _same_claim(claim, row.get("claim") or row.get("infringing_claim")):
            continue
        score = row.get("calculated_similarity_score", row.get("similarity_score"))
        if isinstance(score, (int, float)) and (best is None or score > best):
            best = float(score)
    return best


def label_entry_matches(entry: dict, texts_by_flag: dict[str, dict[int, str]]) -> bool:
    """Add word_similarity_score / word_overlap / match_label to every match of one infringement entry,
    and match_label / best_similarity_score to the entry. Returns True if anything changed.

    texts_by_flag: {"original": reference_texts(claims), "market": reference_texts(claims, "market")}."""
    similar = entry.get("similar_claims")
    if not isinstance(similar, list) or not similar:
        return False
    rows = entry.get("infringements") if isinstance(entry.get("infringements"), list) else []
    changed = False
    best_item = None
    for item in similar:
        if not isinstance(item, dict):
            continue
        texts = texts_by_flag.get(item.get("ref_claim_flag") or "original") or texts_by_flag.get("original") or {}
        try:
            ref_text = texts.get(int(item.get("ref_claim_index")), "")
        except (TypeError, ValueError):
            ref_text = ""
        words = _word_score(rows, ref_text, item.get("claim")) if ref_text else None
        ai = item.get("similarity_score")
        ai = float(ai) if isinstance(ai, (int, float)) else None
        new = {"word_similarity_score": round(words, 4) if words is not None else None,
               "word_overlap": word_overlap(words), "match_label": match_label(ai, words)}
        if any(item.get(k) != v for k, v in new.items()):
            item.update(new)
            changed = True
        if ai is not None and (best_item is None or ai > best_item[0]):
            best_item = (ai, item)
    if best_item:
        summary = {"match_label": best_item[1]["match_label"], "best_similarity_score": best_item[0]}
        if any(entry.get(k) != v for k, v in summary.items()):
            entry.update(summary)
            changed = True
    return changed
