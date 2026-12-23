#Reshma
"""RAG shortlist: before the model compares claims, keep only the candidate claims closest to our reference claims.

A comparison prompt holds every reference claim plus up to 20 candidate claims. Most of those candidate claims have
nothing to do with our claims, so the model reads (and, on a small laptop model, waits for) text it never needs.
This keeps the best K, found with the same scores the scorer uses (embeddings if Ollama is up, else TF-IDF).
"""
import re

from settings import SIMILARITY

_DEPENDENT = re.compile(r"\bclaims?\s+\d+", re.I)   # "of claim 1", "according to claims 1 or 2"


def shortlist_claims(ref_texts: list[str], candidate_claims: list[str], k: int | None = None) -> list[str]:
    """The k candidate claims most similar to ANY reference claim, in their original order. Independent claims are
    always kept (infringement turns on them), the rest of the k places go to the best-scoring claims.
    Never raises: if scoring is not possible the claims are returned unchanged."""
    k = SIMILARITY.get("shortlist_claims", 8) if k is None else k
    claims = [c for c in candidate_claims if c and c.strip()]
    if k <= 0 or len(claims) <= k or not ref_texts:
        return claims
    try:
        from src.analysis import scorer
        scores, _method, _raw = scorer._pair_scores_matrix(list(ref_texts), claims)
        if not scores:
            return claims
        best = [max(scores.get((r, c), 0.0) for r in ref_texts) for c in claims]
    except Exception as e:  # noqa: BLE001 - a missing shortlist must never stop the comparison
        print(f"LOG: shortlist skipped ({type(e).__name__}: {e})")
        return claims
    keep = {i for i, c in enumerate(claims) if not _DEPENDENT.search(c[:200])}
    keep |= set(sorted((i for i in range(len(claims)) if i not in keep), key=lambda i: -best[i])[:max(0, k - len(keep))])
    return [c for i, c in enumerate(claims) if i in keep]


def rank_candidates(ref_texts: list[str], candidates: list[dict], keep: int) -> list[dict]:
    """Rerank candidate PATENTS: keep the `keep` whose claims are closest to ANY reference claim, best first.
    A candidate with no claims goes last. Never raises: if scoring fails the original order is kept."""
    if len(candidates) <= 1 or not ref_texts:
        return candidates[:keep]
    pairs = [(i, c) for i, cand in enumerate(candidates) for c in cand.get("claims") or [] if c and c.strip()]
    try:
        from src.analysis import scorer
        scores, _method, _raw = scorer._pair_scores_matrix(list(ref_texts), [c for _, c in pairs])
        best = {}
        for i, c in pairs:
            best[i] = max(best.get(i, 0.0), max(scores.get((r, c), 0.0) for r in ref_texts))
    except Exception as e:  # noqa: BLE001
        print(f"LOG: candidate ranking skipped ({type(e).__name__}: {e})")
        return candidates[:keep]
    order = sorted(range(len(candidates)), key=lambda i: -best.get(i, -1.0))
    return [candidates[i] for i in order[:keep]]


def best_passage(text: str, ref_texts: list[str], size: int = 3000, overlap: int = 300) -> str:
    """The passage of a long document closest to the reference texts. A catalogue holds hundreds of products
    and only one entry matters, so the model reads that passage instead of the first pages.
    Never raises: if scoring fails, the start of the text is returned."""
    if len(text) <= size or not ref_texts:
        return text
    chunks = [text[i:i + size] for i in range(0, len(text) - overlap, size - overlap)]
    try:
        from src.analysis import scorer
        scores, _method, _raw = scorer._pair_scores_matrix(list(ref_texts), chunks)
        return max(chunks, key=lambda c: max(scores.get((r, c), 0.0) for r in ref_texts))
    except Exception as e:  # noqa: BLE001 - a missing passage ranking must never stop the analysis
        print(f"LOG: passage ranking skipped ({type(e).__name__}: {e})")
        return text[:size]
