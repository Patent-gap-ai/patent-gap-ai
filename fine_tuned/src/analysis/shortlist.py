#Reshma
"""RAG shortlist: before the model compares claims, keep only the candidate claims closest to our reference claims.

A comparison prompt holds every reference claim plus up to 20 candidate claims. Most of those candidate claims have
nothing to do with our claims, so the model reads (and, on a small laptop model, waits for) text it never needs.
This keeps the best K, found with the same scores the scorer uses (embeddings if Ollama is up, else TF-IDF).
"""
from settings import SIMILARITY


def shortlist_claims(ref_texts: list[str], candidate_claims: list[str], k: int | None = None) -> list[str]:
    """The k candidate claims most similar to ANY reference claim, in their original order.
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
    keep = set(sorted(range(len(claims)), key=lambda i: -best[i])[:k])
    return [c for i, c in enumerate(claims) if i in keep]
