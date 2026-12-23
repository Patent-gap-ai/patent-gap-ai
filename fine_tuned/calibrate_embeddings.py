"""Choose EMBEDDINGS["floor"] (settings.py) from your own analysed cases.

Embedding models give two claims from the same field a fairly high cosine similarity even when they describe
different things. scorer.py rescales scores so that `floor` becomes 0. This script measures, on real cases:

  - matched pairs: claim pairs the comparison LLM judged similar (similarity_score >= 0.6)
  - other pairs:   every other (your claim x candidate claim) pair of the same candidates

and suggests a floor that sends most "other" pairs to 0 while matched pairs stay high.

Needs Ollama running with the embedding model, and cases that already have analysis results.
Usage (from the project root):
    python calibrate_embeddings.py US9710058B2 US10123456B2 ...
"""
from __future__ import annotations

import sys

import numpy as np

from settings import EMBEDDINGS
from src.analysis import scorer
from src.analysis.match_labels import AI_HIGH, WORDS_HIGH, WORDS_SOME, _same_claim, reference_texts
from src.dbControllers.caseControllers import get_case


def pairs_of_case(case: dict) -> tuple[list[tuple[str, str]], set[tuple[str, str]]]:
    """All (expanded reference text, candidate claim) pairs of the case's patent candidates, and the subset
    the LLM matched. Reference texts are expanded with their parent claims, as scorer.py scores them."""
    refs = reference_texts(case.get("claims"))
    ordered = [refs[i] for i in sorted(refs)]
    _expanded, meta = scorer.expand_claims_with_parents(ordered)
    expand = {text: (meta.get(text) or {}).get("expanded") or text for text in ordered}
    all_pairs, matched = [], set()
    for entry in case.get("infringements") or []:
        if not isinstance(entry, dict) or entry.get("product_id"):
            continue
        claims = [c.strip() for c in entry.get("claims") or [] if isinstance(c, str) and c.strip()]
        all_pairs += [(expand[r], c) for r in ordered for c in claims]
        for item in entry.get("similar_claims") or []:
            if not isinstance(item, dict) or (item.get("similarity_score") or 0) < AI_HIGH:
                continue
            ref = refs.get(int(item.get("ref_claim_index", -1)))
            full = next((c for c in claims if _same_claim(item.get("claim"), c)), None)
            if ref and full:
                matched.add((expand[ref], full))
    return all_pairs, matched


def percentiles(values: list[float]) -> str:
    if not values:
        return "no pairs"
    p = np.percentile(values, [10, 50, 90])
    return f"{len(values):4d} pairs   10%: {p[0]:.3f}   median: {p[1]:.3f}   90%: {p[2]:.3f}"


def main(case_ids: list[str]) -> int:
    if not case_ids:
        print(__doc__)
        return 1
    if not scorer._embedding_ready():
        print("Embeddings are not available (is Ollama running, and EMBEDDINGS_ENABLED not 0?).")
        return 1
    all_pairs, matched = [], set()
    for case_id in case_ids:
        case = get_case(case_id)
        if not case:
            print(f"{case_id}: not found, skipped")
            continue
        pairs, hits = pairs_of_case(case)
        print(f"{case_id}: {len(pairs)} pairs, {len(hits)} matched by the LLM")
        all_pairs += pairs
        matched |= hits
    if not all_pairs or not matched:
        print("Not enough data: analyse a few cases first (they need LLM matches with score >= 0.6).")
        return 1

    texts = sorted({t for pair in all_pairs for t in pair})
    vectors = dict(zip(texts, scorer._embed_texts(texts)))
    cosine = {pair: float(vectors[pair[0]] @ vectors[pair[1]]) for pair in set(all_pairs)}
    hit_scores = [cosine[p] for p in matched if p in cosine]
    other_scores = [s for p, s in cosine.items() if p not in matched]

    print(f"\nModel: {EMBEDDINGS['model']}   current floor: {EMBEDDINGS['floor']:.2f}")
    print(f"Raw cosine, matched pairs: {percentiles(hit_scores)}")
    print(f"Raw cosine, other pairs:   {percentiles(other_scores)}")

    suggested = round(float(np.percentile(other_scores, 90)), 2) if other_scores else EMBEDDINGS["floor"]
    print(f"\nSuggested floor: {suggested:.2f}  (90% of other pairs score 0 after rescaling)")
    for floor in sorted({round(EMBEDDINGS['floor'], 2), suggested}):
        scaled = [scorer.rescale_cosine(s, floor) for s in hit_scores]
        high = sum(s >= WORDS_HIGH for s in scaled)
        some = sum(WORDS_SOME <= s < WORDS_HIGH for s in scaled)
        print(f"  floor {floor:.2f}: matched pairs high {high}, some {some}, low {len(scaled) - high - some}"
              f"   | other pairs kept (> 0.10): "
              f"{sum(scorer.rescale_cosine(s, floor) > 0.10 for s in other_scores)} of {len(other_scores)}")
    print("\nIf matched pairs mostly stay 'high' with the suggested floor, set it in settings.py "
          "(EMBEDDINGS['floor']) or with the EMBEDDING_FLOOR environment variable.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
