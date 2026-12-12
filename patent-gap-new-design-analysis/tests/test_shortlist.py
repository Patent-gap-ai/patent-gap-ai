"""RAG shortlist (src/analysis/shortlist.py).  Run from the project root:  python -m pytest tests/test_shortlist.py -q"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["EMBEDDINGS_ENABLED"] = "0"      # TF-IDF scores: no Ollama needed

from src.analysis.shortlist import shortlist_claims  # noqa: E402

REF = ["An eye tracking device comprising an infrared illuminator, an image sensor and a gaze controller."]
CLAIMS = [
    "The method of claim 9, wherein bread is baked with yeast and flour.",
    "An eye tracking apparatus having an infrared illuminator and an image sensor that feeds a gaze controller.",
    "The housing of claim 9, made by injection moulding.",
    "The device of claim 1 wherein the gaze controller calibrates the illuminator.",
    "The hose of claim 9, with a brass nozzle.",
]


def test_keeps_the_closest_claims_in_original_order():
    assert shortlist_claims(REF, CLAIMS, k=2) == [CLAIMS[1], CLAIMS[3]]


def test_independent_claims_are_always_kept():
    claims = ["A garden hose with a brass nozzle.",                       # independent, unrelated
              "The hose of claim 1, wherein the nozzle is brass.",       # dependent, unrelated
              "An eye tracking device with an infrared illuminator and a gaze controller.",
              "The device of claim 3, wherein the illuminator is infrared."]
    kept = shortlist_claims(REF, claims, k=2)
    assert claims[0] in kept and claims[2] in kept and len(kept) == 2     # both independents, no room for more
    assert len(shortlist_claims(REF, claims, k=1)) == 2                   # independents win over k


def test_short_lists_off_switch_and_empty_input_are_unchanged():
    assert shortlist_claims(REF, CLAIMS, k=10) == CLAIMS      # fewer claims than k
    assert shortlist_claims(REF, CLAIMS, k=0) == CLAIMS       # 0 = shortlist off
    assert shortlist_claims([], CLAIMS, k=2) == CLAIMS        # nothing to compare against
    assert shortlist_claims(REF, ["", "  ", CLAIMS[1]], k=2) == [CLAIMS[1]]


def test_rank_candidates_puts_the_closest_patent_first_and_keeps_only_k():
    from src.analysis.shortlist import rank_candidates
    far = {"_id": "FAR", "claims": ["A tree harvester with a saw chain."]}
    near = {"_id": "NEAR", "claims": [CLAIMS[1]]}
    mid = {"_id": "MID", "claims": ["A camera housing with an infrared filter."]}
    empty = {"_id": "EMPTY", "claims": []}
    ranked = rank_candidates(REF, [far, empty, mid, near], keep=2)
    assert [c["_id"] for c in ranked] == ["NEAR", "MID"]
    assert rank_candidates(REF, [far], keep=3) == [far]
    assert [c["_id"] for c in rank_candidates([], [far, near], keep=1)] == ["FAR"]    # nothing to compare: order kept
