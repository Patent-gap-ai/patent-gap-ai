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
    "A method of baking bread with yeast and flour.",
    "An eye tracking apparatus having an infrared illuminator and an image sensor that feeds a gaze controller.",
    "A lens housing made by injection moulding.",
    "The device of claim 1 wherein the gaze controller calibrates the illuminator.",
    "A garden hose with a brass nozzle.",
]


def test_keeps_the_closest_claims_in_original_order():
    assert shortlist_claims(REF, CLAIMS, k=2) == [CLAIMS[1], CLAIMS[3]]


def test_short_lists_off_switch_and_empty_input_are_unchanged():
    assert shortlist_claims(REF, CLAIMS, k=10) == CLAIMS      # fewer claims than k
    assert shortlist_claims(REF, CLAIMS, k=0) == CLAIMS       # 0 = shortlist off
    assert shortlist_claims([], CLAIMS, k=2) == CLAIMS        # nothing to compare against
    assert shortlist_claims(REF, ["", "  ", CLAIMS[1]], k=2) == [CLAIMS[1]]
