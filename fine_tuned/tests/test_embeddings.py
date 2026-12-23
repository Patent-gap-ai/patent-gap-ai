"""Embedding scores in scorer.py (local Ollama model), with a fake embedding model: no Ollama needed.

Run from the project root:  python -m pytest tests/test_embeddings.py -q
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from tests import fakes  # noqa: E402

DB, _LLM = fakes.install()

from src.analysis import scorer  # noqa: E402

REF = ("An eye-tracking device comprising an infrared light source, a camera, and a processor "
       "configured to determine a gaze direction from images of the eye.")
PARAPHRASE = "Optical apparatus with an emitter of invisible radiation, an imager and a controller estimating where a user looks."
UNRELATED = "A method of manufacturing a lens housing by injection moulding."

# A tiny "embedding model": texts that mention the same concepts point the same way, whatever the words.
CONCEPTS = {"infrared": "ir", "invisible radiation": "ir", "light source": "light", "emitter": "light",
            "camera": "camera", "imager": "camera", "processor": "proc", "controller": "proc",
            "gaze": "gaze", "where a user looks": "gaze", "eye": "eye", "device": "device",
            "apparatus": "device", "lens": "lens", "housing": "housing", "manufactur": "make", "moulding": "make"}
AXES = sorted(set(CONCEPTS.values()))


def fake_embed(texts):
    out = []
    for text in texts:
        low = text.lower()
        v = np.array([1.0 if any(k in low for k, c in CONCEPTS.items() if c == axis) else 0.0 for axis in AXES])
        out.append(v / (np.linalg.norm(v) or 1.0))
    return out


@pytest.fixture
def embeddings_on(monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_ENABLED", "1")
    monkeypatch.setattr(scorer, "_embedding_ready", lambda: True)
    monkeypatch.setattr(scorer, "_embed_texts", fake_embed)


@pytest.fixture
def embeddings_off(monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_ENABLED", "0")


def _score(refs, infs, existing=None):
    stored, _chart = scorer.score_infringement_matrix_entry(refs, infs, existing, threshold=0.10)
    return stored or []


def test_rescale():
    assert scorer.rescale_cosine(0.55, 0.55) == 0.0
    assert scorer.rescale_cosine(0.40, 0.55) == 0.0          # below the floor: 0
    assert scorer.rescale_cosine(1.0, 0.55) == 1.0
    assert scorer.rescale_cosine(0.775, 0.55) == pytest.approx(0.5)


def test_word_scores_record_their_method(embeddings_off):
    rows = _score([REF], [REF])
    assert rows and rows[0]["score_method"] == "tfidf_cosine" and "raw_cosine" not in rows[0]


def test_embeddings_see_a_paraphrase_that_words_miss(embeddings_off, monkeypatch):
    words = _score([REF], [PARAPHRASE])                      # TF-IDF: only small words like "a", "and" shared
    assert len(words) <= 1 and all(r["calculated_similarity_score"] < 0.2 for r in words)

    monkeypatch.setenv("EMBEDDINGS_ENABLED", "1")
    monkeypatch.setattr(scorer, "_embedding_ready", lambda: True)
    monkeypatch.setattr(scorer, "_embed_texts", fake_embed)
    rows = _score([REF], [PARAPHRASE, UNRELATED])
    assert len(rows) == 1 and rows[0]["claim"] == PARAPHRASE  # unrelated claim: cosine 0, dropped
    row = rows[0]
    assert row["score_method"] == "ollama_embedding:nomic-embed-text:floor0.55"
    assert row["raw_cosine"] > 0.8 and row["calculated_similarity_score"] > 0.5   # vs under 0.2 by words
    assert row["calculated_similarity_score"] == pytest.approx(scorer.rescale_cosine(row["raw_cosine"], 0.55),
                                                               abs=1e-3)


def test_word_scores_are_replaced_once_embeddings_work(embeddings_off, monkeypatch):
    old = _score([REF], [REF])
    assert old[0]["score_method"] == "tfidf_cosine"
    monkeypatch.setenv("EMBEDDINGS_ENABLED", "1")
    monkeypatch.setattr(scorer, "_embedding_ready", lambda: True)
    monkeypatch.setattr(scorer, "_embed_texts", fake_embed)
    new = _score([REF], [REF], existing=old)
    assert new[0]["score_method"].startswith("ollama_embedding:")


def test_embedding_scores_survive_an_ollama_outage(embeddings_on, monkeypatch):
    stored = _score([REF], [PARAPHRASE])
    assert stored[0]["score_method"].startswith("ollama_embedding:")

    def no_ollama(_texts):
        raise AssertionError("cached embedding scores must not be recomputed")
    monkeypatch.setattr(scorer, "_embedding_ready", lambda: False)   # Ollama down: TF-IDF is active now
    monkeypatch.setattr(scorer, "_embed_texts", no_ollama)
    kept = _score([REF], [PARAPHRASE], existing=stored)
    assert kept == stored                                      # the better score is kept, not replaced


def test_falls_back_to_words_when_embedding_fails(embeddings_on, monkeypatch):
    def broken(_texts):
        raise ConnectionError("Ollama stopped")
    monkeypatch.setattr(scorer, "_embed_texts", broken)
    rows = _score([REF], [REF])
    assert rows[0]["score_method"] == "tfidf_cosine"


def test_old_rows_are_rescored_with_their_real_method(embeddings_off):
    """Rows saved before this change say "embedding_cosine" although TF-IDF made them."""
    legacy = [dict(row, score_method="embedding_cosine") for row in _score([REF], [REF])]
    rows = _score([REF], [REF], existing=legacy)
    assert rows[0]["score_method"] == "tfidf_cosine"


def test_paraphrase_becomes_a_strong_match_with_embeddings(embeddings_on):
    """End to end on a case: the LLM's paraphrase match now also has a high second score."""
    from src.structures import cases

    case_id = "US-EMBED-1"
    DB["patents"].replace_one({"_id": case_id}, {
        "_id": case_id, "claims": {"0": {"documented_claim": REF, "claim_type": "asserted_claim"}},
        "infringements": [{"case_id": "US7", "claims": [PARAPHRASE],
                           "similar_claims": [{"claim": PARAPHRASE, "similarity_score": 0.85,
                                               "ref_claim_index": 0, "ref_claim_flag": "original"}]}]},
        upsert=True)
    cases.refresh_case_infringement_scores(case_id)
    entry = DB["patents"].find_one({"_id": case_id})["infringements"][0]
    match = entry["similar_claims"][0]
    assert match["match_label"] == "strong" and match["word_overlap"] == "high"
    assert entry["infringements"][0]["score_method"].startswith("ollama_embedding:")
