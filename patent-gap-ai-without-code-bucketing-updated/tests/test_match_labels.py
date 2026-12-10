"""match_label: one label per match from the LLM score and the word score (src/analysis/match_labels.py).

Run from the project root:  python -m pytest tests/test_match_labels.py -q
Offline: in-memory MongoDB (tests/fakes.py); the word scores come from the real scorer (TF-IDF fallback).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from tests import fakes  # noqa: E402

DB, _LLM = fakes.install()

from src.analysis import match_labels as ml  # noqa: E402

REF = ("An eye-tracking device comprising an infrared light source, a camera, and a processor "
       "configured to determine a gaze direction from images of the eye.")
SAME_WORDS = ("An eye-tracking device comprising an infrared light source, a camera, and a processor "
              "configured to determine a gaze direction from images of the eye.")
PARAPHRASE = "Optical apparatus with emitter of invisible radiation, imager and controller estimating where a user looks."


def test_rules():
    assert ml.match_label(0.9, 0.5) == "strong"
    assert ml.match_label(0.82, 0.34) == "verify_paraphrased"
    assert ml.match_label(0.82, None) == "verify_paraphrased"     # no word score kept: counts as low
    assert ml.match_label(0.35, 0.6) == "verify_wording_only"
    assert ml.match_label(0.35, 0.1) == "weak"
    assert [ml.word_overlap(s) for s in (None, 0.1, 0.25, 0.4)] == ["low", "low", "some", "high"]


def test_cut_quote_matches_full_claim():
    full = "A system comprising " + "a part, " * 300
    cut = full[:1200].rstrip() + " ..."                            # what llm_tasks._cut sends the LLM
    assert ml._same_claim(cut, full)
    assert not ml._same_claim("A different claim ...", full)


def test_reference_texts_follow_bucket_numbering():
    claims = {"0": {"documented_claim": "Claim A", "market_language_claim": "Plain A"},
              "1": {"documented_claim": "Claim B"}}
    assert ml.reference_texts(claims) == {0: "Claim A", 1: "Claim B"}
    assert ml.reference_texts(claims, "market") == {0: "Plain A", 1: "Claim B"}
    assert ml.reference_texts(["x", "y"]) == {1: "x", 2: "y"}  # plain list: bucket_entries starts at 1


def test_entry_is_labelled_from_both_scores():
    entry = {"similar_claims": [
                {"claim": "c1", "similarity_score": 0.9, "ref_claim_index": 0, "ref_claim_flag": "original"},
                {"claim": "c2", "similarity_score": 0.3, "ref_claim_index": 0, "ref_claim_flag": "original"}],
             "infringements": [{"ref_claim": "Ref", "claim": "c1", "calculated_similarity_score": 0.2},
                               {"ref_claim": "Ref", "claim": "c2", "calculated_similarity_score": 0.55}]}
    assert ml.label_entry_matches(entry, {"original": {0: "Ref"}})
    first, second = entry["similar_claims"]
    assert (first["match_label"], first["word_similarity_score"], first["word_overlap"]) == \
           ("verify_paraphrased", 0.2, "some")
    assert (second["match_label"], second["word_overlap"]) == ("verify_wording_only", "high")
    assert entry["match_label"] == "verify_paraphrased" and entry["best_similarity_score"] == 0.9
    assert not ml.label_entry_matches(entry, {"original": {0: "Ref"}})   # nothing new: no change reported


def test_rescoring_saves_labels_on_the_case():
    from src.structures import cases

    case_id = "US-LABELS-1"
    DB["patents"].replace_one({"_id": case_id}, {
        "_id": case_id, "title": "Eye tracker",
        "claims": {"0": {"documented_claim": REF, "claim_type": "asserted_claim"}},
        "infringements": [{
            "case_id": "US1", "title": "Candidate", "claims": [SAME_WORDS, PARAPHRASE],
            "similar_claims": [
                {"claim": SAME_WORDS, "similarity_score": 0.9, "ref_claim_index": 0, "ref_claim_flag": "original",
                 "justification": "identical"},
                {"claim": PARAPHRASE, "similarity_score": 0.8, "ref_claim_index": 0, "ref_claim_flag": "original",
                 "justification": "same elements, other words"}]}]}, upsert=True)

    chart, _patent, _product, error = cases.refresh_case_infringement_scores(case_id)
    assert error is None and chart

    entry = DB["patents"].find_one({"_id": case_id})["infringements"][0]
    by_claim = {m["claim"]: m for m in entry["similar_claims"]}
    assert by_claim[SAME_WORDS]["match_label"] == "strong"
    assert by_claim[SAME_WORDS]["word_similarity_score"] > 0.9
    assert by_claim[PARAPHRASE]["match_label"] == "verify_paraphrased"   # high LLM score, few shared words
    assert entry["match_label"] == "strong" and entry["best_similarity_score"] == 0.9


def test_cached_scores_still_get_labels():
    """A case saved before labels existed: scores are cached, the chart is served from them, labels are added."""
    from src.structures import cases

    case_id = "US-LABELS-2"
    DB["patents"].replace_one({"_id": case_id}, {
        "_id": case_id, "claims": {"0": {"documented_claim": REF, "claim_type": "asserted_claim"}},
        "infringements": [{"case_id": "US2", "claims": [SAME_WORDS],
                           "similar_claims": [{"claim": SAME_WORDS, "similarity_score": 0.9,
                                               "ref_claim_index": 0, "ref_claim_flag": "original"}]}]},
        upsert=True)
    cases.refresh_case_infringement_scores(case_id)                     # scores and caches the rows
    DB["patents"].update_one({"_id": case_id}, {"$unset": {"infringements.0.match_label": "",
                                                           "infringements.0.similar_claims.0.match_label": ""}})
    cases.refresh_case_infringement_scores(case_id)                     # served from the cache
    entry = DB["patents"].find_one({"_id": case_id})["infringements"][0]
    assert entry["match_label"] == "strong" and entry["similar_claims"][0]["match_label"] == "strong"
