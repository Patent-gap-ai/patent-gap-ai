"""Every candidate is compared with ALL claims of the case, whichever bucket found it (src/analysis/pipeline.py).
Offline: fake search, fake LLM, in-memory MongoDB."""
import re

import pytest

from tests.test_similarity import DB, _reseed
from src.analysis import llm_tasks, pipeline
from settings import SIMILARITY


def _case(texts):
    return {"claims": {str(i): {"claim_number": i + 1, "documented_claim": t, "market_language_claim": f"m{i + 1}",
                                "claim_type": "core_claim"} for i, t in enumerate(texts)}}


CAT = _case(["A method of exercising a cat.", "The method of claim 1 wherein small.",
             "The method of claim 1 wherein invisible.", "The method of claim 1 wherein fast."])


def test_small_patent_is_one_group_and_dependents_say_what_they_build_on():
    batches = pipeline.reference_batches(CAT)
    assert [[i for i, _ in b] for b in batches] == [[0, 1, 2, 3]]
    assert batches[0][1][1].startswith("(includes every element of [index=0]) The method of claim 1")
    assert batches[0][0][1] == "A method of exercising a cat."


def test_market_text_still_knows_the_parent():
    texts = dict(pipeline.reference_batches(CAT, "market")[0])
    assert texts[0] == "m1" and texts[2] == "(includes every element of [index=0]) m3"


def test_large_patent_groups_keep_the_independent_claim(monkeypatch):
    monkeypatch.setitem(SIMILARITY, "reference_claims_per_call", 4)
    texts = ["A device."] + [f"The device of claim 1, part {n}." for n in range(2, 9)] + \
            ["A method."] + ["The method of claim 9, step x."]
    batches = [[i for i, _ in b] for b in pipeline.reference_batches(_case(texts))]
    assert all(len(b) <= 4 for b in batches)
    assert sorted({i for b in batches for i in b}) == list(range(10))          # every claim is in a group
    for b in batches:                                                         # a dependent never travels alone
        assert all(i in (0, 8) or (0 in b if i < 8 else 8 in b) for i in b)


def test_every_candidate_meets_every_claim():
    cid = _reseed()
    case = DB["patents"].find_one({"_id": cid})
    every = sorted(int(k) for k in case["claims"])
    sent, real = [], llm_tasks.ask_json

    def spy(llm, prompt, schema, **kwargs):
        if "[index=" in prompt:
            sent[-1] |= {int(x) for x in re.findall(r"^\[index=(\d+)\]", prompt, re.M)}
        return real(llm, prompt, schema, **kwargs)
    llm_tasks.ask_json, compared = spy, 0
    try:
        for category in ("patent", "product"):
            for bucket in pipeline.prepare_case(cid, category=category)["buckets_to_analyse"]:
                found = (pipeline.search_patents(cid, bucket) if category == "patent"
                         else pipeline.search_products(cid, bucket))
                for c in found.get("candidates") or found.get("products") or []:
                    sent.append(set())
                    (pipeline.compare_patents if category == "patent" else pipeline.compare_products)(
                        cid, bucket, [c["id"]])
                    assert sorted(sent[-1]) == every, (bucket, c["id"])
                    result = pipeline._state(cid)[category][bucket]["results"][c["id"]]
                    assert result["checked_ref_claims"] == every and result["unchecked_ref_claims"] == []
                    compared += 1
                pipeline.save_bucket(cid, category, bucket)
            pipeline.save_results(cid, category)
    finally:
        llm_tasks.ask_json = real
    assert compared >= 2
    details = DB["patents"].find_one({"_id": cid})["infringement_details"]
    assert set(details["patent_checked_without_matches"]) == set(pipeline.BUCKET_ORDER)


def test_a_candidate_whose_every_group_fails_is_an_error(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("ollama is down")
    monkeypatch.setattr(llm_tasks, "compare_claims", broken)
    with pytest.raises(RuntimeError, match="ollama is down"):
        pipeline.compare_with_all_claims(None, pipeline.reference_batches(CAT), "original", ["x"], "s", "u")


def test_best_score_is_kept_when_a_claim_is_in_two_groups(monkeypatch):
    replies = iter([[{"ref_claim_index": 0, "claim": "x", "similarity_score": 0.4}],
                    [{"ref_claim_index": 0, "claim": "x", "similarity_score": 0.9}]])
    monkeypatch.setattr(llm_tasks, "compare_claims", lambda *a, **k: next(replies))
    batches = [[(0, "a"), (1, "b")], [(0, "a"), (2, "c")]]
    items, checked, errors = pipeline.compare_with_all_claims(None, batches, "original", ["x"], "s", "u")
    assert [i["similarity_score"] for i in items] == [0.9] and checked == [0, 1, 2] and errors == []
