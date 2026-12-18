"""Feature matrix (src/analysis/feature_matrix.py). Offline: scripted LLM, in-memory MongoDB."""
import json
import re

import pytest

from ai_workflow import llm_json
from src.analysis import feature_matrix as fm
from tests.test_similarity import DB, _reseed, fakes


class MatrixLLM:
    """Says a claim feature is present when a product feature contains its first word."""
    key = "fake"

    def __init__(self, broken=False):
        self.calls, self.broken = 0, broken

    def chat(self, messages, format=None, options=None, **_):
        self.calls += 1
        if self.broken:
            raise RuntimeError("ollama is down")
        prompt = messages[-1]["content"]
        if format["title"] == "ClaimFeatures":
            return json.dumps({"features": ["frame", "illuminator"]})
        product = re.findall(r"^(\d+)\. (.+)$", prompt, re.M)
        out = {}
        for name, text in re.findall(r"^(feature_\d+): (.+)$", prompt, re.M):
            hit = next((int(n) for n, p in product if text.split()[0].lower() in p.lower()), 0)
            out[name] = {"product_feature": hit, "percentage": 90 if hit else 5, "justification": "because"}
        return json.dumps(out)


def _case():
    return {"claims": {"0": {"documented_claim": "c1", "features": ["frame for a user", "laser beam"]},
                       "1": {"documented_claim": "c2", "features": ["camera"]},
                       "2": {"documented_claim": "c3", "features": []}},
            "infringements": [
                {"product_id": "P1", "product_name": "Glasses", "claims": ["Light frame", "Scene camera"],
                 "similar_claims": [{"ref_claim_index": 0}, {"ref_claim_index": 2}]},
                {"case_id": "US1", "claims": ["a patent, not a product"], "similar_claims": [{"ref_claim_index": 0}]}]}


@pytest.fixture(autouse=True)
def _no_delay(monkeypatch):
    monkeypatch.setattr(llm_json, "RETRY_DELAY_S", 0)


def test_rows_have_backend_fields_and_only_matched_claims():
    saved = {}
    result = fm.build_feature_matrix(_case(), MatrixLLM(), save=saved.update)
    rows = saved["feature_matrix"]
    assert result["status"] == "completed" and {r["ref_claim_index"] for r in rows} == {0, 2}
    assert set(rows[0]) == {"ref_claim_index", "feature", "inf_claim", "product_id", "possible_infringement",
                            "possible_infringement_percentage", "possible_infringement_justification"}
    assert (rows[0]["inf_claim"], rows[0]["possible_infringement"]) == ("Light frame", True)
    assert (rows[1]["inf_claim"], rows[1]["possible_infringement"]) == ("", False)
    assert saved["claim_features"]["2"] == ["frame", "illuminator"]        # extracted once: it had none


def test_all_claims_setting(monkeypatch):
    monkeypatch.setattr(fm, "CLAIMS_TO_CHECK", "all")
    assert fm.build_feature_matrix(_case(), MatrixLLM())["pairs"] == 3


def test_finished_pairs_are_not_computed_again():
    case = _case()
    fm.build_feature_matrix(case, MatrixLLM(), save=case.update)
    llm = MatrixLLM()
    case["claims"]["2"]["features"] = case["claim_features"]["2"]
    assert fm.build_feature_matrix(case, llm, save=case.update)["reused"] == 2 and llm.calls == 0
    case["claims"]["0"]["features"] = ["changed"]                          # a changed claim is checked again
    assert fm.build_feature_matrix(case, llm)["reused"] == 1 and llm.calls == 1


def test_many_features_are_sent_in_batches():
    case = _case()
    case["claims"]["0"]["features"] = [f"part {n}" for n in range(20)]
    case["infringements"][0]["similar_claims"] = [{"ref_claim_index": 0}]
    llm = MatrixLLM()
    assert fm.build_feature_matrix(case, llm)["rows"] == 20 and llm.calls == 3


def test_contradicting_answers_are_rejected():
    class Wrong(MatrixLLM):
        def chat(self, *a, **k):
            return json.dumps({"feature_1": {"product_feature": 0, "percentage": 95, "justification": "x"}})
    with pytest.raises(llm_json.LLMJsonError, match="product_feature is 0"):
        fm.check_features(Wrong(), ["frame"], "Glasses", ["Light frame"])


def test_broken_model_is_an_error_and_stops_early():
    case = _case()
    case["claims"] = {str(i): {"features": ["frame"]} for i in range(10)}
    case["infringements"][0]["similar_claims"] = [{"ref_claim_index": i} for i in range(10)]
    llm = MatrixLLM(broken=True)
    result = fm.build_feature_matrix(case, llm)
    assert result["status"] == "error" and result["failed"] == 10 and llm.calls == 3


def test_no_products_is_skipped_without_a_model():
    case = _case()
    case["infringements"].pop(0)
    assert fm.build_feature_matrix(case)["status"] == "skipped"


@pytest.mark.parametrize("broken", [False, True])
def test_analysis_builds_the_matrix(monkeypatch, broken):
    import controller as c
    from ai_workflow.model_manager import model_manager
    from app import app
    from src.analysis import pipeline

    cid = _reseed()
    pipeline.prepare_case(cid, category="product")           # a real product match from the fake search
    found = pipeline.search_products(cid, "asserted")["products"]
    pipeline.compare_products(cid, "asserted", [found[0]["id"]])
    pipeline.save_bucket(cid, "product", "asserted")
    monkeypatch.setattr(c, "_run_phase", lambda app_, cid_, uid, cat, ov, out: out.update({cat: {"status": "SUCCESS"}}))
    monkeypatch.setattr(model_manager, "get_model_for_task", lambda task: MatrixLLM(broken))
    monkeypatch.chdir(__import__("tempfile").mkdtemp())
    c.run_similarity_analysis(app, cid, fakes.USER_ID)
    case = DB["patents"].find_one({"_id": cid})
    assert case["analysis_status"] == "completed"
    if broken:
        assert case["feature_matrix_status"] == "error" and "feature matrix:" in case["analysis_warning"]
    else:
        assert case["feature_matrix_status"] == "completed" and case["analysis_warning"] == ""
        assert any(r["possible_infringement"] for r in case["feature_matrix"])
    # a later rescoring must keep the matrix
    from src.structures import cases
    cases.refresh_case_infringement_scores(cid)
    assert DB["patents"].find_one({"_id": cid})["feature_matrix"] == case["feature_matrix"]