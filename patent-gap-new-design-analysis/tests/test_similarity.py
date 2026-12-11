"""Offline tests for the similarity analysis (Backend workflow). Run from the project root:
    python -m pytest tests -q

No network, Ollama, Gemini or real database is used (see tests/fakes.py).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from tests import fakes  # noqa: E402

DB, LLM = fakes.install()
BUCKETS = ["asserted", "independent", "core", "pivotal"]


def _reseed(isolated: bool = True) -> str:
    from src.analysis import pipeline

    cid = fakes.REFERENCE_ID
    pipeline.forget(cid)
    DB["patents"].delete_one({"_id": cid})
    DB["infringements"].delete_many({})
    DB["patents"].insert_one(fakes.seeded_case(cid, isolated=isolated))
    return cid


# ---------------------------------------------------------------------------
def test_claims_are_split_from_real_fetched_patents():
    from src.analysis.claims import reference_from_fetched, split_claims

    ref = reference_from_fetched({"_id": fakes.REFERENCE_ID, "fetched_data": fakes._fetched(fakes.REFERENCE_ID)})
    assert ref["title"] == "Portable eye tracking device"
    assert [n for n, _ in ref["claims"]] == list(range(1, 20))
    assert ref["claims"][1][1].startswith("The portable eye tracker device of claim 1, further comprising")
    # a number inside a claim must not start a new claim
    assert [n for n, _ in split_claims("1. A thing of size 2. Also small. 2. The thing of claim 1.")] == [1, 2]


def test_router_prefers_local_then_cloud_then_degraded(monkeypatch):
    from ai_workflow import llm_router

    # the router's own choice, not the LLM_MODEL_* pins in your .env
    monkeypatch.setattr(llm_router, "load_dotenv", lambda *a, **k: None)
    for task in ("ORCHESTRATOR", "CLAIM_EXTRACTION", "CLAIM_COMPARISON", "CLAIM_COMPARISON_FAST", "WEB_SEARCH"):
        monkeypatch.delenv(f"LLM_MODEL_{task}", raising=False)
    small_machine = {"gpu_type": "none", "vram_gb": 0, "ram_available_gb": 8, "ram_total_gb": 8}
    monkeypatch.setenv("LLM_ALLOW_CLOUD", "true")
    monkeypatch.setattr(llm_router, "_cloud_key", lambda cfg: None)
    choice = llm_router.choose_model("claim_comparison", small_machine)
    assert choice.is_local and choice.degraded                      # nothing big fits, no API key
    monkeypatch.setattr(llm_router, "_cloud_key", lambda cfg: "key")
    assert llm_router.choose_model("claim_comparison", small_machine).key == "gemini-2.5-flash"
    big_machine = {"gpu_type": "cuda", "vram_gb": 24, "ram_available_gb": 64, "ram_total_gb": 64}
    choice = llm_router.choose_model("claim_comparison", big_machine)
    assert choice.key == "qwen2.5-32b" and not choice.degraded
    assert llm_router.choose_model("web_search", big_machine).key == "gemini-2.5-flash"   # needs grounding
    monkeypatch.setenv("LLM_ALLOW_CLOUD", "false")
    with pytest.raises(llm_router.NoModelAvailable):
        llm_router.choose_model("web_search", big_machine)
    monkeypatch.setenv("LLM_MODEL_ORCHESTRATOR", "llama3.1-8b")
    assert llm_router.choose_model("orchestrator", small_machine).key == "llama3.1-8b"


# ---------------------------------------------------------------------------
def test_pipeline_patent_steps_follow_backend_order():
    from src.analysis import pipeline

    cid = _reseed()
    prepared = pipeline.prepare_case(cid, category="patent")
    assert prepared["buckets_to_analyse"] == BUCKETS
    assert prepared["labelled_by"].startswith("llm")
    with pytest.raises(RuntimeError, match="Finish the asserted bucket first"):
        pipeline.search_patents(cid, "independent")

    found = pipeline.search_patents(cid, "asserted")
    ids = [c["id"] for c in found["candidates"]]
    assert "EP3999999A1" in ids and cid not in ids          # the reference patent itself is skipped
    assert len(ids) <= 10
    compared = pipeline.compare_patents(cid, "asserted", ids + ["NOPE"])
    assert compared["unknown_ids"] == ["NOPE"]
    while compared["not_compared_yet"]:
        compared = pipeline.compare_patents(cid, "asserted", compared["not_compared_yet"])
    saved = pipeline.save_bucket(cid, "patent", "asserted")
    with_matches = pipeline.progress(cid)["patent"]["asserted"]["with_matches"]
    assert saved["saved"] == with_matches >= 1                 # only candidates with matches are saved
    assert saved["saved"] + saved["without_matches"] == len(ids)
    assert pipeline.current_bucket(cid, "patent") == "independent"

    # the next bucket never gets the candidates of an earlier bucket again (Backend ids_to_avoid)
    again = pipeline.search_patents(cid, "independent")
    assert not set(c["id"] for c in again["candidates"]) & set(ids)
    pipeline.skip_bucket(cid, "patent", "independent", "network down")
    case = DB["patents"].find_one({"_id": cid})
    flags = case["patent_status_flags"]
    assert flags["asserted_claims_patent_analysis"] == "Completed"
    assert flags["independent_claims_patent_analysis"] == "Error: network down"

    result = pipeline.save_results(cid, "patent")
    case = DB["patents"].find_one({"_id": cid})
    assert result["saved"] == saved["saved"]
    assert len(case["infringement_details"]["patent_ids"]["asserted"]) == saved["saved"]
    assert DB["infringements"].count_documents({"parent_case_id": cid}) == len(case["infringements"])
    assert all(i.get("similar_claims") for i in case["infringements"])


def test_pipeline_product_steps_use_retail_search_classes():
    from src.analysis import pipeline

    cid = _reseed()
    prepared = pipeline.prepare_case(cid, category="product")
    assert prepared["retail_search_classes"][0]["title"] == "Eye tracking glasses"
    products = pipeline.search_products(cid, "asserted")
    assert [p["name"] for p in products["products"]] == ["GazeGlass Pro eye tracking glasses"]
    pipeline.compare_products(cid, "asserted", [products["products"][0]["id"]])
    assert pipeline.save_bucket(cid, "product", "asserted")["saved"] == 1
    assert pipeline.save_results(cid, "product")["saved"] == 1


def test_prepare_refuses_rule_labelled_claims_and_missing_data():
    from src.analysis import pipeline

    cid = _reseed(isolated=False)
    with pytest.raises(RuntimeError, match="no claim isolation"):
        pipeline.prepare_case(cid)
    _reseed()
    DB["patents"].update_one({"_id": cid}, {"$set": {"keywords": []}})
    with pytest.raises(ValueError, match="Keywords are required"):
        pipeline.prepare_case(cid)


# ---------------------------------------------------------------------------
class FakeFlags:
    def __init__(self):
        self.calls = []

    def update_infringement_analysis_flags(self, **kwargs):
        self.calls.append((kwargs["category"], kwargs["update_type"]))


class FakeAudit:
    def __init__(self):
        self.kinds = []

    def __call__(self, **kwargs):
        self.kinds.append((kwargs["kind"], kwargs["payload"].get("category")))


class BrokenModel(fakes.FakeLLM):
    def chat_message(self, *a, **k):
        raise RuntimeError("ollama is down and there is no Gemini key")


def _agent(model, tmp_path: Path):
    from ai_workflow.similarity_agent import SimilarityAgent

    os.environ["FAKE_DUMP"] = str(tmp_path / "dump.json")
    agent = SimilarityAgent(model, log=lambda _: None, flags=FakeFlags(), audit=FakeAudit())
    agent.server_module = "tests.fake_similarity_server"
    return agent


def _searches(trace, tool):
    return [t["arguments"]["bucket"] for t in trace if t["tool"] == tool]


@pytest.mark.parametrize("orchestrator", ["active", "lazy"])
def test_patent_phase_over_mcp(orchestrator, tmp_path):
    agent = _agent(fakes.FakeLLM(orchestrator=orchestrator), tmp_path)
    result = asyncio.run(agent.run(fakes.REFERENCE_ID, fakes.USER_ID, "patent", {"owners": ["Tobii AB"]}))
    trace = result["trace"]
    assert result["status"] == "SUCCESS", result.get("error")
    assert result["buckets"] == BUCKETS
    # Backend order: every bucket searched once, in order, and closed by the code before the next one
    assert _searches(trace, "search_similar_patents") == BUCKETS
    closes = [(t["tool"], t["arguments"]["bucket"]) for t in trace if t["tool"] in ("save_bucket", "skip_bucket")]
    assert [b for _, b in closes] == BUCKETS
    assert all(t["by"] == "code" for t in trace if t["tool"] in ("save_bucket", "skip_bucket", "save_infringements"))
    assert all(t["arguments"]["case_id"] == fakes.REFERENCE_ID for t in trace)   # the model cannot pick a case
    assert not any(t["tool"].startswith("search_products") for t in trace)
    # every candidate found was compared
    # (the trace keeps the first 2000 characters of each result, so count with patterns)
    found = sum(int(m) for t in trace if t["tool"] == "search_similar_patents"
                for m in re.findall(r'"new_candidates": (\d+)', t["result"]))
    compared = sum(t["result"].count('{"id": ') for t in trace if t["tool"] == "compare_candidates")
    assert found == compared >= 1
    if orchestrator == "lazy":
        assert {t["by"] for t in trace} == {"code"}          # a model that never calls tools: the code does it
    else:
        model_compare = [t for t in trace if t["by"] == "model" and t["tool"] == "compare_candidates"][0]
        assert isinstance(model_compare["arguments"]["candidate_ids"], list)   # "a,b" text became a list
        assert '"success": true' in model_compare["result"]
    assert agent.flags.calls == [("patent", "started"), ("patent", "completed")]
    assert agent.audit.kinds == [("analysis_start", "patent"), ("analysis_complete", "patent")]
    stored = json.loads(Path(os.environ["FAKE_DUMP"]).read_text())
    case = stored["case"]
    assert case["owners"] == ["Tobii AB"]                    # the request-body override reached the tools
    assert "Head-mounted gaze tracking glasses" in {i.get("title") for i in case["infringements"]}
    assert all(i["similar_claims"] for i in case["infringements"])   # only candidates with matches
    assert all(isinstance(i.get("infringements"), list) and i["infringements"] for i in case["infringements"])
    assert set(case["infringement_details"]) >= {"patent_ids", "search_keywords", "claim_type"}


def test_product_phase_over_mcp(tmp_path):
    agent = _agent(fakes.FakeLLM(orchestrator="active"), tmp_path)
    result = asyncio.run(agent.run(fakes.REFERENCE_ID, fakes.USER_ID, "product", {"owners": ["Tobii AB"]}))
    trace = result["trace"]
    assert result["status"] == "SUCCESS", result.get("error")
    guard = [t for t in trace if t["tool"] == "search_similar_patents"]
    assert guard and "not available" in guard[0]["result"]                  # patent tool refused here
    assert _searches(trace, "search_products") == BUCKETS
    assert result["saved"]["saved"] == 1
    stored = json.loads(Path(os.environ["FAKE_DUMP"]).read_text())
    assert [i["product_name"] for i in stored["case"]["infringements"]] == ["GazeGlass Pro eye tracking glasses"]
    assert agent.flags.calls == [("product", "started"), ("product", "completed")]


def test_model_failure_stops_the_phase_without_code_fallback(tmp_path):
    agent = _agent(BrokenModel(), tmp_path)
    result = asyncio.run(agent.run(fakes.REFERENCE_ID, fakes.USER_ID, "patent", {}))
    assert result["status"] == "FAILURE" and "orchestrator model failed" in result["error"]
    assert not [t for t in result["trace"] if t["tool"].startswith(("search", "compare", "save"))]
    assert agent.flags.calls == [("patent", "started"), ("patent", "error")]
    assert agent.audit.kinds == [("analysis_start", "patent"), ("analysis_failed", "patent")]


# ---------------------------------------------------------------------------
def test_old_case_gets_llm_isolation_before_analysis():
    import controller as c

    cid = _reseed(isolated=False)
    assert c._prepare_claims(cid, {}) is None
    case = DB["patents"].find_one({"_id": cid})
    assert case["claims_labelled_by"].startswith("llm") and case["keywords"]
    assert {v["claim_type"] for v in case["claims"].values()} >= {"asserted_claim", "independent_claim"}


def test_route_validates_and_runs_both_phases(tmp_path, monkeypatch):
    import controller as c
    from ai_workflow import similarity_agent
    from app import app

    _reseed()
    c.USERS.setdefault(fakes.USER_ID, {"_id": fakes.USER_ID, "email": "a@b.com", "full_name": "T",
                                       "fetching_patents": [], "error_patents": []})
    c.USERS.setdefault("intruder", {"_id": "intruder", "email": "x@y.com", "full_name": "X",
                                    "fetching_patents": [], "error_patents": []})
    built = []

    def build(log=print):
        agent = similarity_agent.SimilarityAgent(fakes.FakeLLM(orchestrator="lazy"), log=log, flags=FakeFlags(),
                                                 audit=FakeAudit())
        agent.server_module = "tests.fake_similarity_server"
        built.append(agent)
        return agent
    monkeypatch.setattr(similarity_agent, "build_similarity_agent", build)
    started = []
    monkeypatch.setattr(c, "start_similarity_thread",
                        lambda app_, cid, uid, ov: (started.append((cid, uid, ov)) or True, None))
    client = app.test_client()
    url = f"/api/similarity-analysis-live/{fakes.REFERENCE_ID.lower()}"
    user = {"X-User-ID": fakes.USER_ID}
    assert client.post(url).status_code == 409                                         # no user
    assert client.post(url, headers={"X-User-ID": "nobody"}).status_code == 401
    assert client.post("/api/similarity-analysis-live/US0000000", headers=user).status_code == 404
    assert client.post(url, headers={"X-User-ID": "intruder"}).status_code == 403
    # Backend's checks: owners are required (request body, case owners, or assignee/applicant/inventors)
    saved = DB["patents"].find_one({"_id": fakes.REFERENCE_ID})
    DB["patents"].update_one({"_id": fakes.REFERENCE_ID},
                             {"$set": {"owners": [], "current_assignee": [], "applicant": "", "inventors": []}})
    no_owner = client.post(url, headers=user)
    assert no_owner.status_code == 400 and no_owner.get_json()["message"] == "Owners are required"
    DB["patents"].replace_one({"_id": fakes.REFERENCE_ID}, saved)
    ok = client.post(url, headers=user, json={"country": "US", "keywords": []})
    assert ok.status_code == 200 and ok.get_json()["case_id"] == fakes.REFERENCE_ID
    assert started == [(fakes.REFERENCE_ID, fakes.USER_ID, {"country": "US"})]          # empty fields dropped

    # the worker itself (run synchronously here): patent and product phases in parallel threads
    c._RUNNING.add(fakes.REFERENCE_ID)
    result = c.run_similarity_analysis(app, fakes.REFERENCE_ID, fakes.USER_ID, {})
    assert result["status"] == "SUCCESS", result.get("error")
    assert result["patent"]["status"] == result["product"]["status"] == "SUCCESS"
    assert sorted(a.flags.calls[0][0] for a in built) == ["patent", "product"]
    case = DB["patents"].find_one({"_id": fakes.REFERENCE_ID})
    assert case["analysis_status"] == "completed" and fakes.REFERENCE_ID not in c._RUNNING
    run_file = ROOT / "output" / f"{fakes.REFERENCE_ID}_similarity.json"
    assert run_file.exists()
    run_file.unlink()
    status = client.get(f"/api/case-status/{fakes.REFERENCE_ID}").get_json()
    assert status["analysis_status"] == "completed"
