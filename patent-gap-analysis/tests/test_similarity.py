"""Offline tests for the similarity analysis. Run from the project root:  python -m pytest tests -q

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


# ---------------------------------------------------------------------------
def test_claims_are_split_from_real_fetched_patents():
    from src.analysis.claims import default_claim_types, reference_from_fetched, split_claims

    ref = reference_from_fetched({"_id": fakes.REFERENCE_ID, "fetched_data": fakes._fetched(fakes.REFERENCE_ID)})
    assert ref["title"] == "Portable eye tracking device"
    assert [n for n, _ in ref["claims"]] == list(range(1, 20))
    assert ref["claims"][1][1].startswith("The portable eye tracker device of claim 1, further comprising")
    types = default_claim_types(ref["claims"])
    assert types[1] == "asserted_claim" and types[16] == "independent_claim"
    # a number inside a claim must not start a new claim
    assert [n for n, _ in split_claims("1. A thing of size 2. Also small. 2. The thing of claim 1.")] == [1, 2]


def test_router_prefers_local_then_cloud_then_degraded(monkeypatch):
    from ai_workflow import llm_router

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


def test_gemini_messages_keep_tool_calls_and_results():
    from ai_workflow.llm_clients import GeminiModel, inline_json_schema_refs
    from src.analysis.schemas import ProductSimilarityClaimList

    system, contents = GeminiModel._to_contents([
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "a", "arguments": {"x": 1}}}, {"function": {"name": "b", "arguments": {}}}]},
        {"role": "tool", "tool_name": "a", "content": "ra"},
        {"role": "tool", "tool_name": "b", "content": "rb"},
    ])
    assert system == "rules"
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert len(contents[2].parts) == 2                     # both results in one turn
    schema = inline_json_schema_refs(ProductSimilarityClaimList.model_json_schema())
    assert "$ref" not in json.dumps(schema) and "$defs" not in schema


# ---------------------------------------------------------------------------
def test_pipeline_steps_in_process():
    from src.analysis import pipeline

    cid = fakes.REFERENCE_ID
    pipeline.forget(cid)
    prepared = pipeline.prepare_case(cid)
    assert prepared["buckets_to_analyse"] == ["asserted", "independent", "core", "pivotal"]
    assert prepared["labelled_by"].startswith("LLM")
    case = DB["patents"].find_one({"_id": cid})
    assert case["claims"]["0"]["claim_type"] == "asserted_claim" and case["claims"]["0"]["claim_number"] == 1
    assert case["keywords"] and case["keywords_source"] == "llm"

    found = pipeline.search_patents(cid, "asserted")
    ids = [c["id"] for c in found["candidates"]]
    assert "EP3999999A1" in ids and cid not in ids          # the reference patent itself is skipped
    compared = pipeline.compare_patents(cid, "asserted", ["EP3999999A1", "US6368227", "NOPE"])
    rows = {r["id"]: r for r in compared["results"]}
    assert rows["EP3999999A1"]["matches"] >= 1 and compared["unknown_ids"] == ["NOPE"]

    products = pipeline.search_products(cid, "asserted")
    assert [p["name"] for p in products["products"]] == ["GazeGlass Pro eye tracking glasses"]
    assert products["not_a_product_page"] == 0 and products["links_checked"] == 1   # listing + amazon dropped
    pipeline.compare_products(cid, "asserted", [products["products"][0]["id"]])

    saved_patents = pipeline.save_results(cid, "patent")
    saved_products = pipeline.save_results(cid, "product")
    assert saved_patents["saved"] >= 1 and saved_products["saved"] == 1
    case = DB["patents"].find_one({"_id": cid})
    kinds = {("product" if i.get("product_id") else "patent") for i in case["infringements"]}
    assert kinds == {"patent", "product"}
    assert case["patent_status_flags"]["asserted_claims_patent_analysis"] == "Completed"
    assert DB["infringements"].count_documents({"parent_case_id": cid}) == len(case["infringements"])


# ---------------------------------------------------------------------------
class FakeFlags:
    def __init__(self):
        self.calls = []

    def update_infringement_analysis_flags(self, **kwargs):
        self.calls.append((kwargs["category"], kwargs["update_type"]))


def _run_agent(orchestrator: str, tmp_path: Path) -> tuple[dict, dict, FakeFlags]:
    from ai_workflow.similarity_agent import SimilarityAgent

    dump = tmp_path / "dump.json"
    os.environ["FAKE_DUMP"] = str(dump)
    flags = FakeFlags()
    agent = SimilarityAgent(fakes.FakeLLM(orchestrator=orchestrator), log=lambda _: None, flags=flags)
    agent.server_module = "tests.fake_similarity_server"
    result = asyncio.run(agent.run(fakes.REFERENCE_ID, fakes.USER_ID, {"owners": ["Tobii AB"]}))
    return result, json.loads(dump.read_text()), flags


@pytest.mark.parametrize("orchestrator", ["active", "lazy"])
def test_agent_end_to_end_over_mcp(orchestrator, tmp_path):
    result, stored, flags = _run_agent(orchestrator, tmp_path)
    trace = result["trace"]
    assert result["status"] == "SUCCESS", result
    assert result["buckets"] == ["asserted", "independent", "core", "pivotal"]
    # every bucket was searched and compared, in both phases
    for phase, search, compare in (("patent", "search_similar_patents", "compare_candidates"),
                                   ("product", "search_products", "compare_products")):
        for bucket in result["buckets"]:
            assert any(t["tool"] == search and t["arguments"].get("bucket") == bucket for t in trace), (phase, bucket)
        assert any(t["tool"] == compare for t in trace)
    assert all(t["arguments"]["case_id"] == fakes.REFERENCE_ID for t in trace)   # the model cannot pick a case
    by = {t["by"] for t in trace}
    if orchestrator == "lazy":
        assert by == {"code"}                       # a model that never calls tools: the code does it all
    else:
        assert "model" in by
        guard = [t for t in trace if t["phase"] == "product" and t["tool"] == "search_similar_patents"]
        assert guard and "not available" in guard[0]["result"]
        # the model's own choice (sent as "id1,id2" text) is used, then the code adds a 3rd candidate
        model_compare = [t for t in trace if t["by"] == "model" and t["tool"] == "compare_candidates"][0]
        assert model_compare["arguments"]["candidate_ids"] == ["EP3999999A1", "US20230350060A1"]
        assert '"success": true' in model_compare["result"]
        forced = [t for t in trace if t["by"] == "code" and t["tool"] == "compare_candidates"]
        assert forced and len(forced[0]["arguments"]["candidate_ids"]) == 1
    assert result["patent"]["saved"]["saved"] >= 1 and result["product"]["saved"]["saved"] == 1
    assert flags.calls == [("patent", "started"), ("patent", "completed"), ("product", "started"),
                           ("product", "completed")]
    case = stored["case"]
    titles = {i.get("title") or i.get("product_name") for i in case["infringements"]}
    assert "Head-mounted gaze tracking glasses" in titles and "GazeGlass Pro eye tracking glasses" in titles
    assert case["owners"] == ["Tobii AB"]                        # request-body override reached the tools
    assert set(case["infringement_details"]) >= {"patent_ids", "product_ids", "search_keywords"}
    # every saved hit got embedding/TF-IDF score rows from scorer.py, products included
    assert all(isinstance(i.get("infringements"), list) and i["infringements"] for i in case["infringements"])
    # buckets other than "asserted" search with extra words from their own claims
    searches = {t["arguments"]["bucket"]: re.search(r'"keywords_used": \[([^\]]*)\]', t["result"]).group(1)
                for t in trace if t["tool"] == "search_similar_patents" and '"keywords_used"' in t["result"]}
    assert searches["independent"] != searches["asserted"]


# ---------------------------------------------------------------------------
def test_route_validates_and_runs(tmp_path, monkeypatch):
    import controller as c
    from ai_workflow import similarity_agent
    from app import app

    c.USERS.setdefault(fakes.USER_ID, {"_id": fakes.USER_ID, "email": "a@b.com", "full_name": "T",
                                       "fetching_patents": [], "error_patents": []})
    c.USERS.setdefault("intruder", {"_id": "intruder", "email": "x@y.com", "full_name": "X",
                                    "fetching_patents": [], "error_patents": []})

    def build(log=print):
        agent = similarity_agent.SimilarityAgent(fakes.FakeLLM(orchestrator="lazy"), log=log, flags=FakeFlags())
        agent.server_module = "tests.fake_similarity_server"
        return agent
    monkeypatch.setattr(similarity_agent, "build_similarity_agent", build)
    started = []
    monkeypatch.setattr(c, "start_similarity_thread",
                        lambda app_, cid, uid, ov: (started.append((cid, uid, ov)) or True, None))
    client = app.test_client()
    url = f"/api/similarity-analysis-live/{fakes.REFERENCE_ID.lower()}"
    assert client.post(url).status_code == 409                                         # no user
    assert client.post(url, headers={"X-User-ID": "nobody"}).status_code == 401
    assert client.post("/api/similarity-analysis-live/US0000000", headers={"X-User-ID": fakes.USER_ID}).status_code == 404
    assert client.post(url, headers={"X-User-ID": "intruder"}).status_code == 403
    ok = client.post(url, headers={"X-User-ID": fakes.USER_ID}, json={"country": "US", "keywords": []})
    assert ok.status_code == 200 and ok.get_json()["case_id"] == fakes.REFERENCE_ID
    assert started == [(fakes.REFERENCE_ID, fakes.USER_ID, {"country": "US"})]          # empty fields dropped

    # the worker itself (run synchronously here) records the outcome on the case
    os.environ["FAKE_DUMP"] = str(tmp_path / "dump.json")
    c._RUNNING.add(fakes.REFERENCE_ID)
    result = c.run_similarity_analysis(app, fakes.REFERENCE_ID, fakes.USER_ID, {})
    assert result["status"] == "SUCCESS"
    case = DB["patents"].find_one({"_id": fakes.REFERENCE_ID})
    assert case["analysis_status"] == "completed" and fakes.REFERENCE_ID not in c._RUNNING
    assert (ROOT / "output" / f"{fakes.REFERENCE_ID}_similarity.json").exists()
    (ROOT / "output" / f"{fakes.REFERENCE_ID}_similarity.json").unlink()
    status = client.get(f"/api/case-status/{fakes.REFERENCE_ID}").get_json()
    assert status["analysis_status"] == "completed"