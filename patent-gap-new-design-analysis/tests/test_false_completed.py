"""A failed analysis must never look like "completed, 0 matches". Offline (tests/fakes.py)."""
import asyncio

import pytest
import requests

from tests.test_similarity import DB, _agent, _reseed, fakes
from src.analysis import patent_search as ps
from src.analysis import pipeline

# the real functions: fakes.install() replaced them in patent_search
import importlib.util
_spec = importlib.util.spec_from_file_location("real_patent_search", ps.__file__)
real = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(real)
real.REQUEST_DELAY_S = 0


@pytest.fixture(autouse=True)
def _new_search(monkeypatch):
    """Every test starts like a new analysis, and never waits."""
    for module in (real, ps):
        module.reset_search_state()
        monkeypatch.setattr(module, "BUSY_WAIT_S", 0)


def _response(status, text=""):
    r = requests.Response()
    r.status_code, r._content, r.url = status, text.encode(), "https://test.example"
    return r


def test_blocked_sites_are_an_error(monkeypatch):
    monkeypatch.setattr(requests.Session, "request", lambda *a, **k: _response(403, "<html>blocked</html>"))
    with pytest.raises(real.PatentSearchFailed, match="403"):
        real.search_candidates(["eye tracking"], "US", [], [], 10)


def test_a_search_that_works_but_finds_nothing_is_not_an_error(monkeypatch):
    monkeypatch.setattr(requests.Session, "request", lambda *a, **k: _response(200, '{"results": {"cluster": []}}'))
    candidates, stats = real.search_candidates(["eye tracking"], "US", [], [], 10)
    assert candidates == [] and stats["source_errors"] == []


def _compare_all(cid):
    ids = [c["id"] for c in pipeline.search_patents(cid, "asserted")["candidates"]]
    for i in range(0, len(ids), 5):
        pipeline.compare_patents(cid, "asserted", ids[i:i + 5])
    return ids


def test_bucket_is_an_error_when_every_comparison_fails(monkeypatch):
    from src.analysis import llm_tasks
    cid = _reseed()
    pipeline.prepare_case(cid, category="patent")

    def broken(*a, **k):
        raise RuntimeError("ollama is down")
    monkeypatch.setattr(llm_tasks, "compare_claims", broken)
    _compare_all(cid)
    pipeline.save_bucket(cid, "patent", "asserted")
    flag = DB["patents"].find_one({"_id": cid})["patent_status_flags"]["asserted_claims_patent_analysis"]
    assert flag.startswith("Error") and "ollama is down" in flag
    assert "asserted" in pipeline.save_results(cid, "patent")["failed_buckets"]


def test_one_failed_comparison_is_a_warning(monkeypatch):
    from src.analysis import llm_tasks
    cid = _reseed()
    pipeline.prepare_case(cid, category="patent")
    good, calls = llm_tasks.compare_claims, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("timeout")
        return good(*a, **k)
    monkeypatch.setattr(llm_tasks, "compare_claims", flaky)
    _compare_all(cid)
    pipeline.save_bucket(cid, "patent", "asserted")
    result = pipeline.save_results(cid, "patent")
    assert result["failed_buckets"] == {} and "could not be compared" in result["warnings"][0]


@pytest.mark.parametrize("saved, key", [
    ({"success": True, "failed_buckets": {"asserted": "x", "core": "y"}}, "error"),
    ({"success": True, "failed_buckets": {"asserted": "x"}}, "warning"),
    ({"success": False, "error": "mongo down"}, "error"),
    ({"success": True, "failed_buckets": {}, "warnings": []}, None),
])
def test_phase_outcome(saved, key):
    from ai_workflow.similarity_agent import SimilarityAgent
    result = {}
    SimilarityAgent._check_outcome(result, {"buckets": ["asserted", "core"]}, saved)
    assert list(result) == ([key] if key else [])


def test_whole_phase_fails_when_the_sites_are_blocked(tmp_path):
    agent = _agent(fakes.FakeLLM(orchestrator="lazy"), tmp_path)
    agent.server_module = "tests.fake_blocked_server"
    result = asyncio.run(agent.run(fakes.REFERENCE_ID, fakes.USER_ID, "patent", {}))
    assert result["status"] == "FAILURE" and "no bucket could be analysed" in result["error"]
    assert agent.flags.calls == [("patent", "started"), ("patent", "error")]


def test_matches_that_cannot_be_saved_are_a_warning(monkeypatch):
    from src.structures import infringements
    cid = _reseed()
    pipeline.prepare_case(cid, category="patent")
    _compare_all(cid)
    monkeypatch.setattr(infringements, "create_infringement", lambda *a, **k: {"success": False, "message": "db"})
    pipeline.save_bucket(cid, "patent", "asserted")
    assert "could not be saved" in pipeline.save_results(cid, "patent")["warnings"][0]
