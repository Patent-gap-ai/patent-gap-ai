"""The case's analysis_models lists the model of every task, including the tasks that run inside the MCP
tool server (claim_extraction, claim_comparison), not only the orchestrator.

Run from the project root:  python -m pytest tests/test_analysis_models.py -q
Offline: in-memory MongoDB, scripted LLM and fake search (tests/fakes.py).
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


class _Flags:
    def update_infringement_analysis_flags(self, **_kwargs):
        pass


def test_models_used_reports_this_process_choices():
    from ai_workflow.model_manager import model_manager
    from src.analysis import pipeline

    model_manager.get_model_for_task("claim_comparison")          # the fake manager records the choice
    models = pipeline.models_used()
    assert models["claim_comparison"] == {"model": "fake-model", "provider": "fake", "degraded": False}


def test_case_lists_every_task_model(tmp_path, monkeypatch):
    import controller as c
    from ai_workflow import similarity_agent
    from app import app

    def build(log=print):
        agent = similarity_agent.SimilarityAgent(fakes.FakeLLM(key="orchestrator-model", orchestrator="lazy"),
                                                 log=log, flags=_Flags())
        agent.server_module = "tests.fake_similarity_server"      # real MCP server process, offline fakes
        return agent
    monkeypatch.setattr(similarity_agent, "build_similarity_agent", build)
    # the Flask process only ever chooses the orchestrator
    monkeypatch.setattr(c, "model_manager_status",
                        lambda: {"orchestrator": {"model": "orchestrator-model", "provider": "fake",
                                                  "degraded": False}})
    os.environ["FAKE_DUMP"] = str(tmp_path / "dump.json")

    c._RUNNING.add(fakes.REFERENCE_ID)
    result = c.run_similarity_analysis(app, fakes.REFERENCE_ID, fakes.USER_ID, {})
    (ROOT / "output" / f"{fakes.REFERENCE_ID}_similarity.json").unlink(missing_ok=True)

    assert result["status"] == "SUCCESS", result
    assert "claim_comparison" in result["patent"]["models"]         # reported back by each MCP server
    assert "claim_comparison" in result["product"]["models"]
    models = DB["patents"].find_one({"_id": fakes.REFERENCE_ID})["analysis_models"]
    assert models["orchestrator"]["model"] == "orchestrator-model"  # from the Flask process
    assert models["claim_extraction"]["model"] == "fake-model"      # from the MCP server
    assert models["claim_comparison"]["model"] == "fake-model"
    assert models["claim_comparison (product)"]["model"] == "fake-model"   # the product phase's server
