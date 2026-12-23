"""Local model first, cloud (Gemini) as backup; no code fallback when both fail.

Run from the project root:  python -m pytest tests/test_model_fallback.py -q
Offline: fake local and cloud models.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from tests import fakes  # noqa: E402

DB, _LLM = fakes.install()

from ai_workflow import llm_json, llm_router  # noqa: E402
from ai_workflow.fallback import FallbackModel  # noqa: E402
from ai_workflow.llm_json import LLMJsonError, ask_json  # noqa: E402
from ai_workflow.llm_router import ModelChoice  # noqa: E402
from ai_workflow.model_manager import ModelManager  # noqa: E402

llm_json.RETRY_DELAY_S = 0


class Answer(BaseModel):
    value: int


class Model:
    """A fake model: `replies` are returned in order; an Exception instance is raised instead."""

    def __init__(self, key: str, replies: list, provider: str = "ollama"):
        self.key = self.tag = key
        self.provider = provider
        self.replies = list(replies)
        self.calls = 0

    def _next(self):
        self.calls += 1
        reply = self.replies.pop(0) if self.replies else self.replies_default
        if isinstance(reply, Exception):
            raise reply
        return reply

    replies_default = '{"value": 0}'

    def chat(self, messages, **_):
        return self._next()

    def chat_message(self, messages, tools=None, **_):
        return {"role": "assistant", "content": self._next(), "tool_calls": []}


def wrap(local, backup, events=None):
    record = (lambda **kw: events.append(kw)) if events is not None else None
    return FallbackModel(local, "claim_comparison", lambda: backup, on_answer=record, log=lambda _: None)


def test_local_answer_is_used_and_backup_is_not_loaded():
    loaded = []
    local = Model("llama3.1-8b", ['{"value": 1}'])
    model = FallbackModel(local, "claim_comparison", lambda: loaded.append(1), log=lambda _: None)
    assert model.chat([]) == '{"value": 1}'
    assert loaded == []                                   # Gemini is only loaded when it is needed
    assert model.key == "llama3.1-8b" and model.provider == "ollama"


def test_failed_local_call_goes_to_the_backup():
    events = []
    local = Model("llama3.1-8b", [ConnectionError("Ollama is not running")])
    gemini = Model("gemini-2.5-flash", ['{"value": 2}'], provider="gemini")
    assert wrap(local, gemini, events).chat([]) == '{"value": 2}'
    assert events[-1]["fallback"] is True and events[-1]["model"] is gemini
    assert "Ollama is not running" in events[-1]["reason"]


def test_tool_calls_fall_back_too():
    local = Model("llama3.1-8b", [TimeoutError("timed out")])
    gemini = Model("gemini-2.5-flash", ["done"], provider="gemini")
    assert wrap(local, gemini).chat_message([], tools=[])["content"] == "done"


def test_no_backup_means_the_local_error_is_raised():
    local = Model("llama3.1-8b", [ConnectionError("Ollama is not running")])
    with pytest.raises(ConnectionError):
        wrap(local, None).chat([])


def test_backup_error_is_raised_no_code_fallback():
    local = Model("llama3.1-8b", [ConnectionError("down")])
    gemini = Model("gemini-2.5-flash", [RuntimeError("quota exceeded")], provider="gemini")
    with pytest.raises(RuntimeError, match="quota"):
        wrap(local, gemini).chat([])


def test_ask_json_uses_the_backup_after_invalid_local_replies():
    events = []
    local = Model("llama3.1-8b", ["not json", '{"value": "x"}', "{}"])
    gemini = Model("gemini-2.5-flash", ['{"value": 7}'], provider="gemini")
    assert ask_json(wrap(local, gemini, events), "q", Answer).value == 7
    assert local.calls == 3 and gemini.calls == 1
    assert events[-1]["fallback"] is True and "invalid JSON" in events[-1]["reason"]


def test_ask_json_fails_when_local_and_backup_fail():
    local = Model("llama3.1-8b", ["bad"] * 3)
    gemini = Model("gemini-2.5-flash", ["bad"] * 3, provider="gemini")
    with pytest.raises(LLMJsonError, match="llama3.1-8b.*gemini-2.5-flash"):
        ask_json(wrap(local, gemini), "q", Answer)


def test_ask_json_without_backup_keeps_the_old_behaviour():
    local = Model("llama3.1-8b", ["bad"] * 3)
    with pytest.raises(LLMJsonError, match="after 3 attempts"):
        ask_json(local, "q", Answer)                      # a plain model (no FallbackModel)


def test_cloud_backup_needs_the_switch_cloud_and_a_key(monkeypatch):
    monkeypatch.setattr(llm_router, "load_dotenv", lambda: None)
    monkeypatch.setattr(llm_router, "_cloud_key", lambda cfg: "key")
    monkeypatch.setenv("LLM_ALLOW_CLOUD", "true")
    monkeypatch.setenv("LLM_FALLBACK_TO_CLOUD", "true")
    choice = llm_router.cloud_backup("claim_comparison")
    assert choice and choice.provider == "gemini"
    assert llm_router.cloud_backup("web_search").key == choice.key   # grounding is a Gemini ability

    monkeypatch.setenv("LLM_FALLBACK_TO_CLOUD", "false")
    assert llm_router.cloud_backup("claim_comparison") is None
    monkeypatch.setenv("LLM_FALLBACK_TO_CLOUD", "true")
    monkeypatch.setenv("LLM_ALLOW_CLOUD", "false")
    assert llm_router.cloud_backup("claim_comparison") is None
    monkeypatch.setenv("LLM_ALLOW_CLOUD", "true")
    monkeypatch.setattr(llm_router, "_cloud_key", lambda cfg: None)
    assert llm_router.cloud_backup("claim_comparison") is None


def test_manager_wraps_local_models_and_records_who_answered(monkeypatch):
    manager = ModelManager()
    local = Model("llama3.1-8b", [ConnectionError("down"), '{"value": 1}'])
    gemini = Model("gemini-2.5-flash", ['{"value": 9}'], provider="gemini")
    monkeypatch.setattr(llm_router, "choose_model",
                        lambda task: ModelChoice(task, "ollama", "llama3.1-8b", False, "test"))
    monkeypatch.setattr(llm_router, "cloud_backup",
                        lambda task: ModelChoice(task, "gemini", "gemini-2.5-flash", False, "test"))
    monkeypatch.setattr(manager, "get_model", lambda key: local)
    monkeypatch.setattr(manager, "get_cloud_model", lambda key: gemini)

    model = manager.get_model_for_task("claim_comparison")
    assert isinstance(model, FallbackModel)
    assert json.loads(model.chat([]))["value"] == 9       # local failed -> Gemini
    assert json.loads(model.chat([]))["value"] == 1       # local works again
    status = manager.get_status()["task_choices"]["claim_comparison"]
    assert status["answered_by"] == {"gemini-2.5-flash": 1, "llama3.1-8b": 1}
    assert status["fallbacks_to_cloud"] == 1 and "down" in status["last_fallback_reason"]


def test_manager_returns_a_cloud_choice_unwrapped(monkeypatch):
    manager = ModelManager()
    gemini = Model("gemini-2.5-flash", [], provider="gemini")
    monkeypatch.setattr(llm_router, "choose_model",
                        lambda task: ModelChoice(task, "gemini", "gemini-2.5-flash", False, "test"))
    monkeypatch.setattr(manager, "get_cloud_model", lambda key: gemini)
    assert manager.get_model_for_task("web_search") is gemini


class _Flags:
    def update_infringement_analysis_flags(self, **_):
        pass


class BrokenOrchestrator:
    key = tag = "broken"
    provider = "ollama"

    def chat_message(self, *_a, **_k):
        raise ConnectionError("Ollama is not running and there is no Gemini key")


def test_analysis_stops_when_the_orchestrator_fails(tmp_path):
    """No code fallback: the code does NOT finish the analysis on its own when the model fails."""
    import asyncio
    from ai_workflow.similarity_agent import SimilarityAgent

    os.environ["FAKE_DUMP"] = str(tmp_path / "dump.json")
    agent = SimilarityAgent(BrokenOrchestrator(), log=lambda _: None, flags=_Flags())
    agent.server_module = "tests.fake_similarity_server"
    result = asyncio.run(agent.run(fakes.REFERENCE_ID, fakes.USER_ID))
    assert result["status"] == "FAILURE"
    assert "orchestrator model failed" in result["error"] and "Ollama is not running" in result["error"]
    assert result["trace"] == []                          # no tool was called by the code
