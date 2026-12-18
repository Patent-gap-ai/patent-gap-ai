"""Fetch by id with Backend's claim isolation: fetch -> validate -> isolate_claims (LLM) -> create_patent.

Run from the project root:  python -m pytest tests/test_fetch_isolation.py -q
Offline: saved example fetches, fake LLM, in-memory MongoDB.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from tests import fakes  # noqa: E402

DB, LLM = fakes.install()

from ai_workflow import llm_json  # noqa: E402
from ai_workflow.agent_builder import PatentAgent  # noqa: E402
from src.analysis import isolation  # noqa: E402
from src.analysis.schemas import ALLOWED_CLAIM_TYPES  # noqa: E402
from src.mcp_tools import cases as tools  # noqa: E402
from src.structures.patent_case import claims_and_text  # noqa: E402

llm_json.RETRY_DELAY_S = 0


def fetched(patent_id: str) -> dict:
    return {**fakes._fetched(patent_id), "fetched_at": f"t-{patent_id}"}


# -- the isolation itself ------------------------------------------------------------
def test_every_claim_is_isolated_in_batches_of_four():
    from ai_workflow.model_manager import model_manager
    llm = model_manager.get_model_for_task("claim_extraction")   # the fake in use (several test files install one)
    llm.calls.clear()
    result = isolation.isolate_fetch(fetched("US9710058B2"))
    assert result["success"], result
    assert result["claims_total"] == 19 and set(result["claims"]) == {str(n) for n in range(1, 20)}
    for label in result["claims"].values():
        assert label["claim_type"] in ALLOWED_CLAIM_TYPES and label["market_language_claim"] and label["features"]
    assert llm.calls.count("IsolatedClaimBatch") == 5            # 19 claims -> 4+4+4+4+3
    assert result["keywords"] and result["model"] == "fake-model"
    assert sum(result["claim_types"].values()) == 19


def test_code_splitting_keeps_the_exact_claim_text():
    claims, title, abstract = claims_and_text(fetched("US9710058B2"))
    assert claims[0][0] == 1 and claims[0][1].startswith("A portable eye tracker device comprising")
    assert title == "Portable eye tracking device" and abstract


class Picky:
    """Leaves out one claim of the first batch on the first try, then answers correctly."""
    key = tag = "picky"
    provider = "ollama"

    def __init__(self):
        self.tries = 0

    def chat(self, messages, format=None, **_):
        title = format.get("title")
        if title == "PatentKeywords":
            return json.dumps({"keywords": ["a b", "c d", "e f"]})
        if title == "ClaimTypeSelection":
            return json.dumps(fakes.FakeLLM._types(messages[-1]["content"]))
        self.tries += 1
        answer = fakes.FakeLLM._isolate(messages[0]["content"])
        if self.tries == 1:
            answer.pop(next(iter(answer)))                  # the first claim of the batch is missing
        return json.dumps(answer)


def test_an_incomplete_batch_is_asked_again(monkeypatch):
    from ai_workflow.model_manager import model_manager
    picky = Picky()
    monkeypatch.setattr(model_manager, "get_model_for_task", lambda task: picky)
    result = isolation.isolate_fetch(fetched("US6368227"))       # 4 claims: one batch
    assert result["success"] and len(result["claims"]) == 4
    assert picky.tries == 2                                       # the missing claim was asked for again


class Broken:
    key = tag = "broken"
    provider = "ollama"

    def chat(self, *_a, **_k):
        return "not json"


def test_no_rule_fallback_when_the_llm_fails(monkeypatch):
    from ai_workflow.model_manager import model_manager
    monkeypatch.setattr(model_manager, "get_model_for_task", lambda task: Broken())
    result = isolation.isolate_fetch(fetched("US6368227"))
    assert result["success"] is False and "ClaimTypeSelection" in result["error"]   # the first step failed
    assert "claims" not in result                                 # nothing was typed by rules


# -- the MCP tools -------------------------------------------------------------------
def test_create_patent_stores_the_llm_isolation(monkeypatch):
    monkeypatch.setenv("PATENT_GAP_USER_ID", "user1")
    monkeypatch.setattr(tools, "insert_case_alert", lambda *a, **k: "alert-1")
    DB["patents"].delete_one({"_id": "US1234567"})
    data = fetched("US1234567")
    tools._LAST_FETCH["US1234567"] = data
    tools.validate_patent_information(json.dumps(data))
    reply = json.loads(tools.isolate_claims("US1234567"))
    assert reply["success"] and reply["model"] == "fake-model", reply
    created = json.loads(tools.create_patent("US1234567"))
    assert created["success"], created
    case = DB["patents"].find_one({"_id": "US1234567"})
    assert case["claims_labelled_by"] == "llm fake-model" and case["keywords_source"] == "llm fake-model"
    assert all(c["claim_type"] in ALLOWED_CLAIM_TYPES and c["features"] and c["market_language_claim"]
               for c in case["claims"].values())
    assert case["claims"]["0"]["claim_type"] == "independent_claim"   # the model said asserted; no claim was independent
    assert case["keywords"] and case["claim_isolation"]["success"]
    assert "isolation" not in case["fetched_data"]               # the raw fetch is stored unchanged


def test_create_patent_refuses_without_or_after_a_failed_isolation(monkeypatch):
    monkeypatch.setenv("PATENT_GAP_USER_ID", "user1")
    monkeypatch.setattr(tools, "insert_case_alert", lambda *a, **k: "alert-1")
    DB["patents"].delete_one({"_id": "US4683202"})
    data = fetched("US4683202")
    tools._LAST_FETCH["US4683202"] = data
    tools.validate_patent_information(json.dumps(data))
    reply = json.loads(tools.create_patent("US4683202"))
    assert not reply["success"] and "isolate_claims was not called" in reply["message"]
    data["isolation"] = {"success": False, "error": "LLMJsonError: no valid reply"}
    reply = json.loads(tools.create_patent("US4683202"))
    assert not reply["success"] and "claim isolation failed" in reply["message"]
    assert DB["patents"].find_one({"_id": "US4683202"}) is None


def test_isolation_needs_a_successful_validation():
    data = fetched("US20240012345A1")
    data.pop("validation", None)               # the saved example carries a verdict from a real run
    tools._LAST_FETCH["US20240012345A1"] = data                            # fetched, not validated
    reply = json.loads(tools.isolate_claims("US20240012345A1"))
    assert not reply["success"] and "validate_patent_information first" in reply["error"]


# -- the model-driven fetch loop -------------------------------------------------------
def run_fetch(patent_id: str, orchestrator: str, tmp_path, monkeypatch, fail_isolation: bool = False) -> tuple:
    dump = tmp_path / "dump.json"
    monkeypatch.setenv("FAKE_DUMP", str(dump))
    if fail_isolation:
        monkeypatch.setenv("FAKE_ISOLATION_FAILS", "1")
    agent = PatentAgent(fakes.FakeLLM(orchestrator=orchestrator), log=lambda _: None)
    agent.server_module = "tests.fake_fetch_server"
    result = asyncio.run(agent.run(patent_id, "user1"))
    return result, json.loads(dump.read_text())


@pytest.mark.parametrize("orchestrator", ["active", "lazy"])
def test_fetch_loop_fetches_validates_isolates_then_saves(orchestrator, tmp_path, monkeypatch):
    """active: the model calls the three tools itself; lazy: it never calls a tool, so the code does."""
    result, dump = run_fetch("US10130701B2", orchestrator, tmp_path, monkeypatch)     # not in the fake DB yet
    assert result["db_insert"]["success"], result["db_insert"]
    total = result["isolation"]["claims_total"]
    assert result["isolation"]["success"] and total == len(dump["case"]["claims"]) > 0
    assert result["validation"]["valid"] and result["fetch_attempts"] == 1
    case = dump["case"]
    assert case["claims_labelled_by"] == "llm fake-model"
    assert all(c["claim_type"] in ALLOWED_CLAIM_TYPES for c in case["claims"].values())


def test_fetch_fails_when_claim_isolation_fails(tmp_path, monkeypatch):
    result, dump = run_fetch("US10130701B2", "active", tmp_path, monkeypatch, fail_isolation=True)
    assert result["isolation"]["success"] is False
    assert result["db_insert"]["success"] is False and "claim isolation failed" in result["db_insert"]["message"]
    assert dump["case"] is None                                    # nothing stored: the fetch can be retried


# ---------------------------------------------------------------------------
# Claim types are chosen in one call over the whole patent (step 1), then market language and features in
# batches of 4 (step 2). The user's real patent US20240016356A1: 20 claims, independent claims 1, 10, 19.
ROBOT_FETCH = Path(__file__).resolve().parent / "data" / "US20240016356A1.json"


class TypeMistakeLLM(fakes.FakeLLM):
    """The first claim-type answer labels a dependent claim independent_claim (what llama3.2-3b did)."""

    def __init__(self):
        super().__init__()
        self.type_prompts = []

    def chat(self, messages, format=None, options=None, **kwargs):
        title = (format or {}).get("title", "") if isinstance(format, dict) else ""
        if title == "ClaimTypeSelection":
            self.calls.append(title)
            self.type_prompts.append(messages[-1]["content"])
            answer = self._types(messages[0]["content"])
            if len(self.type_prompts) == 1:
                answer["claim_2"] = "independent_claim"                           # claim 2 depends on claim 1
            return json.dumps(answer)
        return super().chat(messages, format=format, options=options, **kwargs)


def test_claim_types_are_chosen_over_the_whole_patent_and_checked():
    from src.analysis.llm_tasks import isolate_claims
    from src.structures.patent_case import claims_and_text

    claims, title, abstract = claims_and_text(json.loads(ROBOT_FETCH.read_text()))
    assert len(claims) == 20
    llm = TypeMistakeLLM()
    labels = isolate_claims(llm, claims, title, abstract)
    # one type call, asked again once because claim 2 depends on claim 1; then 5 batches of at most 4 claims
    assert llm.calls.count("ClaimTypeSelection") == 2
    assert "cannot be independent_claim" in llm.type_prompts[1]
    assert llm.calls.count("IsolatedClaimBatch") == 5
    assert sorted(labels) == list(range(1, 21))
    assert sorted(n for n, v in labels.items() if v["claim_type"] == "independent_claim") == [10, 19]
    assert labels[2]["claim_type"] != "independent_claim"           # the corrected answer is the one kept
    assert all(v["features"] and v["market_language_claim"] for v in labels.values())


def test_old_patent_with_one_unnumbered_claim():
    """US1070683A (1913): Google Patents has no claims section; the single claim follows "I claim:" in the
    description and is not numbered. It becomes claim 1, and the description start stands in for the abstract."""
    from src.analysis.llm_tasks import isolate_claims
    from src.structures.patent_case import build_case_document, validate_case_document

    data = json.loads((Path(__file__).resolve().parent / "data" / "US1070683A.json").read_text())
    claims, title, abstract = claims_and_text(data)
    assert [n for n, _ in claims] == [1]
    assert claims[0][1].startswith("As an article of manufacture, a paper clip")
    assert claims[0][1].endswith("between said opposing arms.")          # signature and OCR leftovers cut off
    assert title == "Paper-clip." and "spring clip for temporarily holding papers" in abstract
    assert validate_case_document(build_case_document("US1070683A", data, "user1"))["valid"]
    labels = isolate_claims(fakes.FakeLLM(), claims, title, abstract)
    assert list(labels) == [1] and labels[1]["features"]


def test_old_patent_claims_are_read_only_after_the_claims_marker():
    """Old scanned patents: no claims section, and the description has numbers such as "Fig. 7" or "rib 2."
    The claims start at "what I claim as new ... is:"; before it nothing is a claim (an umbrella patent once
    gave description text as claims 1 and 2)."""
    from src.analysis.claims import split_claims

    text = ("Patent Description (claims section not found; search for claims):\nDescription\nUMBRELLA. Fig. 6 is "
            "a view of claim 1. Fig. 7 is an inverted perspective view. the rib 2. For fastening the rib 8 to the "
            "leg, as pointed out in the appended claims. Having thus described my invention, what I claim as new "
            "and desire to secure by Letters Patent is: 1. An umbrella comprising a canopy in unfolded position, "
            "a plurality of V-shaped ribs. 2. An umbrella comprising a canopy normally completely severed from "
            "its center to its margin. In testimony whereof I affix my signature. JOHN DOE.")
    claims = split_claims(text)
    assert [n for n, _ in claims] == [1, 2]
    assert claims[0][1].startswith("An umbrella comprising a canopy in unfolded position")
    assert claims[1][1].endswith("to its margin.")
    assert split_claims("Patent Description (claims section not found):\nFig. 1. A view. Fig. 2. Another.") == []


def test_features_must_come_from_the_claim_and_cover_it():
    from src.analysis.schemas import claim_batch_schema

    claim = ("An umbrella comprising a canopy normally completely severed from its center to its margin, means for "
             "securing the canopy edges together when the canopy is in unfolded position, a plurality of V-shaped "
             "ribs secured to the underside of the canopy, and a rod carrying near its top a disk adapted to "
             "overlie the angles of the ribs.")
    schema = claim_batch_schema([3])
    few = schema.model_validate({"claim_3": {"market_language_claim": "x",
                                             "features": ["severed canopy", "unfolded position"]}})
    assert "only part of the claim" in few.verify({3: claim})[1]
    invented = schema.model_validate({"claim_3": {"market_language_claim": "x",
                                                  "features": ["a solar panel charges the battery"]}})
    assert "not taken from the claim" in invented.verify({3: claim})[1]
    full = schema.model_validate({"claim_3": {"market_language_claim": "x", "features": [
        "a canopy normally completely severed from its center to its margin",
        "means for securing the canopy edges together when the canopy is in unfolded position",
        "a plurality of V-shaped ribs secured to the underside of the canopy",
        "a rod carrying near its top a disk adapted to overlie the angles of the ribs"]}})
    assert full.verify({3: claim}) == (True, "")


def test_umbrella_1923_claims_start_at_claims_colon_and_survive_a_lost_number():
    """US1457679A: the claims follow "Claims:" and the scan lost claim number 2 ("1. ... 3. ..."). Gemini found
    the same six claims."""
    data = json.loads((Path(__file__).resolve().parent / "data" / "US1457679A.json").read_text())
    claims, title, _abstract = claims_and_text(data)
    assert title == "Umbrella"
    assert [n for n, _ in claims] == [1, 3, 4, 5, 6, 7]
    assert claims[0][1].endswith("held in properly spaced radial position.")
    assert claims[-1][1].endswith("the upper part or the structure.")
    labels = isolation_labels(claims, title)
    assert sorted(labels) == [1, 3, 4, 5, 6, 7]


def isolation_labels(claims, title):
    from src.analysis.llm_tasks import isolate_claims
    return isolate_claims(fakes.FakeLLM(), claims, title, "")


def test_feature_check_tolerates_scanning_errors():
    """US1457679A claim 5 was scanned as "hold them In ra ial position": the feature "radial position" is
    taken from the claim and must pass (the 3B model's correct answer was rejected three times)."""
    from src.analysis.schemas import claim_batch_schema

    data = json.loads((Path(__file__).resolve().parent / "data" / "US1457679A.json").read_text())
    claims = dict(claims_and_text(data)[0])
    answer = claim_batch_schema([5]).model_validate({"claim_5": {"market_language_claim": "x", "features": [
        "V-shaped ribs", "radial position", "rod with upper and lower detachable section"]}})
    assert answer.verify({5: claims[5]}) == (True, "")


class SameTypeLLM(fakes.FakeLLM):
    """Answers independent_claim for every claim, `times` times; then like the normal fake."""

    def __init__(self, times: int):
        super().__init__()
        self.times, self.type_prompts = times, []

    def chat(self, messages, format=None, options=None, **kwargs):
        if isinstance(format, dict) and format.get("title") == "ClaimTypeSelection":
            prompt = messages[-1]["content"]
            self.type_prompts.append(prompt)
            answer = self._types(prompt)
            if len(self.type_prompts) <= self.times:
                answer = {k: "independent_claim" for k in answer}
            return json.dumps(answer)
        return super().chat(messages, format=format, options=options, **kwargs)


def _umbrella():
    data = json.loads((Path(__file__).resolve().parent / "data" / "US1457679A.json").read_text())
    return claims_and_text(data)


def test_standalone_claims_have_no_label_and_full_text_is_sent():
    from src.analysis.llm_tasks import choose_claim_types

    claims, title, abstract = _umbrella()
    llm = SameTypeLLM(times=0)
    choose_claim_types(llm, claims, title, abstract)
    prompt = llm.type_prompts[0]
    assert "(independent)" not in prompt
    assert "for further securing the rod to the canopy." in prompt        # the end of claim 3 (614 characters)
    robot, _, _ = claims_and_text(json.loads(ROBOT_FETCH.read_text()))
    llm = SameTypeLLM(times=0)
    choose_claim_types(llm, robot, "Robotic cleaner", "")
    assert "2. (depends on claim 1) The robotic cleaner of claim 1" in llm.type_prompts[0]
    assert "(independent)" not in llm.type_prompts[0]


def test_all_the_same_type_is_asked_once_more_and_never_fails():
    from src.analysis.llm_tasks import choose_claim_types

    claims, title, abstract = _umbrella()
    llm = SameTypeLLM(times=1)                            # first answer: all independent
    types = choose_claim_types(llm, claims, title, abstract)
    assert len(llm.type_prompts) == 2 and "play different roles" in llm.type_prompts[1]
    assert len(set(types.values())) > 1                   # the second answer is used
    llm = SameTypeLLM(times=5)                            # stays all independent
    types = choose_claim_types(llm, claims, title, abstract)
    assert len(llm.type_prompts) == 2                     # asked once more only
    assert set(types.values()) == {"independent_claim"}   # kept: no failure


def test_local_models_get_a_large_context_window(monkeypatch):
    from ai_workflow.model_loader import LoadedModel

    model = LoadedModel(key="llama3.2-3b", tag="llama3.2:3b", mode="gpu", client=None)
    assert model._options()["num_ctx"] == 8192
    monkeypatch.setenv("OLLAMA_NUM_CTX", "16384")
    assert model._options()["num_ctx"] == 16384


class FewFeaturesLLM(fakes.FakeLLM):
    """Always lists only two short features for each claim (what llama3.2-3b did for umbrella claim 3)."""

    def __init__(self):
        super().__init__()
        self.batch_replies = 0

    def chat(self, messages, format=None, options=None, **kwargs):
        if isinstance(format, dict) and format.get("title") == "IsolatedClaimBatch":
            self.batch_replies += 1
            answer = json.loads(super().chat(messages, format=format, options=options, **kwargs))
            for claim in answer.values():
                claim["features"] = ["canopy", "V-shaped ribs"]
            return json.dumps(answer)
        return super().chat(messages, format=format, options=options, **kwargs)


def test_too_few_features_is_asked_again_twice_then_kept():
    from src.analysis.llm_tasks import isolate_claims

    claims, title, abstract = _umbrella()
    claim3 = [c for c in claims if c[0] == 3]
    llm = FewFeaturesLLM()
    labels = isolate_claims(llm, claim3, title, abstract)
    assert llm.batch_replies == 3                        # 2 strict replies sent back, the 3rd kept
    assert labels[3]["features"] == ["canopy", "V-shaped ribs"]