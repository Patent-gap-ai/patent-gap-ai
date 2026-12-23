"""Fetch by id stores a case with Backend's fields, and validation refuses incomplete cases.
Uses the real fetch results in output/ and results/; in-memory MongoDB; no network."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from tests import fakes  # noqa: E402

DB, _ = fakes.install()

from src.mcp_tools import cases as tools  # noqa: E402
from src.structures.patent_case import (  # noqa: E402
    build_case_document,
    parse_google_metadata,
    rebuild_stored_cases,
    validate_case_document,
)

# Every field Backend puts on a fetched case (LiveSearchResults + controller.fetchById + USPTO path).
BACKEND_FIELDS = {"_id", "title", "status", "description", "currentStatusCode", "currentStatusDate", "filingDate",
                  "documents", "document_urls", "keywords", "claims", "attorneys", "inventors", "applicant",
                  "current_assignee", "other_ids", "source", "current_status", "created_by", "created_date",
                  "references", "infringements", "infringement_details", "mailingAddresses", "claim_features",
                  "search_limitations"}
SINGLE_CLAIM_FIELDS = {"documented_claim", "market_language_claim", "claim_type", "features"}


def fetched(patent_id: str) -> dict:
    return fakes._fetched(patent_id)


def test_google_metadata_is_read_in_order():
    meta = parse_google_metadata("US14/281,676\n2013-09-03\n2014-05-19\nPortable eye tracking device\n"
                                 "Active\n2034-12-25\nUS9710058B2\n(\nen\n)")
    assert meta == {"application_number": "US14/281,676", "priority_date": "2013-09-03",
                    "filing_date": "2014-05-19", "title": "Portable eye tracking device", "status": "Active",
                    "expiration_date": "2034-12-25", "publication_number": "US9710058B2"}


def isolated(data: dict) -> dict:
    """The fetch plus Backend's claim isolation by the (fake) LLM, as the isolate_claims tool adds it."""
    from src.analysis.isolation import isolate_fetch
    result = isolate_fetch(data)
    assert result["success"], result
    return {**data, "isolation": result}


def test_case_has_backend_fields_and_values():
    doc = build_case_document("US9710058B2", isolated(fetched("US9710058B2")), "user1")
    assert BACKEND_FIELDS <= set(doc), BACKEND_FIELDS - set(doc)
    assert doc["_id"] == "US9710058B2" and doc["title"] == "Portable eye tracking device"
    assert doc["filingDate"] == "2014-05-19" and doc["status"] == "Active" and doc["current_status"] == "Granted"
    assert doc["source"] == "google_patents" and doc["country"] == "US" and doc["created_by"] == "user1"
    assert len(doc["claims"]) == 19 and set(doc["claims"]) == {str(i) for i in range(19)}   # Backend keys
    first = doc["claims"]["0"]
    assert SINGLE_CLAIM_FIELDS <= set(first) and first["claim_type"] == "asserted_claim" and first["features"]
    assert first["documented_claim"].startswith("A portable eye tracker device comprising")
    assert {"title": "Application Number", "value": ["US14/281,676"]} in doc["other_ids"]
    assert doc["document_urls"] == ["https://patents.google.com/patent/US9710058B2/en"]
    assert doc["description"].startswith("A portable eye tracker device is disclosed")
    assert validate_case_document(doc, require_isolation=True)["valid"]
    assert doc["claims_labelled_by"] == "llm fake-model" and doc["keywords"]


def test_without_isolation_claims_have_no_type_and_cannot_be_stored():
    doc = build_case_document("US9710058B2", fetched("US9710058B2"), "user1")
    assert all(c["claim_type"] is None for c in doc["claims"].values()) and doc["keywords"] == []
    assert validate_case_document(doc)["valid"]                              # fine for validating a fetch
    check = validate_case_document(doc, require_isolation=True)              # not for storing a case
    assert not check["valid"] and "keywords" in check["missing_fields"]


def test_people_come_from_page_meta_and_uspto_wins():
    data = json.loads(json.dumps(fetched("US9710058B2")))
    data["sources"]["google_patents"]["page_meta"] = {"inventors": ["Jonas Andersson"], "assignees": ["Tobii AB"],
                                                      "pdf_url": "https://example/US9710058.pdf"}
    doc = build_case_document("US9710058B2", data, "u")
    assert doc["inventors"] == ["Jonas Andersson"] and doc["current_assignee"] == ["Tobii AB"]
    assert doc["applicant"] == "Tobii AB" and "https://example/US9710058.pdf" in doc["document_urls"]
    assert validate_case_document(doc)["warnings"] == []
    data["sources"]["uspto"] = {"title": "PORTABLE EYE TRACKING DEVICE", "filing_date": "2014-05-19",
                                "inventors": ["Andersson, Jonas"], "applicant": "Tobii AB", "status": "Patented Case",
                                "currentStatusCode": 150, "attorneys": [], "documents": [],
                                "other_ids": [{"title": "Patent Number", "value": ["9710058"]}]}
    doc = build_case_document("US9710058B2", data, "u")
    assert doc["title"] == "PORTABLE EYE TRACKING DEVICE" and doc["source"] == "uspto"
    assert doc["status"] == "Patented Case" and doc["currentStatusCode"] == 150
    assert doc["inventors"] == ["Andersson, Jonas"] and len(doc["claims"]) == 19     # claims still from Google
    assert doc["sources_used"] == ["uspto", "google_patents"]


@pytest.mark.parametrize("patent_id", ["US1234567", "US20230350060A1", "US20240012345A1", "US20240016356A1",
                                       "US4683202", "US6368227", "US9710058B2", "US10130701B2"])
def test_every_example_fetch_gives_a_valid_case(patent_id):
    doc = build_case_document(patent_id, fetched(patent_id), "user1")
    check = validate_case_document(doc)
    assert check["valid"], check
    assert doc["title"] and doc["filingDate"] and doc["claims"]


def test_validation_tool_refuses_a_fetch_without_title_or_claims():
    # sources "answered" but with nothing usable: the old check passed this, the new one must not
    weak = {"patent_id": "US5555555B1", "fetched_at": "t", "source_errors": {},
            "sources": {"uspto": None, "free_patents_online": None,
                        "google_patents": {"metadata_content": "Metadata:\n2020-01-01", "claims_content": "",
                                           "sections": {"metadata": "2020-01-01"}}}}
    result = json.loads(tools.validate_patent_information(json.dumps(weak)))
    assert result["valid"] is False and result["status"] == "FAILURE"
    assert set(result["missing_fields"]) >= {"title", "claims"}
    assert any("title could not be found" in e for e in result["errors"])

    good = {**fetched("US9710058B2"), "fetched_at": "t2"}
    result = json.loads(tools.validate_patent_information(json.dumps(good)))
    assert result["valid"] is True and result["case_summary"]["claims"] == 19
    assert "Portable eye tracking device" in result["message"]


def test_create_patent_stores_the_backend_shaped_case(monkeypatch):
    monkeypatch.setenv("PATENT_GAP_USER_ID", "user1")
    monkeypatch.setattr(tools, "insert_case_alert", lambda *a, **k: "alert-1")
    DB["patents"].delete_one({"_id": "US4683202"})
    data = {**fetched("US4683202"), "fetched_at": "t3"}
    tools._LAST_FETCH["US4683202"] = data
    tools.validate_patent_information(json.dumps(data))           # attaches the verdict to the fetch
    assert json.loads(tools.isolate_claims("US4683202"))["success"]   # Backend's claim isolation (LLM)
    reply = json.loads(tools.create_patent("US4683202"))
    assert reply["success"], reply
    stored = DB["patents"].find_one({"_id": "US4683202"})
    assert BACKEND_FIELDS <= set(stored)
    assert stored["title"] == "Process for amplifying nucleic acid sequences" and stored["filingDate"] == "1985-10-25"
    assert stored["fetch_status"] == "fetched" and stored["fetched_data"]["patent_id"] == "US4683202"
    assert stored["validation"]["valid"] is True and stored["claims_labelled_by"] == "llm fake-model"


def test_rebuild_adds_fields_to_cases_stored_the_old_way():
    DB["patents"].delete_one({"_id": "US6368227"})
    DB["patents"].insert_one({"_id": "US6368227", "created_by": "user1", "fetch_status": "fetched",
                              "created_date": "2026-11-30", "fetched_data": fetched("US6368227")})
    dry = {r["case_id"]: r for r in rebuild_stored_cases(write=False)}
    assert dry["US6368227"]["valid"] and "title" not in DB["patents"].find_one({"_id": "US6368227"})
    rebuild_stored_cases(write=True)
    case = DB["patents"].find_one({"_id": "US6368227"})
    assert case["title"] == "Method of swinging on a swing" and len(case["claims"]) == 4
    assert case["created_date"] == "2026-11-30"                     # original values are kept


def test_relabel_gives_old_rule_labelled_cases_the_llm_isolation():
    """Cases stored before the claim isolation (labelled by rules) get Backend's isolation with --relabel."""
    DB["patents"].delete_one({"_id": "US20230350060A1"})
    old = build_case_document("US20230350060A1", fetched("US20230350060A1"), "user1")
    old.update(claims_labelled_by="rules", keywords=["old", "rule", "words"], keywords_source="rules",
               fetched_data=fetched("US20230350060A1"), infringements=[{"case_id": "X1"}])
    DB["patents"].insert_one(old)
    rebuild_stored_cases(write=True)                                   # no --relabel: labels are kept
    assert DB["patents"].find_one({"_id": "US20230350060A1"})["keywords"] == ["old", "rule", "words"]
    rows = {r["case_id"]: r for r in rebuild_stored_cases(write=True, relabel=True)}
    assert rows["US20230350060A1"]["relabelled"] and rows["US20230350060A1"]["valid"]
    case = DB["patents"].find_one({"_id": "US20230350060A1"})
    assert case["claims_labelled_by"] == "llm fake-model" and case["keywords"] != ["old", "rule", "words"]
    assert all(c["claim_type"] for c in case["claims"].values())
    assert case["infringements"] == [{"case_id": "X1"}]                  # analysis results are kept
