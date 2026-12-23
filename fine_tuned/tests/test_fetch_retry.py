"""Fetch by id: a failed fetch must leave a retry possible, and a real case must never be overwritten.
Offline: in-memory MongoDB, and the AI fetch run (main.parent_patent_info_fetching) is replaced."""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from tests import fakes  # noqa: E402

DB, _ = fakes.install()

import controller as c  # noqa: E402
from app import app  # noqa: E402
from src.dbControllers.caseControllers import get_case, insert_case  # noqa: E402

PATENT = "US7777777B2"
USER = "user1"


def fake_fetch_failure(app_, patent_id, user_id):
    # what the agent returns when every source failed: create_patent refused to insert
    return {"db_insert": {"success": False, "message": f"Case {patent_id} was not created: validation failed",
                          "alert_id": "a1"}}


def fake_fetch_success(app_, patent_id, user_id):
    # what the create_patent MCP tool does on success: insert the case through insert_case
    outcome = insert_case({"_id": patent_id, "created_by": user_id, "fetch_status": "fetched",
                           "fetched_data": {"sources": {"google_patents": {"sections": {}}}}})
    return {"db_insert": {**outcome, "alert_id": "a2"}}


def _post(user=USER):
    return app.test_client().post("/api/fetch-patent-by-id", headers={"X-User-ID": user},
                                  json={"patentId": PATENT.lower()})


def _wait_for_fetch_threads():
    for thread in threading.enumerate():
        if thread.name.startswith(PATENT):
            thread.join(timeout=10)


def test_failed_fetch_can_be_retried_and_success_replaces_the_placeholder(monkeypatch):
    c.USERS.setdefault(USER, {"_id": USER, "email": "a@b.com", "full_name": "T",
                              "fetching_patents": [], "error_patents": []})
    monkeypatch.setattr(c.chromaDb, "index_case", lambda case_id: "skipped in test")
    DB["patents"].delete_one({"_id": PATENT})

    # 1) the first fetch fails: a placeholder with fetch_status "error" is stored
    monkeypatch.setattr(c, "parent_patent_info_fetching", fake_fetch_failure)
    assert _post().status_code == 200
    _wait_for_fetch_threads()
    placeholder = get_case(PATENT)
    assert placeholder["fetch_status"] == "error" and "validation failed" in placeholder["fetch_error"]
    assert PATENT in c.USERS[USER]["error_patents"] and PATENT not in c.USERS[USER]["fetching_patents"]

    # 2) a retry is allowed (this used to answer 409 "Patent already exists")
    monkeypatch.setattr(c, "parent_patent_info_fetching", fake_fetch_success)
    response = _post()
    assert response.status_code == 200, response.get_json()
    assert "Retrying" in response.get_json()["message"]
    _wait_for_fetch_threads()
    case = get_case(PATENT)
    assert case["fetch_status"] == "fetched" and "fetch_error" not in case      # placeholder replaced
    assert PATENT not in c.USERS[USER]["error_patents"]

    # 3) now the patent really exists: a new fetch is refused
    assert _post().status_code == 409

    # 4) a later failure record can never overwrite the real case
    assert insert_case({"_id": PATENT, "created_by": USER, "fetch_status": "error", "fetch_error": "x"})["success"] is False
    assert get_case(PATENT)["fetch_status"] == "fetched"


def test_same_patent_cannot_be_fetched_twice_at_once(monkeypatch):
    c.USERS.setdefault(USER, {"_id": USER, "email": "a@b.com", "full_name": "T",
                              "fetching_patents": [], "error_patents": []})
    DB["patents"].delete_one({"_id": PATENT})
    release = threading.Event()

    def slow_fetch(app_, patent_id, user_id):
        release.wait(timeout=10)
        return fake_fetch_failure(app_, patent_id, user_id)

    monkeypatch.setattr(c, "parent_patent_info_fetching", slow_fetch)
    try:
        assert _post().status_code == 200
        second = _post()
        assert second.status_code == 409 and "already being fetched" in second.get_json()["message"]
    finally:
        release.set()
        _wait_for_fetch_threads()
    assert PATENT not in c.USERS[USER]["fetching_patents"]
