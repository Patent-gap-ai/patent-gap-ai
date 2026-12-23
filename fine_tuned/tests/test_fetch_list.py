"""A fetch whose process ended must not block new fetches ("Patent is already being fetched").
Run from the project root:  python -m pytest tests/test_fetch_list.py -q"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from tests import fakes  # noqa: E402

DB, _LLM = fakes.install(seed=False)

import controller as c  # noqa: E402


def _user():
    c.USERS["listuser"] = {"_id": "listuser", "email": "l@x.com", "full_name": "L",
                           "fetching_patents": [], "error_patents": []}
    return c.USERS["listuser"]


def test_entries_of_ended_processes_are_released():
    user = _user()
    user["fetching_patents"] += ["US1111111A", "US2222222A"]      # left by stopped runs (old: no process info)
    user["fetching_info"] = {"US2222222A": {"pid": 999999999, "started_at": "2026-12-08T07:58:00"}}
    assert c.is_fetching("US1111111A") is False and c.is_fetching("US2222222A") is False
    assert user["fetching_patents"] == [] and user["fetching_info"] == {}


def test_a_running_fetch_still_blocks_a_second_one():
    user = _user()
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait, name="US3333333A-listuser", daemon=True)
    thread.start()
    c._mark_fetching(user, "US3333333A")
    try:
        assert c.is_fetching("US3333333A") is True                 # this process, thread alive
    finally:
        stop.set()
        thread.join()
    assert c.is_fetching("US3333333A") is False                    # the thread ended: released


def test_stale_entries_are_released_when_the_module_loads():
    user = _user()
    user["fetching_patents"] = ["US4444444A"]
    user["fetching_info"] = {"US4444444A": {"pid": 999999999, "started_at": "2026-12-08T07:58:00"}}
    assert "US4444444A" in c.release_stale_fetches()
    assert user["fetching_patents"] == []
