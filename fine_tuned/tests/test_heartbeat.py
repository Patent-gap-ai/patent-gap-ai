"""Offline tests for the analysis heartbeat and the start-up recovery of interrupted runs (controller.py).

Run from the project root:  python -m pytest tests/test_heartbeat.py -q
Uses the in-memory MongoDB from tests/fakes.py; no network, model or real database.
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from tests import fakes  # noqa: E402

DB, _LLM = fakes.install()
CASES = DB["patents"]


def _put(case_id: str, **fields) -> None:
    CASES.replace_one({"_id": case_id}, {"_id": case_id, **fields}, upsert=True)


def test_analysis_running_follows_the_heartbeat():
    import controller as c

    now = datetime.now()
    old = now - timedelta(seconds=c.STALE_AFTER_SECONDS + 60)
    assert c.analysis_running({"_id": "A", "analysis_status": "running", "analysis_heartbeat_at": now})
    assert not c.analysis_running({"_id": "B", "analysis_status": "running", "analysis_heartbeat_at": old,
                                   "analysis_started_at": now})          # the heartbeat wins over the start time
    assert c.analysis_running({"_id": "C", "analysis_status": "running", "analysis_started_at": now})  # older code
    assert not c.analysis_running({"_id": "D", "analysis_status": "running"})       # no sign of life at all
    assert not c.analysis_running({"_id": "E", "analysis_status": "completed", "analysis_heartbeat_at": now})
    c._RUNNING.add("F")
    try:
        assert c.analysis_running({"_id": "F", "analysis_status": "completed"})     # a thread here has it
    finally:
        c._RUNNING.discard("F")


def test_recovery_only_touches_dead_runs():
    import controller as c

    now = datetime.now()
    old = now - timedelta(seconds=c.STALE_AFTER_SECONDS + 60)
    _put("HB-LIVE", analysis_status="running", analysis_started_at=old, analysis_heartbeat_at=now)
    _put("HB-DEAD", analysis_status="running", analysis_started_at=old, analysis_heartbeat_at=old)
    _put("HB-LEGACY-OLD", analysis_status="running", analysis_started_at=old)
    _put("HB-LEGACY-NEW", analysis_status="running", analysis_started_at=now)
    _put("HB-NO-TIME", analysis_status="running")
    _put("HB-DONE", analysis_status="completed", analysis_heartbeat_at=old)

    changed = c.recover_interrupted_analyses()

    assert sorted(changed) == ["HB-DEAD", "HB-LEGACY-OLD", "HB-NO-TIME"]
    status = {d["_id"]: d["analysis_status"] for d in CASES.find({"_id": {"$regex": "^HB-"}})}
    assert status == {"HB-LIVE": "running", "HB-DEAD": "error", "HB-LEGACY-OLD": "error",
                      "HB-LEGACY-NEW": "running", "HB-NO-TIME": "error", "HB-DONE": "completed"}
    dead = CASES.find_one({"_id": "HB-DEAD"})
    assert dead["analysis_error"] == c.INTERRUPTED_MESSAGE and dead["analysis_interrupted_at"]
    assert c.recover_interrupted_analyses() == []          # running it again (another worker) changes nothing


def test_run_sends_heartbeats_and_stops_them(monkeypatch):
    import controller as c
    from ai_workflow import similarity_agent
    from app import app

    case_id = "HB-RUN"
    _put(case_id, analysis_status="not_started")
    monkeypatch.setattr(c, "HEARTBEAT_SECONDS", 0.05)
    beats = []
    real_update = c.update_case

    def counting_update(cid, fields):
        if "analysis_heartbeat_at" in fields and "analysis_status" not in fields:
            beats.append(fields["analysis_heartbeat_at"])
        return real_update(cid, fields)
    monkeypatch.setattr(c, "update_case", counting_update)

    class SlowAgent:
        async def run(self, *_args):
            await asyncio.sleep(0.4)                      # long enough for several heartbeats
            return {"status": "SUCCESS"}
    monkeypatch.setattr(similarity_agent, "build_similarity_agent", lambda log=print: SlowAgent())
    monkeypatch.setattr(c, "_prepare_claims", lambda *_a: None)   # this bare test case has no claims

    c._RUNNING.add(case_id)
    result = c.run_similarity_analysis(app, case_id, fakes.USER_ID, {})
    assert result["status"] == "SUCCESS" and case_id not in c._RUNNING
    case = CASES.find_one({"_id": case_id})
    assert case["analysis_status"] == "completed" and isinstance(case["analysis_heartbeat_at"], datetime)
    assert len(beats) >= 3, beats                         # the helper thread kept the run alive

    count = len(beats)
    time.sleep(0.25)                                      # the run is over: no more heartbeats
    assert len(beats) == count
    (ROOT / "output" / f"{case_id}_similarity.json").unlink(missing_ok=True)


def test_a_run_whose_process_ended_is_reported_as_error():
    """Ctrl+C on app.py: the case stays "running" in MongoDB. case-status must report it as an error at once
    (not after the 3-minute heartbeat limit), so the demo page stops its spinner and shows why."""
    import os
    from datetime import datetime as dt
    import controller as c

    base = {"_id": "US7777777B2", "analysis_status": "running", "analysis_heartbeat_at": dt.now()}
    dead = c.release_dead_analysis({**base, "analysis_pid": 999999999})
    assert dead["analysis_status"] == "error" and dead["analysis_error"] == c.INTERRUPTED_MESSAGE
    mine = c.release_dead_analysis({**base, "analysis_pid": os.getpid()})       # this process, no thread
    assert mine["analysis_status"] == "error"
    c._RUNNING.add("US7777777B2")
    try:
        alive = c.release_dead_analysis({**base, "analysis_pid": os.getpid()})
        assert alive["analysis_status"] == "running"
    finally:
        c._RUNNING.discard("US7777777B2")
