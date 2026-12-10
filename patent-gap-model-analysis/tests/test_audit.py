"""Audit log (Backend add_audit_entry): fields, allowed kinds, never raises.
Run from the project root:  python -m pytest tests/test_audit.py -q"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from tests import fakes  # noqa: E402

DB, _LLM = fakes.install(seed=False)


def test_audit_entry_has_backend_fields_and_rejects_bad_input():
    from src.dbControllers.auditControllers import add_audit_entry, audit_safe
    from src.envController import getAuditDatabaseName

    entry_id = add_audit_entry("user1", "US1", "analysis_start", text="patent analysis started",
                               payload={"category": "patent"}, status="started", source="test")
    stored = DB[getAuditDatabaseName()].find_one({"_id": entry_id})
    assert set(stored) == {"_id", "user_id", "case_id", "kind", "text", "payload", "status", "request_id",
                           "source", "created_at"}
    assert stored["payload"] == {"category": "patent"} and stored["created_at"].endswith("+00:00")
    assert add_audit_entry("user1", "US1", "not_a_kind") is False
    assert add_audit_entry("", "US1", "analysis_start") is False
    before = DB[getAuditDatabaseName()].count_documents({})
    audit_safe(user_id="", case_id="US1", kind="analysis_start")          # skipped, no error
    assert DB[getAuditDatabaseName()].count_documents({}) == before
