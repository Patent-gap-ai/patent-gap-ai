"""Append-only AI activity audit log in MongoDB (Backend structures/audit.py + controller._audit_safe).

Same entry fields and kinds as Backend. Written at:
  patent_fetch       a fetch-by-id finished (controller.fetch_patent_by_id)
  analysis_start     the patent / product analysis started (similarity_agent)
  analysis_complete  the patent / product analysis finished
  analysis_failed    the patent / product analysis failed
Writing an entry never raises: logging must not break a fetch or an analysis.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from memory.mongoDb import addDataById, connect_to_database
from src.envController import getAuditDatabaseName

AUDIT_KINDS = frozenset({
    "patent_fetch", "analysis_start", "analysis_complete", "analysis_failed", "clarification", "chat_message",
    "case_update_via_ai", "mcp_action", "manual_relevance", "limitations_classify", "limitations_seed",
})


def add_audit_entry(user_id: str, case_id: str, kind: str, *, text: str = "", payload: Optional[dict] = None,
                    status: str = "", request_id: str = "", source: str = "") -> str | bool:
    """Insert one immutable audit row. Returns the new _id, or False on validation/write failure."""
    try:
        if not isinstance(user_id, str) or not user_id.strip():
            print("LOG: audit entry rejected: user_id is required")
            return False
        if not isinstance(case_id, str) or not case_id.strip():
            print("LOG: audit entry rejected: case_id is required")
            return False
        if kind not in AUDIT_KINDS:
            print(f"LOG: audit entry rejected: kind must be one of: {', '.join(sorted(AUDIT_KINDS))}")
            return False
        entry: dict[str, Any] = {
            "_id": str(uuid.uuid4()), "user_id": user_id.strip(), "case_id": case_id.strip(), "kind": kind,
            "text": text or "", "payload": payload if isinstance(payload, dict) else {}, "status": status or "",
            "request_id": request_id or "", "source": source or "",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        added_id = addDataById(connect_to_database(), getAuditDatabaseName(), entry)
        if not added_id or "DocumentCreationError" in str(added_id):
            print(f"LOG: audit insert failed: {added_id}")
            return False
        return str(added_id)
    except Exception as e:  # noqa: BLE001 - never break the caller
        print(f"LOG: add_audit_entry failed ({type(e).__name__}: {e})")
        return False


def audit_safe(*, user_id: str, case_id: str, kind: str, text: str = "", payload: Optional[dict] = None,
               status: str = "", source: str = "") -> None:
    """Backend controller._audit_safe: best-effort write, skipped without a user or case."""
    try:
        if not user_id or not case_id:
            return
        add_audit_entry(user_id=user_id, case_id=case_id, kind=kind, text=text, payload=payload or {},
                        status=status, source=source)
    except Exception as e:  # noqa: BLE001
        print(f"LOG: audit write skipped ({type(e).__name__}: {e})")
