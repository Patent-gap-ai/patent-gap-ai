"""Automatic memory: every task that touches a case leaves one entry in memory (Mongo + Chroma).

  record_event(case_id, task, status, summary)   write one entry by hand
  @track_task("claim isolation")                 put above any function that takes a case id: it records
                                                 success/error entries by itself

An entry is plain text such as:  "[fetch] success: Case US9710058B2 created successfully"
Agents can later find these with memory_search ("what happened to this case?").
Recording never raises: a memory problem must never break the real task.
"""
from __future__ import annotations

import functools
import inspect

from memory import chromaDb

_CASE_PARAMS = ("case_id", "patent_id")          # parameter names that carry the case id


def record_event(case_id: str, task: str, status: str, summary: str = "", user_id: str = "") -> str | None:
    """Returns the new entry id, or None if it could not be saved. Never raises."""
    try:
        case_id = str(case_id).strip().upper()
        case = chromaDb.get_case(case_id)
        owner = user_id or (case or {}).get("created_by", "")
        if not case or not owner or case.get("created_by") != owner:   # no case, or not this user's case
            return None
        text = f"[{task}] {status}" + (f": {' '.join(str(summary).split())}" if summary else "")
        return chromaDb._write_item(owner, case_id, text[:chromaDb.MAX_NOTE_CHARS], "event", "system")
    except Exception as e:  # noqa: BLE001
        print(f"[memory] could not record {task}/{status} for {case_id}: {type(e).__name__}: {e}", flush=True)
        return None


def _find_case_id(func, args, kwargs) -> str:
    if kwargs:
        for name in _CASE_PARAMS:
            if kwargs.get(name):
                return kwargs[name]
    for name, value in zip(inspect.signature(func).parameters, args):
        if name in _CASE_PARAMS and value:
            return value
    return ""


def track_task(task: str):
    """Decorator. After the function returns, record success. If it raises, record error and re-raise.
    If the function returns a dict with "success": False, that is recorded as an error too."""
    def wrap(func):
        @functools.wraps(func)
        def inner(*args, **kwargs):
            case_id = _find_case_id(func, args, kwargs)
            try:
                result = func(*args, **kwargs)
            except Exception as e:
                if case_id:
                    record_event(case_id, task, "error", f"{type(e).__name__}: {e}")
                raise
            if case_id:
                failed = isinstance(result, dict) and result.get("success") is False
                msg = result.get("message", "") if isinstance(result, dict) else ""
                record_event(case_id, task, "error" if failed else "success", msg)
            return result
        return inner
    return wrap
