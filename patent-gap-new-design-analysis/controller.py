import asyncio
import copy
import json
import time
import uuid
import os
import threading
from datetime import datetime as dt
from pathlib import Path

from main import parent_patent_info_fetching   # Jinsy's function
from memory.mongoDb import connect_to_database, getAllData, insertOrUpdateDataById
from src.envController import getUserDatabaseName
from src.dbControllers.caseControllers import (case_exists, get_case, insert_case, is_failed_fetch,
                                               mark_interrupted_analyses, update_case)
from src.dbControllers.alertControllers import insert_case_alert
from memory import chromaDb   # vector search index (Reshma)
_LOCK = threading.RLock()

# Users are kept in memory here and saved to the MongoDB users collection by save().
# Patents and alerts are NOT kept in memory: the MCP tool inserts them from its own process, so Flask
# always reads them from the database layer (src/dbControllers).
USERS = {"user1": {"_id": "user1", "email": "a@b.com", "full_name": "Test User",
                   "fetching_patents": [], "error_patents": []}}


def _users_collection() -> str:
    # USERS_DATABASE_NAME_<DEV|PROD|TEST> in .env; falls back to "users" if it is not set.
    return getUserDatabaseName() or "users"


def save():
    """Save the users to MongoDB (one upsert per user). Patents and alerts are written by dbControllers."""
    with _LOCK:
        db = connect_to_database()
        for user in copy.deepcopy(list(USERS.values())):
            insertOrUpdateDataById(db, _users_collection(), user)


# Load saved users AFTER USERS exists
USERS.update({u["_id"]: u for u in getAllData(connect_to_database(), _users_collection())})


def user_exists(user_id: str) -> bool:
    return user_id in USERS


def patent_exists(patent_id: str) -> bool:
    """True if a usable case exists. A placeholder left by a failed fetch does not count, so the
    patent can be fetched again."""
    case = get_case(patent_id)
    return case is not None and not is_failed_fetch(case)


def _mark_fetching(user: dict, patent_id: str) -> None:
    """Put the patent on the user's fetching list, with the process that runs the fetch."""
    if patent_id not in user["fetching_patents"]:
        user["fetching_patents"].append(patent_id)
    user.setdefault("fetching_info", {})[patent_id] = {"pid": os.getpid(), "started_at": dt.now().isoformat()}


def _unmark_fetching(user: dict, patent_id: str) -> None:
    if patent_id in user.get("fetching_patents", []):
        user["fetching_patents"].remove(patent_id)
    (user.get("fetching_info") or {}).pop(patent_id, None)


def _fetch_alive(user_id: str, patent_id: str, info: dict | None) -> bool:
    """Is the fetch on the list really still running? A fetch runs in a thread of one process; when that
    process ended (Ctrl+C, the 10-minute limit of test_controller.py, a crash, a restart), the patent stayed
    on the list and every new fetch answered "already being fetched". Those entries are stale."""
    if not info or not info.get("pid"):
        return False                         # listed before this check existed: no running fetch to protect
    if info["pid"] == os.getpid():
        return any(t.name == f"{patent_id}-{user_id}" and t.is_alive() for t in threading.enumerate())
    try:
        import psutil
        return psutil.pid_exists(int(info["pid"]))
    except Exception:  # noqa: BLE001 - cannot tell: keep the entry
        return True


def is_fetching(patent_id: str) -> bool:
    """True while a fetch of the patent is really running. Stale entries are removed on the way."""
    patent_id = patent_id.strip().upper()
    with _LOCK:
        running, changed = False, False
        for user_id, user in USERS.items():
            if patent_id not in user.get("fetching_patents", []):
                continue
            if _fetch_alive(user_id, patent_id, (user.get("fetching_info") or {}).get(patent_id)):
                running = True
            else:
                print(f"[fetch] {patent_id}: the earlier fetch is no longer running; released", flush=True)
                _unmark_fetching(user, patent_id)
                changed = True
        if changed:
            save()
        return running


def release_stale_fetches() -> list[str]:
    """Release every listed fetch whose process has ended. Runs once when this module is loaded (app.py,
    test_controller.py, run_analysis.py), so old entries do not stay on the list until someone fetches
    that patent again."""
    released = []
    with _LOCK:
        for user_id, user in USERS.items():
            for patent_id in list(user.get("fetching_patents", [])):
                if not _fetch_alive(user_id, patent_id, (user.get("fetching_info") or {}).get(patent_id)):
                    _unmark_fetching(user, patent_id)
                    released.append(patent_id)
        if released:
            save()
    return released


try:
    _released = release_stale_fetches()
    if _released:
        print(f"[fetch] released fetches that were no longer running: {', '.join(_released)}", flush=True)
except Exception as _e:  # noqa: BLE001 - never stop the app from starting
    print(f"[fetch] could not check the fetching list: {_e}", flush=True)


def get_patent(patent_id: str):
    return get_case(patent_id)


# ---------------- Create user ----------------
def create_user(data: dict) -> dict:
    email = (data.get("email") or "").strip().lower()
    if any(u["email"] == email for u in USERS.values()):
        return {"success": False, "message": "Email already in use"}
    user_id = f"user_{uuid.uuid4().hex[:6]}"
    USERS[user_id] = {
        "_id": user_id,
        "email": email,
        "full_name": data["full_name"],
        "role": data.get("role", "attorney"),
        "created_date": dt.now().strftime("%Y-%m-%d"),
        "fetching_patents": [],
        "error_patents": [],
    }
    save()
    return {"success": True, "message": "User created successfully", "user_id": user_id}


# ---------------- Create patent (manual, from the /api/create-patent route) ----------------
def create_patent(data: dict, user_id: str) -> dict:
    patent_id = str(data.get("_id") or f"local_{uuid.uuid4().hex[:8]}").strip().upper()
    result = insert_case({**data, "_id": patent_id, "created_by": user_id})
    if not result["success"]:
        return {"success": False, "message": "Patent already exists"}
    return {"success": True, "message": "Patent created successfully", "case_id": patent_id}


# ---------------- Fetch by ID (runs inside the thread) ----------------
def console_status(patent_id: str, error, message: str = "") -> None:
    """Print one clear line so the person watching the server console sees the outcome."""
    when = dt.now().strftime("%H:%M:%S")
    if error is None:
        print(f"[{when}] [create-patent] {patent_id} -> CREATED: {message or 'Case created successfully'}",
              flush=True)
    else:
        reason = " ".join(str(error).split())[:300]            # one line, not too long
        print(f"[{when}] [create-patent] {patent_id} -> NOT CREATED: {reason}", flush=True)


def fetch_patent_by_id(app, patent_id: str, user_id: str):
    """Worker that runs inside the thread.

    The AI run fetches the patent, and the create_patent MCP tool inserts the case into the database and
    inserts an alert with the result. This function only tracks progress for the user. The thread is
    released when this function returns, and the `finally` block guarantees that happens with the
    "fetching" flag cleared, whatever went wrong.
    """
    patent_id = patent_id.strip().upper()

    # mark as fetching (start_fetch_thread normally did this already; kept for direct calls)
    with _LOCK:
        user = USERS.get(user_id)
        if user and patent_id not in user["fetching_patents"]:
            _mark_fetching(user, patent_id)
            save()

    db, error = {}, None
    try:
        result = parent_patent_info_fetching(app, patent_id, user_id)
        db = result.get("db_insert") or {}
        if not db.get("success"):
            error = db.get("message") or "The case was not created"
    except Exception as e:  # noqa: BLE001 - recorded below, never lost
        error = f"{type(e).__name__}: {e}"
    finally:
        console_status(patent_id, error, db.get("message", ""))

        # The tool normally records the alert. If it could not (the run crashed before the tool was called,
        # or the tool's alert insert failed), record it here so no attempt goes without an alert.
        if not db.get("alert_id"):
            try:
                insert_case_alert(patent_id, user_id, error is None,
                                  error or db.get("message", ""), "")
            except Exception as e:  # noqa: BLE001
                print(f"ERROR: could not save the alert for {patent_id}: {e}", flush=True)

        if error is not None:
            # Keep a record of the failure. insert_case never replaces a real case; it only replaces an
            # older failure placeholder (so the newest error message is the one stored).
            # The route treats this placeholder as "not fetched", so the user can retry.
            try:
                insert_case({"_id": patent_id, "created_by": user_id,
                             "fetch_status": "error", "fetch_error": error})
            except Exception as e:  # noqa: BLE001
                print(f"ERROR: could not record the failure for {patent_id}: {e}", flush=True)
        try:   # Backend audit log: one patent_fetch entry per attempt (never breaks the fetch)
            from src.dbControllers.auditControllers import audit_safe
            audit_safe(user_id=user_id, case_id=patent_id, kind="patent_fetch",
                       text=f"fetch {'succeeded' if error is None else 'failed'}",
                       payload={"error": error or "", "message": db.get("message", "")},
                       status="completed" if error is None else "failed", source="fetch_by_id")
        except Exception as e:  # noqa: BLE001
            print(f"[audit] {patent_id}: skipped ({e})", flush=True)
        if error is None:   # the case is in Mongo: build its search index (never allowed to break the fetch)
            try:
                print(f"[memory] {patent_id}: {chromaDb.index_case(patent_id)}", flush=True)
            except Exception as e:  # noqa: BLE001 - reindex_missing() can retry later
                print(f"[memory] {patent_id}: indexing skipped ({type(e).__name__}: {e})", flush=True)
        with _LOCK:
            user = USERS.get(user_id)
            if user and error is not None and patent_id not in user["error_patents"]:
                user["error_patents"].append(patent_id)
            if user and error is None and patent_id in user["error_patents"]:
                user["error_patents"].remove(patent_id)          # a retry succeeded
            if user:
                _unmark_fetching(user, patent_id)
            save()
        # leaving this function ends the thread: it is released


def start_fetch_thread(app, patent_id: str, user_id: str):
    """Create and start the async thread. Returns (ok, error).

    The patent is marked as fetching here, under the lock, before the thread starts, so two quick
    requests for the same patent cannot both start a fetch."""
    patent_id = patent_id.strip().upper()
    with _LOCK:
        if is_fetching(patent_id):
            return False, "Patent is already being fetched"
        user = USERS.get(user_id)
        if user is not None:
            _mark_fetching(user, patent_id)
            save()
    try:
        thread = threading.Thread(
            target=fetch_patent_by_id,
            name=f"{patent_id}-{user_id}",
            args=(app, patent_id, user_id),
            daemon=True,
        )
        thread.start()
        return True, None
    except Exception as e:
        with _LOCK:
            user = USERS.get(user_id)
            if user is not None:
                _unmark_fetching(user, patent_id)
                save()
        return False, str(e)

# =====================================================================
# ADDED: update/delete user, get/update/delete patent, alerts, report, bulk fetch
# =====================================================================
_PROTECTED_CASE_FIELDS = {
    "_id", "created_by", "created_date", "fetch_status", "fetch_error",
    "analysis_status", "analysis_error", "analysis_warning", "analysis_pid",
    "analysis_started_at", "analysis_started_by", "analysis_heartbeat_at",
    "analysis_time_taken", "analysis_models", "infringements",
}
_USER_EDITABLE_FIELDS = ("full_name", "email", "role")
_REINDEX_FIELDS = {"title", "description", "abstract", "claims", "keywords"}
MAX_BULK_FETCH = 20


def can_access_case(case: dict, user_id: str) -> bool:
    """Same rule as the similarity-analysis route."""
    allowed = {case.get("created_by"), case.get("owner"), case.get("assigned_to"),
               *(case.get("assigned_editors") or [])}
    return user_id in allowed


def _alerts_collection() -> str:
    try:
        from src.envController import getAlertDatabaseName
        return getAlertDatabaseName() or "alerts"
    except Exception:  # noqa: BLE001
        return "alerts"


def _busy(case: dict, patent_id: str) -> bool:
    return analysis_running(case) or is_fetching(patent_id)


# ---------------- Update user ----------------
def update_user(user_id: str, data: dict) -> dict:
    with _LOCK:
        user = USERS.get(user_id)
        if user is None:
            return {"success": False, "message": "User not found", "status": 404}
        if "email" in data:
            email = str(data["email"] or "").strip().lower()
            if not email:
                return {"success": False, "message": "Email cannot be empty", "status": 400}
            if any(u["email"] == email and uid != user_id for uid, u in USERS.items()):
                return {"success": False, "message": "Email already in use", "status": 400}
            data = {**data, "email": email}
        changed = {k: data[k] for k in _USER_EDITABLE_FIELDS if k in data}
        if not changed:
            return {"success": False, "message": "No updatable fields provided", "status": 400}
        user.update(changed)
        user["updated_date"] = dt.now().strftime("%Y-%m-%d")
        save()
        return {"success": True, "message": "User updated successfully", "user_id": user_id}


# ---------------- Purge one case everywhere ----------------
def _purge_case(patent_id: str) -> None:
    """Remove a case from Mongo, its alerts, the Chroma index and the saved findings.
    Every step after the Mongo delete is best-effort and never blocks the delete."""
    from src.dbControllers.caseControllers import _collection
    db = connect_to_database()
    db[_collection()].delete_one({"_id": patent_id})
    try:
        db[_alerts_collection()].delete_many({"$or": [{"case_id": patent_id}, {"patent_id": patent_id}]})
    except Exception as e:  # noqa: BLE001
        print(f"[delete] {patent_id}: alerts not removed ({e})", flush=True)
    try:
        for name in ("delete_case", "remove_case", "unindex_case"):
            if hasattr(chromaDb, name):
                getattr(chromaDb, name)(patent_id)
                break
    except Exception as e:  # noqa: BLE001
        print(f"[delete] {patent_id}: not removed from the index ({e})", flush=True)
    try:
        from memory import analysis_bridge
        for name in ("delete_findings", "remove_findings"):
            if hasattr(analysis_bridge, name):
                getattr(analysis_bridge, name)(patent_id)
                break
    except Exception as e:  # noqa: BLE001
        print(f"[delete] {patent_id}: findings not removed ({e})", flush=True)
    with _LOCK:
        for u in USERS.values():
            if patent_id in u.get("error_patents", []):
                u["error_patents"].remove(patent_id)
        save()


# ---------------- Delete user ----------------
def delete_user(user_id: str, delete_patents: bool = False) -> dict:
    """Blocked while the user has fetches running. If the user still owns patents, the delete is refused
    unless delete_patents is True, in which case those patents are deleted too (none is deleted if any of
    them is busy)."""
    from src.dbControllers.caseControllers import _collection
    with _LOCK:
        user = USERS.get(user_id)
        if user is None:
            return {"success": False, "message": "User not found", "status": 404}
        if user.get("fetching_patents"):
            return {"success": False, "status": 409,
                    "message": "User has patent fetches in progress; try again when they finish"}
    db = connect_to_database()
    owned = list(db[_collection()].find({"created_by": user_id}))
    if owned and not delete_patents:
        return {"success": False, "status": 409,
                "message": f"User still owns {len(owned)} patent(s). Send deletePatents=true to delete them too."}
    busy = [str(o["_id"]) for o in owned if _busy(o, str(o["_id"]).upper())]
    if busy:
        return {"success": False, "status": 409,
                "message": f"Patents being fetched or analysed: {', '.join(busy)}"}
    for o in owned:
        _purge_case(str(o["_id"]))
    with _LOCK:
        USERS.pop(user_id, None)
        db[_users_collection()].delete_one({"_id": user_id})   # save() only upserts, so remove it here
    return {"success": True, "message": "User deleted successfully", "user_id": user_id,
            "patents_deleted": len(owned)}


# ---------------- Get patent by id ----------------
def get_patent_for_user(patent_id: str, user_id: str) -> dict:
    case = get_case(patent_id.strip().upper())
    if case is None:
        return {"success": False, "message": "Patent not found", "status": 404}
    if not can_access_case(case, user_id):
        return {"success": False, "message": "Permission denied", "status": 403}
    return {"success": True, "case": case}


# ---------------- Update patent ----------------
def update_patent(patent_id: str, data: dict, user_id: str) -> dict:
    patent_id = patent_id.strip().upper()
    case = get_case(patent_id)
    if case is None:
        return {"success": False, "message": "Patent not found", "status": 404}
    if not can_access_case(case, user_id):
        return {"success": False, "message": "Permission denied", "status": 403}
    if _busy(case, patent_id):
        return {"success": False, "status": 409,
                "message": "Patent is being fetched or analysed; try again when it finishes"}
    changes = {k: v for k, v in data.items() if k not in _PROTECTED_CASE_FIELDS}
    if not changes:
        return {"success": False, "message": "No updatable fields provided", "status": 400}
    changes["last_updated"] = dt.now()
    update_case(patent_id, changes)
    if _REINDEX_FIELDS & set(changes):   # keep the search index in step with the edit
        try:
            print(f"[memory] {patent_id}: {chromaDb.index_case(patent_id)}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[memory] {patent_id}: re-index skipped ({type(e).__name__}: {e})", flush=True)
    return {"success": True, "message": "Patent updated successfully", "case_id": patent_id,
            "updated_fields": [k for k in changes if k != "last_updated"]}


# ---------------- Delete patent ----------------
def delete_patent(patent_id: str, user_id: str) -> dict:
    patent_id = patent_id.strip().upper()
    case = get_case(patent_id)
    if case is None:
        return {"success": False, "message": "Patent not found", "status": 404}
    if not can_access_case(case, user_id):
        return {"success": False, "message": "Permission denied", "status": 403}
    if _busy(case, patent_id):
        return {"success": False, "status": 409,
                "message": "Patent is being fetched or analysed; try again when it finishes"}
    _purge_case(patent_id)
    return {"success": True, "message": "Patent deleted successfully", "case_id": patent_id}


# ---------------- Get alerts ----------------
def get_alerts_for_user(user_id: str, patent_id: str = "") -> list:
    """Field names are matched loosely because insert_case_alert's schema isn't visible to me."""
    query = {"$or": [{"user_id": user_id}, {"created_by": user_id},
                     {"triggered_by": user_id}, {"alert_users": user_id}]}
    if patent_id:
        query = {"$and": [query, {"$or": [{"case_id": patent_id}, {"patent_id": patent_id}]}]}
    rows = list(connect_to_database()[_alerts_collection()].find(query))
    for r in rows:
        r["_id"] = str(r["_id"])
    rows.sort(key=lambda r: str(r.get("created_at") or r.get("triggered_at") or ""), reverse=True)
    return rows


# ---------------- Generate report ----------------
def generate_report(patent_id: str, user_id: str) -> dict:
    patent_id = patent_id.strip().upper()
    case = get_case(patent_id)
    if case is None:
        return {"success": False, "message": "Patent not found", "status": 404}
    if not can_access_case(case, user_id):
        return {"success": False, "message": "Permission denied", "status": 403}
    if case.get("analysis_status") != "completed":
        return {"success": False, "status": 409,
                "message": "Run the similarity analysis first; no completed analysis to report on"}
    claims = case.get("claims") if isinstance(case.get("claims"), dict) else {}
    claim_types: dict = {}
    for cl in claims.values():
        if isinstance(cl, dict):
            t = cl.get("claim_type") or "unlabelled"
            claim_types[t] = claim_types.get(t, 0) + 1
    found = [i for i in case.get("infringements") or [] if isinstance(i, dict)]
    labels: dict = {}
    for i in found:
        if i.get("match_label"):
            labels[i["match_label"]] = labels.get(i["match_label"], 0) + 1
    scored = sorted((i for i in found if isinstance(i.get("best_similarity_score"), (int, float))),
                    key=lambda i: i["best_similarity_score"], reverse=True)
    return {"success": True, "report": {
        "case_id": patent_id,
        "title": case.get("title", ""),
        "generated_at": dt.now().isoformat(),
        "owner": case.get("current_assignee", ""),
        "filing_date": case.get("filingDate", ""),
        "claims": {"total": len(claims), "by_type": claim_types},
        "matches": {"total": len(found), "by_label": labels,
                    "best_score": scored[0]["best_similarity_score"] if scored else None,
                    "top_matches": scored[:10]},
        "analysis": {"status": case.get("analysis_status"),
                     "time_taken": case.get("analysis_time_taken", ""),
                     "warning": case.get("analysis_warning", ""),
                     "models": case.get("analysis_models", {})},
    }}

# =====================================================================
# ADDED: Upload File tab + Batch Upload tab
# =====================================================================
import io
import re

# ---- Upload File (single PDF) ----
UPLOAD_MAX_BYTES = 50 * 1024 * 1024
UPLOAD_DIR = Path("uploads") / "patent_files"
# Name of Jinsy's function in main.py that processes an uploaded PDF. Called as
# fn(app, patent_id, user_id, pdf_path) inside the thread. CHANGE THIS to the real name.
JINSY_FILE_FUNCTION = "parent_patent_file_processing"


def _split_list(text) -> list:
    if isinstance(text, list):
        return [str(t).strip() for t in text if str(t).strip()]
    return [p.strip() for p in re.split(r"[;,|]", text or "") if p.strip()]


def _process_uploaded_patent(app, patent_id: str, user_id: str, pdf_path: str) -> None:
    error, message = None, "Uploaded patent processed"
    try:
        import main as _main
        fn = getattr(_main, JINSY_FILE_FUNCTION, None)
        if fn is None:
            message = f"Saved. No function '{JINSY_FILE_FUNCTION}' in main.py, so nothing was processed."
            update_case(patent_id, {"processing_warning": message, "last_updated": dt.now()})
        else:
            result = fn(app, patent_id, user_id, pdf_path)
            if isinstance(result, dict):
                db = result.get("db_insert") or result
                if db.get("success") is False:
                    error = db.get("message") or "Processing failed"
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"
    finally:
        print(f"[upload] {patent_id} -> {'OK' if error is None else 'FAILED: ' + error}", flush=True)
        try:
            insert_case_alert(patent_id, user_id, error is None, error or message, "")
        except Exception as e:  # noqa: BLE001
            print(f"ERROR: could not save the alert for {patent_id}: {e}", flush=True)
        if error is not None:
            try:   # same marker the fetch uses, so the upload can be retried
                update_case(patent_id, {"fetch_status": "error", "fetch_error": error,
                                        "processing_error": error, "last_updated": dt.now()})
            except Exception as e:  # noqa: BLE001
                print(f"ERROR: could not record the failure for {patent_id}: {e}", flush=True)
        else:
            try:
                update_case(patent_id, {"fetch_status": "fetched", "last_updated": dt.now()})
                print(f"[memory] {patent_id}: {chromaDb.index_case(patent_id)}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[memory] {patent_id}: indexing skipped ({e})", flush=True)
        with _LOCK:
            user = USERS.get(user_id)
            if user:
                _unmark_fetching(user, patent_id)
                save()


def upload_patent_file(app, user_id: str, filename: str, raw: bytes,
                       project_name: str, patent_id: str, keywords) -> dict:
    project_name = (project_name or "").strip()
    raw_id = (patent_id or "").strip()
    if not project_name:
        return {"success": False, "status": 400, "message": "Project name is required"}
    if not raw_id:
        return {"success": False, "status": 400, "message": "Patent ID is required"}
    if not raw:
        return {"success": False, "status": 400, "message": "No file uploaded"}
    if len(raw) > UPLOAD_MAX_BYTES:
        return {"success": False, "status": 400, "message": "File is larger than 50 MB"}
    if not (filename or "").lower().endswith(".pdf") or not raw.lstrip()[:5] == b"%PDF-":
        return {"success": False, "status": 400, "message": "Only PDF files are allowed"}

    bare = re.sub(r"^LOCAL_", "", raw_id.upper())
    if not re.fullmatch(r"[A-Z0-9_-]{1,60}", bare):
        return {"success": False, "status": 400,
                "message": "Patent ID may only contain letters, digits, '-' and '_'"}
    pid = f"LOCAL_{bare}"

    if patent_exists(pid):
        return {"success": False, "status": 409, "message": "Patent already exists"}
    if is_fetching(pid):
        return {"success": False, "status": 409, "message": "Patent is already being processed"}
    retry = get_case(pid) is not None        # only a failed placeholder can be left here

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = UPLOAD_DIR / f"{pid}.pdf"
    pdf_path.write_bytes(raw)

    inserted = insert_case({"_id": pid, "created_by": user_id, "title": project_name,
                            "keywords": _split_list(keywords), "source": "local_upload",
                            "file_name": filename, "file_path": str(pdf_path),
                            "file_size": len(raw), "created_date": dt.now().strftime("%Y-%m-%d")})
    if not inserted.get("success"):
        return {"success": False, "status": 409, "message": "Patent already exists"}

    with _LOCK:
        user = USERS.get(user_id)
        if user is not None:
            _mark_fetching(user, pid)
            save()
    try:
        threading.Thread(target=_process_uploaded_patent, name=f"{pid}-{user_id}",
                         args=(app, pid, user_id, str(pdf_path)), daemon=True).start()
    except Exception as e:  # noqa: BLE001
        with _LOCK:
            user = USERS.get(user_id)
            if user is not None:
                _unmark_fetching(user, pid)
                save()
        print(f"ERROR: upload thread start failed: {e}", flush=True)
        return {"success": False, "status": 500, "message": "Some internal error occured. Please try again"}
    return {"success": True, "case_id": pid,
            "message": (f"Retrying the upload of patent {pid}" if retry
                        else f"Patent {pid} uploaded, processing has begun")}


# ---- Batch Upload (CSV / Excel): every patent_id goes through start_fetch_thread -> Jinsy ----
BULK_MAX_FILES = 50
BULK_MAX_TOTAL_BYTES = 100 * 1024 * 1024
BULK_MAX_ROWS = 500
BULK_PARALLEL = 3
_BATCHES: dict = {}
_ID_ALIASES = {"patentid", "patent_number", "patentnumber", "patent_no"}


def _cell(v) -> str:
    s = str(v if v is not None else "").strip()
    return "" if s.lower() in ("nan", "none", "null", "undefined") else s


def parse_batch_file(filename: str, raw: bytes):
    import pandas as pd
    name = (filename or "").lower()
    try:
        if name.endswith(".csv"):
            try:
                df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, encoding="utf-8-sig")
            except UnicodeDecodeError:
                df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, encoding="latin-1")
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(raw), dtype=str)
        else:
            return [], "Unsupported file type (use CSV, XLSX or XLS)"
    except Exception as e:  # noqa: BLE001
        return [], f"Could not read the file: {e}"
    cols = [re.sub(r"\s+", "_", str(x).strip().lower()) for x in df.columns]
    df.columns = ["patent_id" if x in _ID_ALIASES else x for x in cols]
    missing = [x for x in ("patent_id", "title") if x not in df.columns]
    if missing:
        return [], f"Missing required column(s): {', '.join(missing)}"
    rows = []
    for n, rec in enumerate(df.to_dict("records"), start=2):
        if not any(_cell(v) for v in rec.values()):
            continue
        rows.append({**{k: _cell(v) for k, v in rec.items()}, "row": n})
    return rows, None


def _apply_csv_metadata(patent_id: str, meta: dict) -> None:
    """Fill ONLY fields the fetch left empty. Fetched data is never overwritten."""
    case = get_case(patent_id) or {}
    fill = {}
    for col, field in (("title", "title"), ("description", "description"),
                       ("filing_date", "filingDate"), ("status", "current_status")):
        if meta.get(col) and not case.get(field):
            fill[field] = meta[col]
    if meta.get("keywords") and not case.get("keywords"):
        fill["keywords"] = _split_list(meta["keywords"])
    if meta.get("inventors") and not case.get("inventors"):
        fill["inventors"] = _split_list(meta["inventors"])
    if fill:
        fill["last_updated"] = dt.now()
        update_case(patent_id, fill)
        if {"title", "description", "keywords"} & set(fill):
            try:
                chromaDb.index_case(patent_id)
            except Exception as e:  # noqa: BLE001
                print(f"[memory] {patent_id}: re-index skipped ({e})", flush=True)


def _bulk_settle(batch: dict, item: dict) -> bool:
    pid = item["patent_id"]
    if is_fetching(pid):
        return False
    if patent_exists(pid):
        item["status"], item["message"] = "fetched", "Patent fetched"
        try:
            _apply_csv_metadata(pid, batch["meta"].get(pid, {}))
        except Exception as e:  # noqa: BLE001
            item["message"] += f" (details from the file not applied: {e})"
    else:
        item["status"] = "failed"
        item["message"] = (get_case(pid) or {}).get("fetch_error") or "Fetch failed"
    return True


def _bulk_worker(app, batch_id: str, user_id: str) -> None:
    batch = _BATCHES[batch_id]
    queued = [i for i in batch["items"] if i["status"] == "queued"]
    active: list = []
    try:
        for item in queued:
            while True:
                active = [a for a in active if not _bulk_settle(batch, a)]
                if len(active) < BULK_PARALLEL:
                    break
                time.sleep(2)
            pid = item["patent_id"]
            if patent_exists(pid):
                item["status"], item["message"] = "skipped", "Patent already exists"
                continue
            if is_fetching(pid):
                item["status"], item["message"] = "skipped", "Patent is already being fetched"
                continue
            started, err = start_fetch_thread(app, pid, user_id)     # -> Jinsy's parent_patent_info_fetching
            if started:
                item["status"] = "started"
                item["message"] = "Retrying the fetch" if item.get("retry") else "Fetching has begun"
                active.append(item)
            elif err == "Patent is already being fetched":
                item["status"], item["message"] = "skipped", err
            else:
                print(f"ERROR: thread start failed: {err}", flush=True)
                item["status"], item["message"] = "failed", "Some internal error occured. Please try again"
        while active:
            active = [a for a in active if not _bulk_settle(batch, a)]
            if active:
                time.sleep(2)
    except Exception as e:  # noqa: BLE001
        batch["error"] = f"{type(e).__name__}: {e}"
        for i in batch["items"]:
            if i["status"] == "queued":
                i["status"], i["message"] = "failed", batch["error"]
    finally:
        batch["done"] = True


def start_bulk_upload(app, files: list, user_id: str) -> dict:
    if not files:
        return {"success": False, "status": 400, "message": "No files uploaded"}
    if len(files) > BULK_MAX_FILES:
        return {"success": False, "status": 400, "message": f"At most {BULK_MAX_FILES} files per upload"}
    if sum(len(raw) for _, raw in files) > BULK_MAX_TOTAL_BYTES:
        return {"success": False, "status": 400, "message": "Files are larger than 100 MB in total"}
    parsed, reports = [], []
    for filename, raw in files:
        rows, error = parse_batch_file(filename, raw)
        reports.append({"file": filename, "rows": len(rows), "error": error})
        parsed.append((filename, rows))
    if sum(len(r) for _, r in parsed) > BULK_MAX_ROWS:
        return {"success": False, "status": 400, "files": reports,
                "message": f"At most {BULK_MAX_ROWS} patents per upload"}
    items, meta, seen = [], {}, set()
    for filename, rows in parsed:
        for row in rows:
            pid = _cell(row.get("patent_id")).upper()
            item = {"file": filename, "row": row["row"], "patent_id": pid, "status": "queued", "message": ""}
            if not pid:
                item["status"], item["message"] = "invalid", "patent_id is empty"
            elif pid in seen:
                item["status"], item["message"] = "skipped", "Duplicate in this upload"
            elif patent_exists(pid):
                item["status"], item["message"] = "skipped", "Patent already exists"
            elif is_fetching(pid):
                item["status"], item["message"] = "skipped", "Patent is already being fetched"
            else:
                meta[pid] = row
                item["retry"] = get_case(pid) is not None
            if pid:
                seen.add(pid)
            items.append(item)
    batch_id = f"batch_{uuid.uuid4().hex[:8]}"
    queued = sum(1 for i in items if i["status"] == "queued")
    _BATCHES[batch_id] = {"batch_id": batch_id, "user_id": user_id, "created_at": dt.now().isoformat(),
                          "files": reports, "items": items, "meta": meta, "done": queued == 0, "error": ""}
    while len(_BATCHES) > 50:
        _BATCHES.pop(next(iter(_BATCHES)))
    if queued:
        threading.Thread(target=_bulk_worker, args=(app, batch_id, user_id),
                         name=f"bulk-{batch_id}", daemon=True).start()
    return {"success": queued > 0, "status": 200 if queued else 409, "batch_id": batch_id,
            "message": f"{queued} of {len(items)} patents queued", "files": reports, "items": items}


def get_bulk_status(batch_id: str, user_id: str) -> dict:
    batch = _BATCHES.get(batch_id)
    if batch is None:
        return {"success": False, "status": 404, "message": "Batch not found (it is kept in memory only)"}
    if batch["user_id"] != user_id:
        return {"success": False, "status": 403, "message": "Permission denied"}
    summary: dict = {}
    for i in batch["items"]:
        summary[i["status"]] = summary.get(i["status"], 0) + 1
    return {"success": True, "batch_id": batch_id, "done": batch["done"], "error": batch["error"],
            "summary": summary, "files": batch["files"], "items": batch["items"]}


# ---------------- Similarity analysis (POST /api/similarity-analysis-live/<case_id>) ----------------
_RUNNING: set[str] = set()                 # cases with an analysis thread in THIS process

# Heartbeat: while an analysis runs, a helper thread writes analysis_heartbeat_at to the case every
# HEARTBEAT_SECONDS. A "running" case whose last heartbeat is older than STALE_AFTER_SECONDS belongs to a
# process that died (crash, restart, killed worker). This works the same with one or many server processes,
# because it only reads what is stored in MongoDB.
HEARTBEAT_SECONDS = 60
STALE_AFTER_SECONDS = 180                  # 3 missed heartbeats
INTERRUPTED_MESSAGE = "Interrupted: the server process stopped during the analysis. Start it again."


def _last_sign_of_life(case: dict):
    """The newest proof that the run was alive: the heartbeat, or the start time for runs without one."""
    beat = case.get("analysis_heartbeat_at")
    return beat if isinstance(beat, dt) else case.get("analysis_started_at")


def _process_alive(pid) -> bool | None:
    """True / False when we can tell whether the process that started the run is still alive, else None."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if pid == os.getpid():
        return None                       # this process: _RUNNING decides
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:  # noqa: BLE001
        return None


def analysis_running(case: dict) -> bool:
    """True if an analysis for this case is running now (a status left by a dead process does not count)."""
    case_id = str(case.get("_id") or "").upper()
    if case_id in _RUNNING:
        return True
    if case.get("analysis_status") != "running":
        return False
    if case.get("analysis_pid") == os.getpid():
        return False                      # started by this process, but its thread is gone
    if _process_alive(case.get("analysis_pid")) is False:
        return False                      # the process that ran it has ended (Ctrl+C, crash, restart)
    last = _last_sign_of_life(case)
    return isinstance(last, dt) and (dt.now() - last).total_seconds() < STALE_AFTER_SECONDS


def release_dead_analysis(case: dict) -> dict:
    """A case still marked "running" whose run is gone (the server was stopped with Ctrl+C or crashed) is
    marked "error" with INTERRUPTED_MESSAGE, so the client sees what happened instead of waiting forever."""
    if case.get("analysis_status") == "running" and not analysis_running(case):
        update = {"analysis_status": "error", "analysis_error": INTERRUPTED_MESSAGE}
        try:
            update_case(str(case["_id"]).upper(), update)
        except Exception as e:  # noqa: BLE001 - still report it in this answer
            print(f"[similarity] {case.get('_id')}: could not save the interrupted status: {e}", flush=True)
        case = {**case, **update}
    return case


def recover_interrupted_analyses() -> list[str]:
    """Run at server start: mark analyses left "running" by a dead process as "error", so the user sees what
    happened. Safe with several server processes: only runs whose heartbeat stopped are changed."""
    try:
        cutoff = dt.fromtimestamp(time.time() - STALE_AFTER_SECONDS)
        changed = mark_interrupted_analyses(cutoff, INTERRUPTED_MESSAGE)
        if changed:
            print(f"[similarity] marked {len(changed)} interrupted analysis run(s) as error: "
                  f"{', '.join(changed)}", flush=True)
        return changed
    except Exception as e:  # noqa: BLE001 - must never stop the server from starting
        print(f"[similarity] could not check for interrupted analyses: {e}", flush=True)
        return []


def _heartbeat(case_id: str, stop: threading.Event) -> None:
    """Write analysis_heartbeat_at every HEARTBEAT_SECONDS until `stop` is set (the run has ended)."""
    while not stop.wait(HEARTBEAT_SECONDS):
        try:
            update_case(case_id, {"analysis_heartbeat_at": dt.now()})
        except Exception as e:  # noqa: BLE001 - one missed beat is fine; the next one retries
            print(f"[similarity] {case_id}: heartbeat not saved: {e}", flush=True)


def _run_phase(app, case_id: str, user_id: str, category: str, overrides: dict, out: dict) -> None:
    """One analysis phase (patent or product) in its own thread, with its own agent and MCP server."""
    from ai_workflow.similarity_agent import build_similarity_agent
    try:
        with app.app_context():
            agent = build_similarity_agent(log=lambda m: print(f"[similarity] {case_id} {category}{m}", flush=True))
            out[category] = asyncio.run(agent.run(case_id, user_id, category, overrides))
    except Exception as e:  # noqa: BLE001 - recorded in the result, never lost
        out[category] = {"status": "FAILURE", "category": category, "error": f"{type(e).__name__}: {e}"}


def _prepare_claims(case_id: str, overrides: dict) -> str | None:
    """Older cases (claims labelled by rules) get Backend's LLM claim isolation before the analysis.
    Returns an error, or None. No rule fallback: if the isolation fails, the analysis fails."""
    from src.analysis.pipeline import is_isolated
    from src.structures.patent_case import isolate_stored_case

    if overrides.get("claims"):
        return None                      # the request body brings its own claims
    case = get_case(case_id) or {}
    if is_isolated(case):
        return None
    print(f"[similarity] {case_id}: claims were labelled by rules; running the claim isolation first", flush=True)
    done = isolate_stored_case(case_id)
    return None if done.get("success") else f"claim isolation failed: {done.get('error')}"


def run_similarity_analysis(app, case_id: str, user_id: str, overrides: dict | None = None):
    """Worker that runs inside the thread. Like Backend, the patent and the product analysis run in two
    parallel threads (each its own similarity agent and MCP server); this function waits for both and
    records the outcome. The thread is released when it returns."""
    from settings import SIMILARITY

    case_id = case_id.strip().upper()
    overrides = overrides or {}
    started = time.time()
    result: dict = {"case_id": case_id}
    stop_heartbeat = threading.Event()
    try:
        # Inside the try: if this write fails (e.g. MongoDB unreachable), the finally block still
        # runs and releases the case from _RUNNING, so the case is not blocked until a restart.
        now = dt.now()
        update_case(case_id, {"analysis_status": "running", "analysis_started_at": now,
                              "analysis_heartbeat_at": now, "analysis_error": "",
                              "analysis_warning": "",
                              "analysis_started_by": user_id, "analysis_pid": os.getpid(),
                              # Backend resets both times, so the overall status waits for both phases
                              "patent_analysis_time_taken": "", "product_analysis_time_taken": ""})
        threading.Thread(target=_heartbeat, args=(case_id, stop_heartbeat),
                         name=f"heartbeat-{case_id}", daemon=True).start()

        with app.app_context():
            claims_error = _prepare_claims(case_id, overrides)
        if claims_error:
            raise RuntimeError(claims_error)

        categories = ["patent"] + (["product"] if SIMILARITY["run_products"] else [])
        phases: dict = {}
        threads = [threading.Thread(target=_run_phase, name=f"similarity-{case_id}-{c}",
                                    args=(app, case_id, user_id, c, overrides, phases), daemon=True)
                   for c in categories]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        result.update(phases)
        if not SIMILARITY["run_products"]:
            result["product"] = {"skipped": "run_products is False in settings.SIMILARITY"}

        patent = phases.get("patent") or {}
        product = phases.get("product") or {}
        ok = patent.get("status") == "SUCCESS"
        errors = [f"{c}: {phases[c].get('error')}" for c in categories if phases[c].get("status") != "SUCCESS"]
        result["status"] = "SUCCESS" if ok else "FAILURE"
        if errors:
            result["error"] = "; ".join(errors)
        matrix = {"status": "skipped", "error": ""}
        if SIMILARITY["run_products"]:   # Backend: claim feature x product matrix, after the product matches are saved
            from src.analysis import feature_matrix
            matrix = result["feature_matrix"] = feature_matrix.run_for_case(case_id)
        models = {}
        for c in categories:                       # tool-server tasks of each phase, keyed per phase
            for task, choice in (phases[c].get("models") or {}).items():
                models[task if c == "patent" else f"{task} (product)"] = choice
        update_case(case_id, {
            # the patent phase decides: a product phase without web search does not fail the analysis
            "analysis_status": "completed" if ok else "error",
            "analysis_error": result.get("error", ""),
            "analysis_warning": "; ".join([f"{c}: {phases[c]['warning']}" for c in categories
                                           if phases[c].get("warning")]
                                          + ([f"feature matrix: {matrix['error']}"] if matrix["error"] else [])),
            "product_analysis_error": product.get("error", "") if product.get("status") == "FAILURE" else "",
            "analysis_time_taken": f"{time.time() - started:.1f}s",
            "analysis_models": {**model_manager_status(), **models},   # + this process's orchestrator
        })
        if ok:   # keep the matches in vector memory (never allowed to break the analysis)
            try:
                from memory import analysis_bridge
                print(f"[memory] {case_id}: findings {analysis_bridge.save_findings(case_id)}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[memory] {case_id}: saving findings skipped ({type(e).__name__}: {e})", flush=True)
    except Exception as e:  # noqa: BLE001 - recorded on the case, never lost
        result.update(status="FAILURE", error=f"{type(e).__name__}: {e}")
        print(f"[similarity] {case_id} -> ERROR: {result['error']}", flush=True)
        try:   # the database may be the thing that failed: never let this write hide the error
            update_case(case_id, {"analysis_status": "error", "analysis_error": result["error"],
                                  "analysis_time_taken": f"{time.time() - started:.1f}s"})
        except Exception as db_error:  # noqa: BLE001
            print(f"[similarity] {case_id}: could not save the error status: {db_error}", flush=True)
    finally:
        stop_heartbeat.set()                   # the run is over: stop proving it is alive
        _RUNNING.discard(case_id)
        try:   # keep the full run (including the tool traces) for debugging, like main.py does for fetches
            out = Path("output") / f"{case_id}_similarity.json"
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        except OSError as e:
            print(f"[similarity] {case_id}: could not write the run file: {e}", flush=True)
    return result


def model_manager_status() -> dict:
    from ai_workflow.model_manager import model_manager
    return model_manager.get_status().get("task_choices", {})


def start_similarity_thread(app, case_id: str, user_id: str, overrides: dict | None = None):
    """Create and start the analysis thread. Returns (ok, error)."""
    case_id = case_id.strip().upper()
    with _LOCK:
        if case_id in _RUNNING:
            return False, "Analysis already running"
        _RUNNING.add(case_id)
    try:
        thread = threading.Thread(target=run_similarity_analysis, name=f"similarity-{case_id}",
                                  args=(app, case_id, user_id, overrides or {}), daemon=True)
        thread.start()
        return True, None
    except Exception as e:
        _RUNNING.discard(case_id)
        return False, str(e)


# ---------------- Start AI analysis (older route, now runs the same similarity analysis) ----------------
def start_analysis_thread(app, case_id: str, user_id: str = ""):
    case = get_case(case_id) or {}
    return start_similarity_thread(app, case_id, user_id or case.get("created_by", ""), {})

# Server start (python app.py, or each gunicorn worker): clear analyses left "running" by a dead process.
recover_interrupted_analyses()