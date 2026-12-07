import asyncio
import copy
import json
import time
import uuid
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
from memory.tasks import record_event   # every task leaves an entry in memory (Reshma)
from memory.analysis_bridge import save_case_analysis   # analysis results -> memory (Reshma)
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


def is_fetching(patent_id: str) -> bool:
    patent_id = patent_id.strip().upper()
    with _LOCK:
        return any(patent_id in u.get("fetching_patents", []) for u in USERS.values())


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
            user["fetching_patents"].append(patent_id)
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
        if error is None:   # the case is in Mongo: build its search index (never allowed to break the fetch)
            try:
                print(f"[memory] {patent_id}: {chromaDb.index_case(patent_id)}", flush=True)
            except Exception as e:  # noqa: BLE001 - reindex_missing() can retry later
                print(f"[memory] {patent_id}: indexing skipped ({type(e).__name__}: {e})", flush=True)
        record_event(patent_id, "fetch", "error" if error else "success", error or db.get("message", ""), user_id)
        with _LOCK:
            user = USERS.get(user_id)
            if user and error is not None and patent_id not in user["error_patents"]:
                user["error_patents"].append(patent_id)
            if user and error is None and patent_id in user["error_patents"]:
                user["error_patents"].remove(patent_id)          # a retry succeeded
            if user and patent_id in user["fetching_patents"]:
                user["fetching_patents"].remove(patent_id)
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
            user["fetching_patents"].append(patent_id)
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
            if user is not None and patent_id in user["fetching_patents"]:
                user["fetching_patents"].remove(patent_id)
                save()
        return False, str(e)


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


def analysis_running(case: dict) -> bool:
    """True if an analysis for this case is running now (a status left by a dead process does not count)."""
    case_id = str(case.get("_id") or "").upper()
    if case_id in _RUNNING:
        return True
    if case.get("analysis_status") != "running":
        return False
    last = _last_sign_of_life(case)
    return isinstance(last, dt) and (dt.now() - last).total_seconds() < STALE_AFTER_SECONDS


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


def run_similarity_analysis(app, case_id: str, user_id: str, overrides: dict | None = None):
    """Worker that runs inside the thread: the similarity agent searches, compares and saves; this
    function only records the outcome. The thread is released when it returns."""
    from ai_workflow.similarity_agent import build_similarity_agent

    case_id = case_id.strip().upper()
    started = time.time()
    result: dict = {}
    stop_heartbeat = threading.Event()
    try:
        # Inside the try: if this write fails (e.g. MongoDB unreachable), the finally block still
        # runs and releases the case from _RUNNING, so the case is not blocked until a restart.
        now = dt.now()
        update_case(case_id, {"analysis_status": "running", "analysis_started_at": now,
                              "analysis_heartbeat_at": now, "analysis_error": "",
                              "analysis_started_by": user_id})
        threading.Thread(target=_heartbeat, args=(case_id, stop_heartbeat),
                         name=f"heartbeat-{case_id}", daemon=True).start()
        with app.app_context():
            agent = build_similarity_agent(log=lambda m: print(f"[similarity] {case_id}{m}", flush=True))
            result = asyncio.run(agent.run(case_id, user_id, overrides or {}))
        ok = result.get("status") == "SUCCESS"
        if ok:   # remember what the analysis found (never raises)
            print(f"[memory] {case_id}: {save_case_analysis(case_id)}", flush=True)
        record_event(case_id, "similarity analysis", "success" if ok else "error",
                     "" if ok else result.get("error", "analysis failed"))
        update_case(case_id, {
            "analysis_status": "completed" if ok else "error",
            "analysis_error": "" if ok else result.get("error", "analysis failed"),
            "analysis_time_taken": f"{time.time() - started:.1f}s",
            # tool-server tasks (claim_extraction, claim_comparison, ...) + this process's orchestrator
            "analysis_models": {**(result.get("models") or {}), **model_manager_status()},
        })
    except Exception as e:  # noqa: BLE001 - recorded on the case, never lost
        result = {"status": "FAILURE", "error": f"{type(e).__name__}: {e}"}

        record_event(case_id, "similarity analysis", "error", result["error"])
        

        print(f"[similarity] {case_id} -> ERROR: {result['error']}", flush=True)
        try:   # the database may be the thing that failed: never let this write hide the error
            update_case(case_id, {"analysis_status": "error", "analysis_error": result["error"],
                                  "analysis_time_taken": f"{time.time() - started:.1f}s"})
        except Exception as db_error:  # noqa: BLE001
            print(f"[similarity] {case_id}: could not save the error status: {db_error}", flush=True)
    finally:
        stop_heartbeat.set()                   # the run is over: stop proving it is alive
        _RUNNING.discard(case_id)
        try:   # keep the full run (including the tool trace) for debugging, like main.py does for fetches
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