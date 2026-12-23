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