import os
from flask import Flask, request, jsonify
from flask_cors import CORS

import controller as c

app = Flask(__name__)
CORS(app, origins="*")


def _blank(v) -> bool:
    """True for None / '' / whitespace / 'null' / 'none' / 'undefined'."""
    return v is None or str(v).strip().lower() in ("", "null", "none", "undefined")


def get_user_id():
    """User id from X-User-ID header, else JSON body 'userId'."""
    uid = request.headers.get("X-User-ID")
    if _blank(uid):
        uid = (request.get_json(silent=True) or {}).get("userId")
    return uid


# ---------------- 1. FETCH PATENT BY ID ----------------
@app.route("/api/fetch-patent-by-id", methods=["POST"])
def fetch_patent_by_id():
    data = request.get_json(silent=True) or {}
    user_id = get_user_id()
    patent_id = data.get("patentId")

    if _blank(user_id):
        return jsonify({"success": False, "message": "Invalid User ID"}), 409
    if _blank(patent_id):
        return jsonify({"success": False, "message": "Invalid Patent ID"}), 409
    user_id = str(user_id).strip()
    patent_id = str(patent_id).strip().upper()

    if not c.user_exists(user_id):
        return jsonify({"success": False, "message": "Unauthorized call"}), 401

    # A placeholder left by a failed fetch does not count as existing: the patent can be fetched again.
    if c.patent_exists(patent_id):
        return jsonify({"success": False, "message": "Patent already exists"}), 409
    if c.is_fetching(patent_id):
        return jsonify({"success": False, "message": "Patent is already being fetched"}), 409
    retry = c.get_patent(patent_id) is not None          # only a failed placeholder can be left here

    started, err = c.start_fetch_thread(app, patent_id, user_id)

    if started:
        return jsonify({"success": True,
                        "message": (f"Retrying the fetch of patent {patent_id}" if retry
                                    else f"Fetching patent {patent_id} has begun")}), 200
    if err == "Patent is already being fetched":
        return jsonify({"success": False, "message": err}), 409
    print(f"ERROR: thread start failed: {err}")
    return jsonify({"success": False,
                    "message": "Some internal error occured. Please try again"}), 500


# ---------------- 2. CREATE USER ----------------
@app.route("/api/create-user", methods=["POST"])
def create_user():
    data = request.get_json(silent=True) or {}
    for field, msg in (("email", "Email is required"),
                       ("password", "Password is required"),
                       ("full_name", "Name is required")):
        if _blank(data.get(field)):
            return jsonify({"success": False, "message": msg}), 400
    result = c.create_user(data)
    return jsonify(result), (200 if result["success"] else 400)


# ---------------- 3. CREATE PATENT ----------------
@app.route("/api/create-patent", methods=["POST"])
def create_patent():
    user_id = get_user_id()
    if _blank(user_id):
        return jsonify({"success": False, "message": "User ID is required"}), 400
    if not c.user_exists(str(user_id).strip()):
        return jsonify({"success": False, "message": "Unauthorized call"}), 401
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"success": False, "message": "No data provided"}), 400
    result = c.create_patent(data, str(user_id).strip())
    return jsonify(result), (200 if result["success"] else 400)

# =====================================================================
# ADDED ROUTES: user update/delete, patent get/update/delete, alerts, report
# =====================================================================
def _auth():
    """(user_id, None) when the caller is a known user, else (None, error response)."""
    user_id = get_user_id()
    if _blank(user_id):
        return None, (jsonify({"success": False, "message": "Invalid User ID"}), 409)
    user_id = str(user_id).strip()
    if not c.user_exists(user_id):
        return None, (jsonify({"success": False, "message": "Unauthorized call"}), 401)
    return user_id, None


def _reply(result: dict):
    status = result.pop("status", None)
    return jsonify(result), (200 if result.get("success") else (status or 400))


@app.route("/api/update-user/<target_id>", methods=["POST", "PUT"])
def update_user(target_id):
    user_id, err = _auth()
    if err:
        return err
    if target_id != user_id:
        return jsonify({"success": False, "message": "Permission denied"}), 403
    return _reply(c.update_user(user_id, request.get_json(silent=True) or {}))


@app.route("/api/delete-user/<target_id>", methods=["DELETE", "POST"])
def delete_user(target_id):
    user_id, err = _auth()
    if err:
        return err
    if target_id != user_id:
        return jsonify({"success": False, "message": "Permission denied"}), 403
    body = request.get_json(silent=True) or {}
    flag = request.args.get("deletePatents") or body.get("deletePatents")
    delete_patents = str(flag).strip().lower() in ("1", "true", "yes")
    return _reply(c.delete_user(user_id, delete_patents))


@app.route("/api/patent/<case_id>", methods=["GET"])
def get_patent_by_id(case_id):
    user_id, err = _auth()
    if err:
        return err
    return _reply(c.get_patent_for_user(case_id, user_id))


@app.route("/api/update-patent/<case_id>", methods=["POST", "PUT"])
def update_patent(case_id):
    user_id, err = _auth()
    if err:
        return err
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"success": False, "message": "No data provided"}), 400
    return _reply(c.update_patent(case_id, data, user_id))


@app.route("/api/delete-patent/<case_id>", methods=["DELETE", "POST"])
def delete_patent(case_id):
    user_id, err = _auth()
    if err:
        return err
    return _reply(c.delete_patent(case_id, user_id))


@app.route("/api/alerts", methods=["GET"])
def get_alerts():
    user_id, err = _auth()
    if err:
        return err
    patent_id = (request.args.get("patentId") or "").strip().upper()
    try:
        return jsonify({"success": True, "alerts": c.get_alerts_for_user(user_id, patent_id)}), 200
    except Exception as e:  # noqa: BLE001
        return jsonify({"success": False, "message": f"Error getting alerts: {e}"}), 500


@app.route("/api/generate-report/<case_id>", methods=["GET", "POST"])
def generate_report(case_id):
    user_id, err = _auth()
    if err:
        return err
    return _reply(c.generate_report(case_id, user_id))


# =====================================================================
# ADDED ROUTES: Upload File tab + Batch Upload tab
# =====================================================================
@app.route("/api/upload-patent-file", methods=["POST"])
def upload_patent_file():
    user_id, err = _auth()
    if err:
        return err
    f = request.files.get("file")
    raw = f.read() if f and f.filename else b""
    return _reply(c.upload_patent_file(
        app, user_id, f.filename if f else "", raw,
        request.form.get("projectName"), request.form.get("patentId"), request.form.get("keywords")))


@app.route("/api/bulk-upload-patents", methods=["POST"])
def bulk_upload_patents():
    user_id, err = _auth()
    if err:
        return err
    files = []
    for key in request.files:
        for f in request.files.getlist(key):
            if f and f.filename:
                files.append((f.filename, f.read()))
    return _reply(c.start_bulk_upload(app, files, user_id))


@app.route("/api/bulk-upload-status/<batch_id>", methods=["GET"])
def bulk_upload_status(batch_id):
    user_id, err = _auth()
    if err:
        return err
    return _reply(c.get_bulk_status(batch_id, user_id))


# ---------------- 4. START AI ANALYSIS (same work as 5; kept for existing callers) ----------------
@app.route("/api/start-ai-analysis/<case_id>", methods=["POST"])
def start_ai_analysis(case_id):
    return similarity_analysis_live(case_id)


# ---------------- 5. LIVE SIMILARITY ANALYSIS ----------------
# Body (all optional; the case's own data is used when a field is missing):
#   {"claims": [...] | {...}, "owners": [...], "country": "US", "keywords": [...]}
# Returns at once; the analysis runs in a thread. Poll /api/case-status/<case_id>:
#   analysis_status  running | completed | error
#   infringement_analysis_status, patent_status_flags, product_status_flags  (same fields as Backend)
_OVERRIDE_FIELDS = ("claims", "owners", "country", "keywords")


@app.route("/api/similarity-analysis-live/<case_id>", methods=["POST"])
def similarity_analysis_live(case_id):
    user_id = get_user_id()
    if _blank(user_id):
        return jsonify({"success": False, "message": "Invalid User ID"}), 409
    user_id = str(user_id).strip()
    if not c.user_exists(user_id):
        return jsonify({"success": False, "message": "Unauthorized call"}), 401

    case_id = (case_id or "").strip().upper()
    if _blank(case_id):
        return jsonify({"success": False, "message": "Case ID is required"}), 400
    case = c.get_patent(case_id)
    if case is None:
        return jsonify({"success": False, "message": "Case not found", "case_id": case_id}), 404
    allowed = {case.get("created_by"), case.get("owner"), case.get("assigned_to"),
               *(case.get("assigned_editors") or [])}
    if user_id not in allowed:
        return jsonify({"success": False, "message": "Permission denied", "case_id": case_id}), 403

    data = request.get_json(silent=True) or {}
    overrides = {k: data[k] for k in _OVERRIDE_FIELDS if data.get(k) not in (None, "", [], {})}
    has_patent_data = case.get("fetch_status") == "fetched" or case.get("claims")
    if not has_patent_data and not overrides.get("claims"):
        return jsonify({"success": False, "case_id": case_id,
                        "message": "The patent has not been fetched successfully, and no claims were sent"}), 409
    # Backend's checks before the analysis starts
    from src.analysis.pipeline import is_isolated, owners_of
    if not (overrides.get("claims") or case.get("claims")):
        return jsonify({"success": False, "message": "Claims are required", "case_id": case_id}), 400
    # an older case (claims labelled by rules) gets its keywords from the claim isolation run in the thread
    if not (overrides.get("keywords") or case.get("keywords")) and (is_isolated(case) or overrides.get("claims")):
        return jsonify({"success": False, "message": "Keywords are required", "case_id": case_id}), 400
    if not owners_of(case, overrides):
        return jsonify({"success": False, "message": "Owners are required", "case_id": case_id}), 400
    if c.analysis_running(case):
        return jsonify({"success": False, "message": "Analysis already running", "case_id": case_id}), 409

    started, err = c.start_similarity_thread(app, case_id, user_id, overrides)
    if started:
        return jsonify({"success": True, "message": "Similarity analysis started", "case_id": case_id}), 200
    if err == "Analysis already running":
        return jsonify({"success": False, "message": err, "case_id": case_id}), 409
    print(f"ERROR: similarity thread start failed: {err}")
    return jsonify({"success": False, "message": "Some internal error occured. Please try again",
                    "case_id": case_id}), 500


@app.route("/api/case-status/<case_id>", methods=["GET"])
def case_status(case_id):
    case_id = case_id.strip().upper()
    case = c.get_patent(case_id)
    if not case:
        # during a fetch the case may not exist yet: is_fetching tells the client whether to keep waiting
        return jsonify({"success": False, "message": "Case not found", "is_fetching": c.is_fetching(case_id)}), 404

    case = c.release_dead_analysis(case)            # a run stopped by Ctrl+C shows as an error, not "running"
    creator = c.USERS.get(case.get("created_by"), {})
    is_fetching = c.is_fetching(case_id)            # entries of stopped processes are released here

    return jsonify({
        "success": True,
        "case_id": case_id,
        "analysis_status": case.get("analysis_status"),
        "infringement_analysis_status": case.get("infringement_analysis_status"),
        "is_fetching": is_fetching,
        "created_by": {
            "user_id": creator.get("_id"),
            "email": creator.get("email"),
            "full_name": creator.get("full_name"),
        },
        "case": case,
    }), 200

# ---------------- SEARCH CLAIMS BY MEANING (Chroma) ----------------
@app.route("/api/search-memory", methods=["POST"])
def search_memory():
    data = request.get_json(silent=True) or {}
    user_id = get_user_id()
    if _blank(user_id) or not c.user_exists(str(user_id).strip()):
        return jsonify({"success": False, "message": "Unauthorized call"}), 401
    if _blank(data.get("query")):
        return jsonify({"success": False, "message": "query is required"}), 400
    case_id = "" if _blank(data.get("patentId")) else str(data["patentId"]).strip()
    hits = c.chromaDb.search_cases(str(user_id).strip(), data["query"], case_id, int(data.get("k", 5)))
    return jsonify({"success": True, "results": hits}), 200


# ---------------- LIST A USER'S CASES (demo dashboard) ----------------
@app.route("/api/cases", methods=["GET"])
def list_cases():
    """A short summary of every case the user created (no fetched data), newest first."""
    user_id = get_user_id()
    if _blank(user_id) or not c.user_exists(str(user_id).strip()):
        return jsonify({"success": False, "message": "Unauthorized call"}), 401
    from memory.mongoDb import connect_to_database
    from src.dbControllers.caseControllers import _collection

    fields = {"title": 1, "fetch_status": 1, "fetch_error": 1, "analysis_status": 1, "claims": 1,
              "infringements": 1, "current_assignee": 1, "created_date": 1, "filingDate": 1,
              "claims_labelled_by": 1, "analysis_pid": 1, "analysis_heartbeat_at": 1, "analysis_started_at": 1,
              "analysis_error": 1}
    rows = []
    for case in connect_to_database()[_collection()].find({"created_by": str(user_id).strip()}, fields):
        case = c.release_dead_analysis(case)
        claims = case.get("claims") if isinstance(case.get("claims"), dict) else {}
        types: dict = {}
        for claim in claims.values():
            if isinstance(claim, dict):
                t = claim.get("claim_type") or "unlabelled"
                types[t] = types.get(t, 0) + 1
        found = [i for i in case.get("infringements") or [] if isinstance(i, dict)]
        labels: dict = {}
        for i in found:
            if i.get("match_label"):
                labels[i["match_label"]] = labels.get(i["match_label"], 0) + 1
        scores = [float(i["best_similarity_score"]) for i in found
                  if isinstance(i.get("best_similarity_score"), (int, float))]
        rows.append({"case_id": case["_id"], "title": case.get("title") or "",
                     "fetch_status": case.get("fetch_status"), "fetch_error": case.get("fetch_error") or "",
                     "analysis_status": case.get("analysis_status") or "not_started",
                     "analysis_error": case.get("analysis_error") or "",
                     "claims": len(claims), "claim_types": types, "matches": len(found), "match_labels": labels,
                     "best_score": max(scores) if scores else None,
                     "owner": ", ".join(case.get("current_assignee") or []) if isinstance(case.get("current_assignee"), list) else (case.get("current_assignee") or ""),
                     "created_date": case.get("created_date") or "", "filing_date": case.get("filingDate") or "",
                     "labelled_by": case.get("claims_labelled_by") or "",
                     "fetching": c.is_fetching(case["_id"])})
    rows.sort(key=lambda r: str(r["created_date"]), reverse=True)
    return jsonify({"success": True, "cases": rows}), 200


# ---------------- DEMO PAGE ----------------
@app.route("/", methods=["GET"])
@app.route("/demo", methods=["GET"])
def demo_page():
    """A one-page demo of fetch-by-id and the similarity analysis (static/demo.html). It calls the API
    above from the same address, so open http://localhost:5001/ while app.py is running."""
    from flask import send_from_directory
    return send_from_directory(os.path.join(app.root_path, "static"), "demo.html")


@app.route("/demo/assets/<path:name>", methods=["GET"])
def demo_assets(name):
    from flask import send_from_directory
    return send_from_directory(os.path.join(app.root_path, "static", "assets"), name)


if __name__ == "__main__":
    app.run(port=5001, debug=True, use_reloader=False)