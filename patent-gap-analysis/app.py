from flask import Flask, request, jsonify
from flask_cors import CORS
import io
import pandas as pd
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
        return jsonify({"success": False, "message": "Case not found"}), 404

    creator = c.USERS.get(case.get("created_by"), {})
    is_fetching = any(case_id in u.get("fetching_patents", []) for u in c.USERS.values())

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

# ---------------- BULK FETCH BY ID ----------------
MAX_BULK_ROWS = 1000

@app.route("/api/bulk-fetch", methods=["POST"])
def bulk_fetch():
    user_id = get_user_id()
    if _blank(user_id):
        return jsonify({"success": False, "message": "Invalid User ID"}), 409
    user_id = str(user_id).strip()
    if not c.user_exists(user_id):
        return jsonify({"success": False, "message": "Unauthorized call"}), 401
    if c.bulk_fetch_running(user_id):
        return jsonify({"success": False, "message": "A bulk fetch is already running"}), 409

    # file checks
    file = request.files.get("file")
    if file is None:
        return jsonify({"success": False, "message": "No file provided"}), 400
    filename = (file.filename or "").lower()
    if not filename.endswith((".csv", ".xlsx", ".xls")):
        return jsonify({"success": False, "message": "Invalid file type"}), 400
    file_bytes = file.read()
    if not file_bytes:
        return jsonify({"success": False, "message": "File is empty"}), 400

    # read file + check headers (first two columns must be patent_id, title)
    try:
        reader = pd.read_csv if filename.endswith(".csv") else pd.read_excel
        df = reader(io.BytesIO(file_bytes), dtype=str, keep_default_na=False)
    except Exception as e:
        return jsonify({"success": False, "message": f"Failed to read file: {e}"}), 400
    if df.shape[1] < 2:
        return jsonify({"success": False, "message": "File does not have required headers"}), 400
    headers = [str(h).strip().lower() for h in df.columns[:2]]
    if headers != ["patent_id", "title"]:
        return jsonify({"success": False,
                        "message": "File headers must start with ['patent_id', 'title']"}), 400

    # clean ids, skip the ones that already exist
    patent_ids = c.clean_patent_ids(df.iloc[:, 0].tolist())
    if not patent_ids:
        return jsonify({"success": False, "message": "No valid patent IDs found in file"}), 400
    if len(patent_ids) > MAX_BULK_ROWS:
        return jsonify({"success": False,
                        "message": f"Too many patents. Maximum is {MAX_BULK_ROWS} per file"}), 400
    skipped = [pid for pid in patent_ids if c.patent_exists(pid)]
    to_fetch = [pid for pid in patent_ids if pid not in skipped]
    if not to_fetch:
        return jsonify({"success": False, "message": "All patents already exist"}), 409

    started, err = c.start_bulk_fetch_thread(app, to_fetch, user_id)
    if started:
        return jsonify({"success": True,
                        "message": f"Bulk fetching of {len(to_fetch)} patents has begun",
                        "queued": len(to_fetch),
                        "skipped_existing": skipped}), 202
    print(f"ERROR: bulk thread start failed: {err}")
    return jsonify({"success": False,
                    "message": "Some internal error occured. Please try again"}), 500

if __name__ == "__main__":
    app.run(port=5001, debug=True, use_reloader=False)