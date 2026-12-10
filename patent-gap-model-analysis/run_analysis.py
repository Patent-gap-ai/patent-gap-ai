"""Run:  python run_analysis.py [PATENT_ID] [USER_ID]

Runs the similarity analysis for one fetched case exactly as the API does (the same background thread,
agent, MCP tools and models; the patent and product phases run in parallel), without starting the Flask
server. It shows progress every 15 seconds and
prints a summary at the end.

It writes to the REAL database in .env (results are saved on the case and in the infringements collection),
and needs Ollama running and internet access (candidate patents are searched and downloaded).

Defaults: PATENT_ID = US9710058B2, USER_ID = user1 (the user that fetched it in test_controller.py).
"""
import sys
import time

import controller as c
from app import app

PID = (sys.argv[1] if len(sys.argv) > 1 else "US9710058B2").strip().upper()
USER = (sys.argv[2] if len(sys.argv) > 2 else "user1").strip()
POLL_S = 15
MAX_MINUTES = 90


def flags_line(case: dict, category: str = "patent") -> str:
    """Backend's bucket flags, e.g. asserted=Completed, independent=Started."""
    flags = case.get(f"{category}_status_flags") or {}
    parts = [f"{k.split('_claims_')[0]}={v}" for k, v in flags.items() if "generic" not in k]
    return ", ".join(parts) or "-"


def main() -> int:
    case = c.get_patent(PID)
    if not case:
        print(f"{PID} is not in the database. Fetch it first:  python test_controller.py {PID}")
        return 1
    if case.get("fetch_status") != "fetched" and not case.get("claims"):
        print(f"{PID} has no fetched data (fetch_status={case.get('fetch_status')}). Fetch it again first.")
        return 1
    allowed = {case.get("created_by"), case.get("owner"), case.get("assigned_to"),
               *(case.get("assigned_editors") or [])}
    if USER not in allowed:
        print(f"User {USER} may not analyse {PID} (allowed: {sorted(a for a in allowed if a)}).")
        return 1
    if c.analysis_running(case):
        print(f"An analysis of {PID} is already running.")
        return 1

    ok, err = c.start_similarity_thread(app, PID, USER, {})
    print(f"analysis of {PID} started: {ok} {err or ''}")
    if not ok:
        return 1

    start = time.time()
    time.sleep(2)
    while time.time() - start < MAX_MINUTES * 60:
        case = c.get_patent(PID) or {}
        status = case.get("analysis_status")
        minutes = (time.time() - start) / 60
        print(f"[{minutes:5.1f} min] status={status} | {case.get('infringement_analysis_status') or '-'}\n"
              f"            patent:  {flags_line(case)}\n"
              f"            product: {flags_line(case, 'product')}", flush=True)
        if status in ("completed", "error") and PID not in c._RUNNING:
            break
        time.sleep(POLL_S)

    case = c.get_patent(PID) or {}
    print("\n================ RESULT ================")
    print("analysis_status :", case.get("analysis_status"))
    print("error           :", case.get("analysis_error") or "-")
    print("time taken      :", case.get("analysis_time_taken"))
    for task, info in (case.get("analysis_models") or {}).items():
        print(f"model           : {task:22s} {info.get('model')}{' (degraded)' if info.get('degraded') else ''}")
    print("keywords used   :", (case.get("infringement_details") or {}).get("search_keywords"))
    print("product error   :", case.get("product_analysis_error") or "-")
    print("time (Backend)  : patent", case.get("patent_analysis_time_taken") or "-",
          "| product", case.get("product_analysis_time_taken") or "-")
    print("patent buckets  :", flags_line(case))
    print("product buckets :", flags_line(case, "product"))

    patents = [e for e in case.get("infringements") or [] if isinstance(e, dict) and not e.get("product_id")]
    print(f"\nsimilar patents saved: {len(patents)}")
    for e in sorted(patents, key=lambda e: -(e.get("best_similarity_score") or 0)):
        print(f"  {e.get('case_id', '?'):16s} {str(e.get('best_similarity_score') or '-'):5s} "
              f"{e.get('match_label') or '-':20s} {(e.get('title') or '')[:60]}")
        for m in (e.get("similar_claims") or [])[:3]:
            print(f"      - your claim index {m.get('ref_claim_index')}: AI {m.get('similarity_score')}, "
                  f"second score {m.get('word_similarity_score')} -> {m.get('match_label')}")
    products = [e for e in case.get("infringements") or [] if isinstance(e, dict) and e.get("product_id")]
    print(f"\nproducts saved: {len(products)}")
    for e in products:
        print(f"  {str(e.get('best_similarity_score') or '-'):5s} {(e.get('product_name') or '')[:60]}  "
              f"{e.get('product_url') or ''}")
    print(f"\nfull run (every tool call of both phases): output/{PID}_similarity.json")
    return 0 if case.get("analysis_status") == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
