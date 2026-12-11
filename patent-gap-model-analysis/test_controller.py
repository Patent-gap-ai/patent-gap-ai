"""Run:  python test_controller.py [PATENT_ID]

Fetches one patent through the background thread, the model and the MCP tools. The create_patent tool
inserts the case and an alert straight into the database, so the Flask server does NOT need to run. 
check the database for the case and the alert after the fetch is done. 
The test will wait up to 10 minutes for the fetch to complete, printing status every 5 seconds. 
The test will print out the patent's fetch status, any errors, and some of the fetched data (claims, keywords, etc.)
"""
import sys
import threading
import time

from controller import USERS, get_patent, start_fetch_thread
from memory.mongoDb import connect_to_database, getDataByKeyValue
from src.envController import getAlertDatabaseName

PID = (sys.argv[1] if len(sys.argv) > 1 else "US20240012345A1").strip().upper()

ok, err = start_fetch_thread(None, PID, "user1")
print("thread started:", ok, err)

thread = next(t for t in threading.enumerate() if t.name == f"{PID}-user1")
start = time.time()
while thread.is_alive() and time.time() - start < 600:       # wait up to 10 minutes
    time.sleep(5)
    print("still working...")

p = get_patent(PID) or {}
print("\nthread alive    :", thread.is_alive(), "(False = released)")
print("case in database:", bool(p))
print("fetch_status    :", p.get("fetch_status"))
print("fetch_error     :", p.get("fetch_error"))
print("has fetched_data:", "fetched_data" in p)
print("fetching list   :", USERS["user1"]["fetching_patents"])
print("error list      :", USERS["user1"]["error_patents"])
print("\nalerts for this case:")
for a in getDataByKeyValue(connect_to_database(), getAlertDatabaseName() or "alerts", "triggered_by", PID):
    print("  -", a["title"], "|", a["description"][:120])
# Backend claim isolation (done at fetch by the LLM, in batches of 4 claims)
claims = p.get("claims") or {}
print("\nclaims labelled by:", p.get("claims_labelled_by") or "-")
print("claim isolation   :", {k: v for k, v in (p.get("claim_isolation") or {}).items() if k != "claims"} or "-")
print("keywords          :", p.get("keywords") or "-")
counts = {}
for claim in claims.values() if isinstance(claims, dict) else []:
    counts[claim.get("claim_type")] = counts.get(claim.get("claim_type"), 0) + 1
print("claims per type   :", counts or "-")
for key, claim in list(claims.items())[:6] if isinstance(claims, dict) else []:
    print(f"  claim {claim.get('claim_number', key)}: {claim.get('claim_type')} | "
          f"{(claim.get('market_language_claim') or '')[:90]}")
