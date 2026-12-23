"""After an analysis: did memory and the audit log record it?   python check_memory.py US11592109B2 user1"""
import sys

from memory import chromaDb
from memory.mongoDb import connect_to_database, getDataByQuery
from src.envController import getAuditDatabaseName

case_id, user_id = sys.argv[1].upper(), sys.argv[2]

items = chromaDb.collection().get(where={"case_id": case_id})
kinds = {}
for meta in items["metadatas"]:
    kinds[meta["kind"]] = kinds.get(meta["kind"], 0) + 1
print(f"memory items for {case_id}: {kinds}")

findings = chromaDb.collection().get(where={"$and": [{"case_id": case_id}, {"kind": "finding"}]})
for text in findings["documents"][:4]:
    print("  finding:", text[:150])

rows = getDataByQuery(connect_to_database(), getAuditDatabaseName(), {"user_id": user_id, "case_id": case_id})
print(f"\naudit entries for {case_id}: {len(rows)}")
for r in sorted(rows, key=lambda r: r.get("created_at", ""))[-12:]:
    print(f"  {str(r.get('created_at', ''))[:19]}  {r.get('kind', ''):18} {r.get('text', '')[:60]}")
