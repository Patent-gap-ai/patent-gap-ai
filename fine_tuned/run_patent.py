"""Run from the project root:  python run_patent.py
Fetches one patent through the real flow (agent -> Mongo -> Chroma), then searches it."""
import controller as c
from memory import chromaDb

PATENT = "US9710058B2"      # change this to fetch a different patent
USER = "user1"

c.fetch_patent_by_id(None, PATENT, USER)          # same function the web route runs in its thread

case = c.get_patent(PATENT) or {}
print("\nfetch_status   :", case.get("fetch_status"), case.get("fetch_error", ""))
print("memory_indexed :", case.get("memory_indexed"), "| items:", case.get("memory_item_count"))
print("chroma total   :", chromaDb.collection().count())
for h in chromaDb.search_cases(USER, "claim", PATENT, k=3):
    print(" -", h["score"], "claim", h["claim_no"], "|", h["text"][:70])
