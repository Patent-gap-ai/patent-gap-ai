#Reshma
#Reshma
"""Vector search (ChromaDB) for the cases that Mongo already stores.   Needs: pip install chromadb

Mongo (the `patents` collection, via src/dbControllers/caseControllers.py) is the record we trust.
Chroma is only a search index built from it. Every item uses the id  <case_id>|<source>|claim<N>.

  index_case(case_id)             after a case is created: read it from Mongo, index its claims
  search_cases(user_id, query)    find the claims closest in meaning to a question
  delete_case_index(case_id)      remove a case from the index
  reindex_missing()               retry cases whose indexing failed earlier
"""
import os
import re
from pathlib import Path

import chromadb

from src.dbControllers.caseControllers import get_case, update_case

_PATH = os.getenv("CHROMA_PERSIST_DIR") or str(Path(__file__).resolve().parent.parent / "vector_store")
_client = None
_embedder = None  # None = Chroma's built-in model (about 80 MB download once, then works offline)


def set_embedding_function(fn):
    """Only for tests."""
    global _embedder, _client
    _embedder, _client = fn, None


def collection():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=_PATH)
    kwargs = {"embedding_function": _embedder} if _embedder else {}
    return _client.get_or_create_collection("case_claims", metadata={"hnsw:space": "cosine"}, **kwargs)


def split_claims(claims_text: str) -> list[tuple[str, str]]:
    """Handles both layouts: '1. A device...' and '1\n. A device...'. Claim numbers must count up 1,2,3..."""
    body = (claims_text or "").split("What is claimed is:", 1)[-1]
    marks, want = [], 1
    for m in re.finditer(r"(?:^|\n)(\d{1,3})\s*\.\s", body):
        if int(m.group(1)) == want:
            marks.append((want, m.start(), m.end()))
            want += 1
    out = []
    for i, (n, _, end) in enumerate(marks):
        stop = marks[i + 1][1] if i + 1 < len(marks) else len(body)
        out.append((str(n), " ".join(body[end:stop].split())))
    return out


def index_case(case_id: str) -> dict:
    """Index one case. Safe to run again (same ids are overwritten). Returns {"indexed": n}."""
    case_id = case_id.strip().upper()
    case = get_case(case_id)
    if not case or case.get("fetch_status") != "fetched":
        return {"indexed": 0, "reason": "case missing or not fetched"}
    owner = case.get("created_by", "")
    ids, texts, metas = [], [], []
    for source, data in ((case.get("fetched_data") or {}).get("sources") or {}).items():
        if not isinstance(data, dict):
            continue
        for number, text in split_claims(data.get("claims_content", "")):
            ids.append(f"{case_id}|{source}|claim{number}"); texts.append(text)
            metas.append({"case_id": case_id, "user_id": owner, "source": source, "kind": "claim", "claim_no": number})
        info = " ".join((data.get("metadata_content") or "").split())[:600]
        if info:
            ids.append(f"{case_id}|{source}|info"); texts.append(info)
            metas.append({"case_id": case_id, "user_id": owner, "source": source, "kind": "info", "claim_no": ""})
    if not ids:
        return {"indexed": 0, "reason": "no claims found"}
    collection().upsert(ids=ids, documents=texts, metadatas=metas)
    update_case(case_id, {"memory_indexed": True, "memory_item_count": len(ids)})   # visible in Mongo
    return {"indexed": len(ids)}


def search_cases(user_id: str, query: str, case_id: str = "", k: int = 5) -> list[dict]:
    """Closest items among this user's own cases. Score: 1.0 = identical meaning."""
    if not (query or "").strip():
        return []
    case_id = case_id.strip().upper()
    where = {"user_id": user_id} if not case_id else {"$and": [{"user_id": user_id}, {"case_id": case_id}]}
    found = collection().query(query_texts=[query], n_results=k, where=where)
    hits, allowed = [], {}
    for text, dist, meta in zip(found["documents"][0], found["distances"][0], found["metadatas"][0]):
        cid = meta["case_id"]
        if cid not in allowed:   # ask Mongo again: is this case still there and still this user's?
            case = get_case(cid)
            allowed[cid] = bool(case) and case.get("created_by") == user_id
        if allowed[cid]:
            hits.append({"score": round(1 - dist, 3), "case_id": cid, "kind": meta["kind"],
                         "claim_no": meta["claim_no"], "source": meta["source"], "text": text})
    return hits


def delete_case_index(case_id: str) -> None:
    collection().delete(where={"case_id": case_id.strip().upper()})


def reindex_missing() -> int:
    """Index every fetched case that has no memory_indexed flag yet. Returns how many were done."""
    from memory.mongoDb import connect_to_database, getDataByQuery
    from src.dbControllers.caseControllers import _collection
    todo = getDataByQuery(connect_to_database(), _collection(),
                          {"fetch_status": "fetched", "memory_indexed": {"$ne": True}}, include_fields=["_id"])
    return sum(1 for c in todo if index_case(c["_id"]).get("indexed"))