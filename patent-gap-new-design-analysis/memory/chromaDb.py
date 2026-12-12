
#Reshma
"""Vector memory (ChromaDB) for the cases that Mongo already stores.   Needs: pip install chromadb
 
Mongo (the `patents` collection, via src/dbControllers/caseControllers.py) is the record we trust.
Chroma is only a search index built from it. Item ids:
  <case>|<source>|claim<N>        a short claim            <case>|<source>|claim<N>#<i>  piece i of a long claim
  <case>|<source>|info            title / abstract text    <case>|note|<id>, <case>|finding|<id>  saved text
 
  index_case(case_id)                    after a fetch: read the case from Mongo, index its claims
  search_cases(user_id, query)           closest claims by MEANING only
  hybrid_search(user_id, query)          meaning + exact words together (best default)
  add_note / add_finding                 save a note or an analysis finding, searchable like a claim
  delete_case_index(case_id)             remove a case from the index
  reindex_missing()                      retry cases whose indexing failed earlier
Every call is written to the audit log (kind "mcp_action", source "memory"); a failed write never breaks it.
"""
import os
import re
import uuid
from pathlib import Path
 
import chromadb
 
from src.dbControllers.caseControllers import get_case, update_case
 
_PATH = os.getenv("CHROMA_PERSIST_DIR") or str(Path(__file__).resolve().parent.parent / "vector_store")
_client = None
_embedder = None  # None = Chroma's built-in model (about 80 MB download once, then works offline)
CHUNK_CHARS, CHUNK_OVERLAP = 1200, 200   # a claim longer than this is cut into overlapping pieces
 
 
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
 
 
def _audit(user_id: str, case_id: str, action: str, **details) -> None:
    try:
        from src.dbControllers.auditControllers import audit_safe
        audit_safe(user_id=user_id, case_id=case_id or "-", kind="mcp_action", text=f"memory {action}",
                   payload={"action": action, **details}, status="completed", source="memory")
    except Exception as e:  # noqa: BLE001 - logging must never break memory
        print(f"[audit] memory {action}: skipped ({e})", flush=True)
 
 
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
 
 
def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Short text -> [text]. Long text -> overlapping pieces, cut at a space so words stay whole."""
    if len(text) <= size:
        return [text]
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            end = text.rfind(" ", start + size // 2, end) + 1 or end
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces
 
 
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
            pieces = chunk_text(text)
            for i, piece in enumerate(pieces):
                ids.append(f"{case_id}|{source}|claim{number}" + (f"#{i}" if len(pieces) > 1 else ""))
                texts.append(piece)
                metas.append({"case_id": case_id, "user_id": owner, "source": source, "kind": "claim",
                              "claim_no": number, "piece": i, "pieces": len(pieces)})
        info = " ".join((data.get("metadata_content") or "").split())[:600]
        if info:
            ids.append(f"{case_id}|{source}|info"); texts.append(info)
            metas.append({"case_id": case_id, "user_id": owner, "source": source, "kind": "info",
                          "claim_no": "", "piece": 0, "pieces": 1})
    if not ids:
        return {"indexed": 0, "reason": "no claims found"}
    old = collection().get(where={"$and": [{"case_id": case_id}, {"kind": {"$in": ["claim", "info"]}}]})["ids"]
    stale = [i for i in old if i not in set(ids)]    # a claim that used to be 2 pieces and is now 1
    if stale:
        collection().delete(ids=stale)
    collection().upsert(ids=ids, documents=texts, metadatas=metas)
    update_case(case_id, {"memory_indexed": True, "memory_item_count": len(ids)})   # visible in Mongo
    _audit(owner, case_id, "index", items=len(ids))
    return {"indexed": len(ids)}
 
 
def _where(user_id: str, case_id: str, kinds=None) -> dict:
    parts = [{"user_id": user_id}]
    if case_id:
        parts.append({"case_id": case_id.strip().upper()})
    if kinds:
        parts.append({"kind": {"$in": list(kinds)}})
    return parts[0] if len(parts) == 1 else {"$and": parts}
 
 
def _still_yours(hits_meta: list[dict], user_id: str) -> dict:
    """Ask Mongo again: is each case still there and still this user's?"""
    allowed = {}
    for meta in hits_meta:
        cid = meta["case_id"]
        if cid not in allowed:
            case = get_case(cid)
            allowed[cid] = bool(case) and case.get("created_by") == user_id
    return allowed
 
 
def _hit(score, meta, text, item_id) -> dict:
    return {"score": round(score, 3), "case_id": meta["case_id"], "kind": meta["kind"], "claim_no": meta["claim_no"],
            "source": meta["source"], "text": text, "id": item_id}
 
 
def search_cases(user_id: str, query: str, case_id: str = "", k: int = 5, kinds=None) -> list[dict]:
    """Closest items among this user's own cases, by meaning. Score: 1.0 = identical meaning."""
    if not (query or "").strip():
        return []
    found = collection().query(query_texts=[query], n_results=k, where=_where(user_id, case_id, kinds))
    metas = found["metadatas"][0]
    allowed = _still_yours(metas, user_id)
    hits = [_hit(1 - dist, meta, text, i) for i, text, dist, meta
            in zip(found["ids"][0], found["documents"][0], found["distances"][0], metas) if allowed[meta["case_id"]]]
    _audit(user_id, case_id.strip().upper(), "search", query=query[:200], mode="meaning", found=len(hits))
    return hits
 
 
def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]{3,}", (text or "").lower())}
 
 
def hybrid_search(user_id: str, query: str, case_id: str = "", k: int = 5, kinds=None) -> list[dict]:
    """Meaning search + exact-word search, merged by rank (reciprocal rank fusion). Finds 'US9710058' or a rare
    term that meaning search alone can miss. Score: higher is better (not a 0-1 similarity)."""
    if not (query or "").strip():
        return []
    where = _where(user_id, case_id, kinds)
    pool = max(k * 4, 20)
    by_meaning = collection().query(query_texts=[query], n_results=pool, where=where)
    ids, docs, metas = by_meaning["ids"][0], by_meaning["documents"][0], by_meaning["metadatas"][0]
    everything = collection().get(where=where)     # shortcut: scans the user's items, fine to ~10k, then use FTS
    qwords = _words(query)
    scored = []
    for i, t, m in zip(everything["ids"], everything["documents"], everything["metadatas"]):
        overlap = len(qwords & _words(t))
        if overlap:
            scored.append((overlap / len(qwords), i, t, m))
    scored.sort(key=lambda s: -s[0])
    table = {}
    for rank, (i, t, m) in enumerate(zip(ids, docs, metas)):
        table[i] = [1 / (60 + rank), t, m]
    for rank, (_, i, t, m) in enumerate(scored[:pool]):
        table.setdefault(i, [0.0, t, m])[0] += 1 / (60 + rank)
    best = sorted(table.items(), key=lambda kv: -kv[1][0])[:k]
    allowed = _still_yours([v[2] for _, v in best], user_id)
    hits = [_hit(v[0], v[2], v[1], i) for i, v in best if allowed[v[2]["case_id"]]]
    _audit(user_id, case_id.strip().upper(), "search", query=query[:200], mode="hybrid", found=len(hits))
    return hits
 
 
def _add_text(user_id: str, case_id: str, kind: str, text: str, extra: dict) -> dict:
    case_id = case_id.strip().upper()
    case = get_case(case_id)
    if not case or case.get("created_by") != user_id:
        return {"saved": False, "reason": "case missing or not yours"}
    if not (text or "").strip():
        return {"saved": False, "reason": "text is empty"}
    item_id = f"{case_id}|{kind}|{uuid.uuid4().hex[:8]}"
    meta = {"case_id": case_id, "user_id": user_id, "source": kind, "kind": kind, "claim_no": "", "piece": 0,
            "pieces": 1, **extra}
    collection().upsert(ids=[item_id], documents=[text.strip()], metadatas=[meta])
    _audit(user_id, case_id, f"add_{kind}", id=item_id)
    return {"saved": True, "id": item_id}
 
 
def add_note(user_id: str, case_id: str, text: str) -> dict:
    """A free note on a case (searchable together with its claims)."""
    return _add_text(user_id, case_id, "note", text, {})
 
 
def add_finding(user_id: str, case_id: str, text: str, status: str = "open") -> dict:
    """An analysis finding. status: open | confirmed | dismissed (change it later with set_finding_status)."""
    return _add_text(user_id, case_id, "finding", text, {"status": status})
 
 
def set_finding_status(user_id: str, item_id: str, status: str) -> bool:
    if status not in ("open", "confirmed", "dismissed"):
        return False
    got = collection().get(ids=[item_id])
    if not got["ids"] or got["metadatas"][0].get("user_id") != user_id or got["metadatas"][0].get("kind") != "finding":
        return False
    collection().update(ids=[item_id], metadatas=[{**got["metadatas"][0], "status": status}])
    _audit(user_id, got["metadatas"][0]["case_id"], "finding_status", id=item_id, status=status)
    return True
 
 
def delete_case_index(case_id: str) -> None:
    collection().delete(where={"case_id": case_id.strip().upper()})
 
 
def reindex_missing() -> int:
    """Index every fetched case that has no memory_indexed flag yet. Returns how many were done."""
    from memory.mongoDb import connect_to_database, getDataByQuery
    from src.dbControllers.caseControllers import _collection
    todo = getDataByQuery(connect_to_database(), _collection(),
                          {"fetch_status": "fetched", "memory_indexed": {"$ne": True}}, include_fields=["_id"])
    return sum(1 for c in todo if index_case(c["_id"]).get("indexed"))
 