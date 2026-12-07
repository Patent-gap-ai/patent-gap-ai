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
        host = os.getenv("CHROMA_HOST")   # set it when the Flask app AND the MCP tool server both use Chroma
        _client = (chromadb.HttpClient(host=host, port=int(os.getenv("CHROMA_PORT", "8000"))) if host
                   else chromadb.PersistentClient(path=_PATH))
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


def chunk_text(text: str, size: int = 120, overlap: int = 20) -> list[str]:
    """Cut long text into overlapping pieces of ~size words. Short text stays as one piece."""
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - overlap, step)]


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
        for number, claim in split_claims(data.get("claims_content", "")):
            for n, piece in enumerate(chunk_text(claim)):
                suffix = "" if n == 0 else f"|c{n}"   # first piece keeps the old id, so nothing else breaks
                ids.append(f"{case_id}|{source}|claim{number}{suffix}"); texts.append(piece)
                metas.append({"case_id": case_id, "user_id": owner, "source": source, "kind": "claim", "claim_no": number})
        info = " ".join((data.get("metadata_content") or "").split())[:600]
        if info:
            ids.append(f"{case_id}|{source}|info"); texts.append(info)
            metas.append({"case_id": case_id, "user_id": owner, "source": source, "kind": "info", "claim_no": ""})
    if not ids:
        return {"indexed": 0, "reason": "no claims found"}
    collection().delete(where={"$and": [{"case_id": case_id}, {"kind": "claim"}]})
    collection().upsert(ids=ids, documents=texts, metadatas=metas)
    update_case(case_id, {"memory_indexed": True, "memory_item_count": len(ids)})   # visible in Mongo
    return {"indexed": len(ids)}


def search_cases(user_id: str, query: str, case_id: str = "", k: int = 5, kind: str = "") -> list[dict]:
    """Closest items among this user's own cases. Score: 1.0 = identical meaning.
    kind: optional ("claim", "info", "product", "patent", "finding", "note", "decision", "event")."""
    if not (query or "").strip():
        return []
    case_id = case_id.strip().upper()
    conds = [{"user_id": user_id}] + ([{"case_id": case_id}] if case_id else []) + ([{"kind": kind}] if kind else [])
    where = conds[0] if len(conds) == 1 else {"$and": conds}
    found = collection().query(query_texts=[query], n_results=k, where=where)
    hits, allowed = [], {}
    for id_, text, dist, meta in zip(found["ids"][0], found["documents"][0], found["distances"][0],
                                     found["metadatas"][0]):
        cid = meta["case_id"]
        if cid not in allowed:   # ask Mongo again: is this case still there and still this user's?
            case = get_case(cid)
            allowed[cid] = bool(case) and case.get("created_by") == user_id
        if allowed[cid]:
            hits.append({"id": id_, "score": round(1 - dist, 3), "case_id": cid, "kind": meta["kind"],
                         "claim_no": meta["claim_no"], "source": meta["source"], "text": text,
                         "url": meta.get("url", ""), "status": meta.get("status", "")})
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


# ---------------------------------------------------------------------------
# Notes: what an AGENT decides to remember (used by src/mcp_tools/memory_tools.py)
# Mongo (collection memory_notes) keeps the record, Chroma indexes it. Same id in both.
# ---------------------------------------------------------------------------
NOTES = "memory_notes"
NOTE_KINDS = {"note", "finding", "decision"}
MAX_NOTE_CHARS = 2000


def _owns(case_id: str, user_id: str) -> bool:
    case = get_case(case_id)
    return bool(case) and case.get("created_by") == user_id


def _write_item(user_id: str, case_id: str, text: str, kind: str, agent: str,
                item_id: str = "", extra: dict | None = None) -> str:
    """Mongo first (memory_notes), then Chroma. Returns the id. Callers check permission and kind.
    item_id: give one to make re-saving overwrite instead of duplicate. extra: more fields (strings/numbers)."""
    import uuid
    from datetime import datetime, timezone
    from memory.mongoDb import connect_to_database, insertOrUpdateDataById
    extra = extra or {}
    item_id = item_id or f"{case_id}|{kind}|{uuid.uuid4().hex[:8]}"
    doc = {"_id": item_id, "user_id": user_id, "case_id": case_id, "kind": kind, "agent": agent, "text": text,
           "created_at": datetime.now(timezone.utc).isoformat(), **extra}
    insertOrUpdateDataById(connect_to_database(), NOTES, doc)                # 1) Mongo first
    meta = {"case_id": case_id, "user_id": user_id, "source": agent, "kind": kind, "claim_no": "",
            **{k: v for k, v in extra.items() if isinstance(v, (str, int, float, bool))}}
    collection().upsert(ids=[item_id], documents=[text], metadatas=[meta])   # 2) then the search index
    return item_id


def save_note(user_id: str, case_id: str, text: str, kind: str = "note", agent: str = "agent") -> dict:
    """Save one note about a case. Returns {"ok": True, "id": ...} or {"ok": False, "error": ...}."""
    case_id, text, kind = case_id.strip().upper(), " ".join((text or "").split()), (kind or "note").strip().lower()
    if not text:
        return {"ok": False, "error": "text is empty"}
    if len(text) > MAX_NOTE_CHARS:
        return {"ok": False, "error": f"text is too long (max {MAX_NOTE_CHARS} characters)"}
    if kind not in NOTE_KINDS:
        return {"ok": False, "error": f"kind must be one of {sorted(NOTE_KINDS)}"}
    if not _owns(case_id, user_id):
        return {"ok": False, "error": "case not found for this user"}
    return {"ok": True, "id": _write_item(user_id, case_id, text, kind, agent)}


def list_notes(user_id: str, case_id: str) -> list[dict]:
    from memory.mongoDb import connect_to_database, getDataByQuery
    case_id = case_id.strip().upper()
    if not _owns(case_id, user_id):
        return []
    rows = getDataByQuery(connect_to_database(), NOTES, {"user_id": user_id, "case_id": case_id})
    return [{"id": r["_id"], "kind": r["kind"], "text": r["text"], "created_at": r["created_at"]} for r in rows]


def delete_note(user_id: str, note_id: str) -> dict:
    from memory.mongoDb import connect_to_database, deleteDataById, getDataByQuery
    rows = getDataByQuery(connect_to_database(), NOTES, {"_id": note_id, "user_id": user_id})
    if not rows:
        return {"ok": False, "error": "note not found for this user"}
    deleteDataById(connect_to_database(), NOTES, note_id)
    collection().delete(ids=[note_id])
    return {"ok": True}


# ---------------------------------------------------------------------------
# Candidates and findings (called by the analysis code, not by the model)
# ---------------------------------------------------------------------------
import hashlib  # noqa: E402

FINDING_STATUSES = {"suggestion", "verified", "disputed"}


def remember_candidates(user_id: str, case_id: str, kind: str, rows: list[dict]) -> int:
    """Index the products/patents the search found. kind: "product" or "patent".
    rows: [{"name": ..., "text": <features or claim text>, "url": ...}]. Same row again = overwritten."""
    case_id, n = case_id.strip().upper(), 0
    if kind not in ("product", "patent") or not _owns(case_id, user_id):
        return 0
    for r in rows:
        text = " ".join(str(r.get("text", "")).split())[:MAX_NOTE_CHARS]
        if not text:
            continue
        key = hashlib.sha1(f"{r.get('url','')}|{r.get('name','')}|{text}".encode()).hexdigest()[:10]
        _write_item(user_id, case_id, text, kind, "analysis", item_id=f"{case_id}|{kind}|{key}",
                    extra={"name": str(r.get("name", "")), "url": str(r.get("url", ""))})
        n += 1
    return n


def save_finding(user_id: str, case_id: str, claim_no, candidate: str, score: float, evidence: str,
                 url: str = "", status: str = "suggestion", agent: str = "analysis") -> dict:
    """One infringement finding: this claim vs this product/patent. Saving the same pair again overwrites it
    (so a re-run gives the newest result, not a pile of duplicates)."""
    case_id = case_id.strip().upper()
    if status not in FINDING_STATUSES:
        return {"ok": False, "error": f"status must be one of {sorted(FINDING_STATUSES)}"}
    if not _owns(case_id, user_id):
        return {"ok": False, "error": "case not found for this user"}
    ev = " ".join(str(evidence).split())
    text = f"Claim {claim_no} vs {candidate}: score {float(score):.2f}. Evidence: {ev}"[:MAX_NOTE_CHARS]
    key = hashlib.sha1(f"{claim_no}|{candidate}|{url}".encode()).hexdigest()[:10]
    fid = _write_item(user_id, case_id, text, "finding", agent, item_id=f"{case_id}|finding|{key}",
                      extra={"claim_no": str(claim_no), "candidate": str(candidate), "score": float(score),
                             "url": str(url), "status": status})
    return {"ok": True, "id": fid}


def set_finding_status(user_id: str, finding_id: str, status: str) -> dict:
    """A human (or the verification step) confirms or disputes a finding."""
    from memory.mongoDb import connect_to_database, getDataByQuery
    if status not in FINDING_STATUSES:
        return {"ok": False, "error": f"status must be one of {sorted(FINDING_STATUSES)}"}
    rows = getDataByQuery(connect_to_database(), NOTES, {"_id": finding_id, "user_id": user_id, "kind": "finding"})
    if not rows:
        return {"ok": False, "error": "finding not found for this user"}
    d = rows[0]
    _write_item(user_id, d["case_id"], d["text"], "finding", d.get("agent", "analysis"), item_id=finding_id,
                extra={"claim_no": d.get("claim_no", ""), "candidate": d.get("candidate", ""),
                       "score": d.get("score", 0.0), "url": d.get("url", ""), "status": status})
    return {"ok": True}


# ---------------------------------------------------------------------------
# Hybrid search (ported from the old backend's hybrid_retrieve.py):
# BM25 keywords + vector -> RRF merge (k=60) -> optional cross-encoder rerank
# ---------------------------------------------------------------------------
_cross_encoder = None


def _get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        try:
            from sentence_transformers import CrossEncoder
            _cross_encoder = CrossEncoder(os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
        except Exception as e:
            print(f"[memory] cross-encoder unavailable ({type(e).__name__}); skipping rerank")
            _cross_encoder = False
    return _cross_encoder or None


def _bm25_rank(query: str, ids: list, docs: list, top_k: int) -> list:
    q = query.lower().split()
    if not docs or not q:
        return []
    try:
        from rank_bm25 import BM25Okapi
        scores = BM25Okapi([d.lower().split() for d in docs]).get_scores(q)
    except ImportError:                      # same fallback idea as the old code: still works without the package
        scores = [len(set(q) & set(d.lower().split())) for d in docs]
    order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [ids[i] for i in order if scores[i] > 0]


def search_hybrid(user_id: str, query: str, case_id: str, k: int = 5, kind: str = "",
                  rerank: bool = False) -> list[dict]:
    """Same hit shape as search_cases. kind: optional filter ("claim", "product", "finding"...).
    rerank=True adds the cross-encoder pass (needs sentence-transformers; downloads a model once)."""
    case_id, query = case_id.strip().upper(), (query or "").strip()
    if not query or not _owns(case_id, user_id):
        return []
    pool = k * 4
    vec = search_cases(user_id, query, case_id, pool, kind)
    got = collection().get(where={"$and": [{"case_id": case_id}, {"user_id": user_id}]})
    rows = {i: (t, m) for i, t, m in zip(got["ids"], got["documents"], got["metadatas"])
            if not kind or m.get("kind") == kind}
    kw_ids = _bm25_rank(query, list(rows), [t for t, _ in rows.values()], pool)
    rrf, byid = {}, {h["id"]: h for h in vec}
    for ranked in ([h["id"] for h in vec], kw_ids):
        for r, i in enumerate(ranked):
            rrf[i] = rrf.get(i, 0) + 1 / (60 + r + 1)
    out = []
    for i in sorted(rrf, key=rrf.get, reverse=True)[:max(k, 20) if rerank else k]:
        t, m = rows.get(i, ("", {}))
        h = byid.get(i) or {"id": i, "case_id": case_id, "kind": m.get("kind", ""), "claim_no": m.get("claim_no", ""),
                            "source": m.get("source", ""), "text": t, "url": m.get("url", ""), "status": m.get("status", "")}
        out.append({**h, "score": round(rrf[i] * 61 / 2, 3)})        # ~1.0 = top of both lists; ranking only
    enc = _get_cross_encoder() if rerank and out else None
    if enc:
        try:
            for h, sc in zip(out, enc.predict([[query, h["text"]] for h in out])):
                h["score"] = round(float(sc), 3)
            out.sort(key=lambda h: h["score"], reverse=True)
        except Exception as e:
            print(f"[memory] rerank failed ({type(e).__name__})")
    return out[:k]


def shortlist_claim_pairs(user_id: str, case_id: str, claims: list[str], candidates: list[str],
                          kind: str = "product", rerank_k: int = 5) -> list[tuple[str, str]]:
    """(claim_text, candidate_text) pairs worth scoring. Same rules as the old backend:
    <= 200 pairs -> all of them; more -> per claim, only the hybrid-retrieved candidates
    (padded with the first rerank_k if retrieval finds none); any error -> all pairs.
    Candidates must be indexed first (remember_candidates)."""
    from itertools import product
    refs = [c.strip() for c in claims if isinstance(c, str) and c.strip()]
    infs = [c.strip() for c in candidates if isinstance(c, str) and c.strip()]
    if len(refs) * len(infs) <= 200:
        return list(product(refs, infs))
    try:
        pairs, seen = [], set()
        for ref in refs:
            hit_texts = {h["text"] for h in search_hybrid(user_id, ref, case_id, rerank_k, kind)}
            mine = [inf for inf in infs if inf in hit_texts] or infs[:rerank_k]
            for inf in mine:
                if (ref, inf) not in seen:
                    seen.add((ref, inf)); pairs.append((ref, inf))
        return pairs or list(product(refs, infs))
    except Exception as e:
        print(f"[memory] shortlist failed ({type(e).__name__}); using all pairs")
        return list(product(refs, infs))