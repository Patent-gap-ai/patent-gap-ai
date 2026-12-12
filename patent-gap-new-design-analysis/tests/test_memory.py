"""Vector memory (memory/chromaDb.py, memory/analysis_bridge.py): chunking, hybrid search, notes, findings, audit.
Uses a fake embedding (no model download) and an in-memory Mongo. Run from the project root:
    python -m pytest tests/test_memory.py -q"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["CHROMA_PERSIST_DIR"] = tempfile.mkdtemp()

from tests import fakes  # noqa: E402

DB, _LLM = fakes.install(seed=False)

from memory import analysis_bridge, chromaDb  # noqa: E402
from src.dbControllers.caseControllers import _collection, insert_case  # noqa: E402
from src.envController import getAuditDatabaseName  # noqa: E402

AXES = ["wheel", "sensor", "tank", "gaze", "camera"]


class FakeEmbed:
    """Counts concept words, so texts about the same thing point the same way."""

    def __call__(self, input):
        return [[float(t.lower().count(a)) + 0.01 for a in AXES] for t in input]

    def name(self):
        return "fake"

    def embed_query(self, input):
        return self(input)


chromaDb.set_embedding_function(FakeEmbed())

LONG_TAIL = "and a unique zebra-striped coupling at the very end"
CLAIMS = ("What is claimed is:\n1\n. A cleaner comprising a wheel and a sensor " + "wheel sensor " * 150 + LONG_TAIL +
          "\n2\n. The cleaner of claim 1, wherein the tank is removable.\n3\n. A gaze camera system.")


def make_case(case_id="US1TEST", owner="user1"):
    insert_case({"_id": case_id, "created_by": owner, "fetch_status": "fetched",
                 "fetched_data": {"sources": {"google_patents": {"claims_content": CLAIMS,
                                                                  "metadata_content": "Robotic cleaner patent"}}}})


def audit_actions():
    return [r["payload"]["action"] for r in DB[getAuditDatabaseName()].find({"source": "memory"})]


def test_long_claim_is_chunked_and_its_tail_is_searchable():
    make_case()
    result = chromaDb.index_case("US1TEST")
    assert result["indexed"] >= 5
    ids = chromaDb.collection().get(where={"case_id": "US1TEST"})["ids"]
    assert any(i.startswith("US1TEST|google_patents|claim1#") for i in ids)
    assert "US1TEST|google_patents|claim2" in ids
    hit = chromaDb.hybrid_search("user1", "zebra-striped coupling")[0]
    assert hit["claim_no"] == "1" and "zebra-striped" in hit["text"]
    assert chromaDb.index_case("US1TEST")["indexed"] == result["indexed"]
    assert DB[_collection()].find_one({"_id": "US1TEST"})["memory_item_count"] == result["indexed"]


def test_search_only_returns_the_owners_items():
    make_case()
    chromaDb.index_case("US1TEST")
    assert chromaDb.search_cases("user1", "gaze camera", k=3)
    assert chromaDb.search_cases("someone_else", "gaze camera") == []
    assert chromaDb.hybrid_search("someone_else", "gaze camera") == []
    assert chromaDb.search_cases("user1", "   ") == []


def test_notes_and_findings():
    make_case()
    chromaDb.index_case("US1TEST")
    assert chromaDb.add_note("user1", "US1TEST", "call the attorney about tank claim")["saved"]
    assert chromaDb.add_note("intruder", "US1TEST", "x")["saved"] is False
    assert chromaDb.add_note("user1", "US1TEST", "  ")["saved"] is False
    f = chromaDb.add_finding("user1", "US1TEST", "competitor tank looks like claim 2")
    assert chromaDb.set_finding_status("user1", f["id"], "confirmed")
    assert chromaDb.set_finding_status("intruder", f["id"], "dismissed") is False
    assert chromaDb.set_finding_status("user1", f["id"], "bogus") is False
    got = chromaDb.collection().get(ids=[f["id"]])["metadatas"][0]
    assert got["status"] == "confirmed"
    only_notes = chromaDb.hybrid_search("user1", "attorney", kinds=["note"])
    assert only_notes and only_notes[0]["kind"] == "note"


def test_analysis_bridge_saves_findings_once():
    make_case("US2BRIDGE")
    DB[_collection()].update_one({"_id": "US2BRIDGE"}, {"$set": {"infringements": [
        {"_id": "EP3999999A1", "title": "Gaze glasses", "match_label": "strong", "best_similarity_score": 0.9,
         "similar_claims": [{"claim_no": 1, "reason": "same sensor and wheel"}]}]}})
    assert analysis_bridge.save_findings("US2BRIDGE") == {"saved": 1}
    assert analysis_bridge.save_findings("US2BRIDGE") == {"saved": 1}
    found = chromaDb.collection().get(where={"$and": [{"case_id": "US2BRIDGE"}, {"kind": "finding"}]})
    assert len(found["ids"]) == 1 and "EP3999999A1" in found["documents"][0]


def test_every_memory_action_is_audited():
    make_case()
    chromaDb.index_case("US1TEST")
    chromaDb.hybrid_search("user1", "wheel")
    chromaDb.add_note("user1", "US1TEST", "n")
    assert {"index", "search", "add_note"} <= set(audit_actions())
