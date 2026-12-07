from memory import chromaDb


def test_chunk_text_keeps_short_text_and_overlaps_long_text():
    short = "A short claim."
    assert chromaDb.chunk_text(short) == [short]

    words = [f"word{i}" for i in range(250)]
    chunks = chromaDb.chunk_text(" ".join(words))

    assert [len(chunk.split()) for chunk in chunks] == [120, 120, 50]
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
    assert chunks[1].split()[-20:] == chunks[2].split()[:20]


def test_index_case_chunks_claims_and_clears_only_old_claim_items(monkeypatch):
    words = [f"word{i}" for i in range(250)]
    case = {
        "_id": "US123",
        "created_by": "user1",
        "fetch_status": "fetched",
        "fetched_data": {
            "sources": {
                "uspto": {
                    "claims_content": f"What is claimed is:\n1. {' '.join(words)}\n2. A short claim.",
                },
            },
        },
    }

    class FakeCollection:
        deleted = None
        upserted = None

        def delete(self, where):
            self.deleted = where

        def upsert(self, **kwargs):
            self.upserted = kwargs

    collection = FakeCollection()
    monkeypatch.setattr(chromaDb, "get_case", lambda _case_id: case)
    monkeypatch.setattr(chromaDb, "collection", lambda: collection)
    monkeypatch.setattr(chromaDb, "update_case", lambda *_args: True)

    result = chromaDb.index_case("us123")

    assert result == {"indexed": 4}
    assert collection.deleted == {"$and": [{"case_id": "US123"}, {"kind": "claim"}]}
    assert collection.upserted["ids"] == [
        "US123|uspto|claim1",
        "US123|uspto|claim1|c1",
        "US123|uspto|claim1|c2",
        "US123|uspto|claim2",
    ]
    assert [len(text.split()) for text in collection.upserted["documents"]] == [120, 120, 50, 3]
    assert all(meta["kind"] == "claim" for meta in collection.upserted["metadatas"])
