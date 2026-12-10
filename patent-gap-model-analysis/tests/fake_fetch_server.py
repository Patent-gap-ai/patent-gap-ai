"""The real fetch-by-id MCP server (src/mcp_tools/cases.py), with tests/fakes.py installed first.

fetch_by_id returns the saved example fetches (output/, results/) instead of downloading, and the LLM is the
fake model. When FAKE_DUMP is set, the stored case is written there after create_patent, so the test (another
process) can check it. FAKE_ISOLATION_FAILS=1 makes the claim isolation LLM fail.
"""
import json
import os

from tests import fakes

db, _llm = fakes.install()

from src.mcp_tools import cases as server  # noqa: E402


def fake_fetch(patent_id: str) -> dict:
    data = fakes._fetched(patent_id.strip().upper())
    if data is None:
        raise ValueError(f"no example fetch for {patent_id}")
    return {**data, "fetched_at": "2026-12-07T10:00:00+00:00", "source_errors": data.get("source_errors") or {}}


server.fetch_patent_details = fake_fetch
server.insert_case_alert = lambda *a, **k: "alert-test"

if os.environ.get("FAKE_ISOLATION_FAILS"):
    from src.analysis import isolation

    isolation.isolate_fetch = lambda fetched: {"success": False, "model": "fake-model",
                                               "error": "LLMJsonError: IsolatedClaimBatch: no valid reply"}

def dump_after(reply: str, patent_id: str) -> None:
    if os.environ.get("FAKE_DUMP"):
        with open(os.environ["FAKE_DUMP"], "w", encoding="utf-8") as fh:
            json.dump({"reply": json.loads(reply), "case": db["patents"].find_one({"_id": patent_id.upper()})},
                      fh, default=str)


# wrap the registered tool so every create_patent call also writes the dump
_original_create = server.create_patent


def create_and_dump(patent_id: str) -> str:
    reply = _original_create(patent_id)
    dump_after(reply, patent_id)
    return reply


server.mcp._tool_manager._tools["create_patent"].fn = create_and_dump

if __name__ == "__main__":
    server.mcp.run(transport="stdio")
