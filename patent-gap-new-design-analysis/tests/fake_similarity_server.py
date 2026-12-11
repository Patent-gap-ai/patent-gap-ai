"""The real similarity MCP server, with tests/fakes.py installed first (offline DB, LLM and search).

When FAKE_DUMP is set, the reference case and the infringements collection are written there after
every save_infringements call, so the test (another process) can check what was stored.
"""
import json
import os

from tests import fakes

db, _llm = fakes.install()

import src.mcp_tools.similarity_server as server  # noqa: E402
from src.analysis import pipeline  # noqa: E402

_save = pipeline.save_results


def save_and_dump(case_id, category):
    result = _save(case_id, category)
    if os.environ.get("FAKE_DUMP"):
        with open(os.environ["FAKE_DUMP"], "w", encoding="utf-8") as fh:
            json.dump({"case": db["patents"].find_one({"_id": case_id}),
                       "infringements": list(db["infringements"].find())}, fh, default=str)
    return result


pipeline.save_results = save_and_dump

if __name__ == "__main__":
    server.mcp.run(transport="stdio")
