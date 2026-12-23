"""Runs the MCP server with the case tools (analysis_tools.py) and the similarity tools.

Run from the project root:  python -m src.mcp_tools.similarity_server
ai_workflow/similarity_agent.py starts it this way for every analysis run.
"""
from src.mcp_tools.analysis_tools import mcp
import src.mcp_tools.similarity_tools  # noqa: F401  (registers the similarity tools on `mcp`)


if __name__ == "__main__":
    # MCP uses stdio; do not print logs to stdout in this process.
    mcp.run(transport="stdio")
