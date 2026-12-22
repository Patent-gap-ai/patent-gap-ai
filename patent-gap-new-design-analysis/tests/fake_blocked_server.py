"""The fake similarity server, but every patent search is blocked."""
import tests.fake_similarity_server as fake
from src.analysis import patent_search as ps


def blocked(*a, **k):
    raise ps.PatentSearchFailed("HTTP 403")


ps.search_google_patents = ps.search_free_patents_online = blocked

if __name__ == "__main__":
    fake.server.mcp.run(transport="stdio")
