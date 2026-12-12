"""Keeps the vector memory offline in every test. Without this, the first test that runs a whole analysis would
make Chroma download its 80 MB embedding model (the analysis now saves its findings to memory), which looks like a hang.
"""
import os
import tempfile

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")          # Chroma must not phone home during tests
os.environ["CHROMA_PERSIST_DIR"] = tempfile.mkdtemp()

from memory import chromaDb  # noqa: E402


class _OfflineEmbed:
    """Same size for every text; only used so that tests never download a model."""
    def __call__(self, input):
        return [[float(len(t) % 7) + 0.1, 0.5, 0.2] for t in input]
    def name(self): return "offline-test"
    def embed_query(self, input): return self(input)


chromaDb.set_embedding_function(_OfflineEmbed())
