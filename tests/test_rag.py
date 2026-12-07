"""Tests for RAG ingestion: chunk IDs must be unique per document so that
ingesting one file never overwrites another file's chunks in Qdrant.
Uses an in-memory fake Qdrant client and fake embeddings, so no Docker is needed."""

import uuid

import pytest

from app.services import rag
from app.services.rag import chunk_id, normalize_source

# --- chunk_id / normalize_source ---

def test_chunk_id_is_deterministic():
    assert chunk_id("data/a.md", 0) == chunk_id("data/a.md", 0)


def test_chunk_id_is_valid_uuid():
    uuid.UUID(chunk_id("data/a.md", 0))  # raises if not a valid UUID


def test_chunk_id_differs_between_documents():
    assert chunk_id("data/a.md", 0) != chunk_id("data/b.md", 0)


def test_chunk_id_differs_between_chunks():
    assert chunk_id("data/a.md", 0) != chunk_id("data/a.md", 1)


def test_normalize_source_unifies_path_spellings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert normalize_source(str(tmp_path / "data" / "a.md")) == "data/a.md"


# --- ingest_document with a fake Qdrant ---

class FakeQdrant:
    """Minimal stand-in for AsyncQdrantClient: stores points in a dict keyed by ID
    and supports delete-by-`source` filter, which is all ingest_document uses."""

    def __init__(self):
        self.points = {}

    async def upsert(self, collection_name, points):
        for p in points:
            self.points[p.id] = p

    async def delete(self, collection_name, points_selector):
        source = points_selector.filter.must[0].match.value
        self.points = {
            pid: p for pid, p in self.points.items() if p.payload["source"] != source
        }

    def sources(self):
        return [p.payload["source"] for p in self.points.values()]


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[0.0] * 384 for _ in texts]


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    """Runs ingestion in a temp folder with its own data/ dir and fake backends."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rag, "ALLOWED_DATA_DIR", str(data_dir))
    monkeypatch.setattr(rag, "embeddings", FakeEmbeddings())
    fake = FakeQdrant()
    monkeypatch.setattr(rag.db_pools, "qdrant_client", fake)
    return data_dir, fake


def _write_doc(path, paragraphs):
    # Paragraphs of ~200 chars each; with chunk_size=300 that's one chunk per paragraph.
    path.write_text("\n\n".join(p * 200 for p in paragraphs), encoding="utf-8")


@pytest.mark.asyncio
async def test_second_document_does_not_overwrite_first(fake_env):
    data_dir, fake = fake_env
    _write_doc(data_dir / "a.md", ["a", "b", "c"])
    _write_doc(data_dir / "b.md", ["x", "y"])

    n_a = await rag.ingest_document("data/a.md")
    n_b = await rag.ingest_document("data/b.md")

    assert len(fake.points) == n_a + n_b
    assert fake.sources().count("data/a.md") == n_a
    assert fake.sources().count("data/b.md") == n_b


@pytest.mark.asyncio
async def test_reingesting_shorter_file_removes_stale_chunks(fake_env):
    data_dir, fake = fake_env
    doc = data_dir / "a.md"
    _write_doc(doc, ["a", "b", "c", "d"])
    await rag.ingest_document("data/a.md")

    _write_doc(doc, ["a"])
    n_new = await rag.ingest_document("data/a.md")

    assert len(fake.points) == n_new


@pytest.mark.asyncio
async def test_same_file_different_path_spelling_is_one_document(fake_env):
    data_dir, fake = fake_env
    _write_doc(data_dir / "a.md", ["a", "b"])

    n1 = await rag.ingest_document("data/a.md")
    n2 = await rag.ingest_document("./data/a.md")

    assert n1 == n2
    assert len(fake.points) == n1
