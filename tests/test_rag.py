"""Tests for RAG ingestion and answer caching:
- chunk IDs must be unique per document so that ingesting one file never
  overwrites another file's chunks in Qdrant;
- cached answers must not be served after the documents change;
- only files inside the data directory may be ingested (path traversal).
Uses in-memory fakes for Qdrant, Redis, embeddings and the LLM, so no Docker is needed."""

import sys
import uuid

import pytest
from fastapi import HTTPException
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.api import router as api_router
from app.api.schemas import IngestRequest
from app.core.security import Principal
from app.services import rag
from app.services.rag import (
    UnsafePathError,
    _rag_cache_key,
    chunk_id,
    normalize_source,
    resolve_ingest_path,
)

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


# --- RAG answer cache ---

def test_cache_key_ignores_case_and_whitespace():
    assert _rag_cache_key("  Budget? ", "1") == _rag_cache_key("budget?", "1")


def test_cache_key_changes_with_version():
    assert _rag_cache_key("budget?", "1") != _rag_cache_key("budget?", "2")


class FakeRedis:
    """Minimal async Redis stand-in: get / set / incr on an in-memory dict."""

    def __init__(self):
        self.store = {}

    async def get(self, key):
        return self.store.get(key)

    async def set(self, key, value, ex=None):
        self.store[key] = value

    async def incr(self, key):
        self.store[key] = str(int(self.store.get(key, "0")) + 1)
        return int(self.store[key])


@pytest.fixture
def cache_env(fake_env, monkeypatch):
    """Fake Redis + a fake LLM that answers with the retrieved context and counts
    its calls, so a test can tell a cached answer from a freshly generated one."""
    data_dir, _ = fake_env
    redis = FakeRedis()
    monkeypatch.setattr(rag.db_pools, "redis_client", redis)

    async def fake_search(query, limit=3):
        text = (data_dir / "policy.md").read_text(encoding="utf-8")
        return [{"score": 1.0, "content": text, "source": "data/policy.md"}]

    monkeypatch.setattr(rag, "search_knowledge_base", fake_search)

    calls = []

    def fake_llm(prompt_value):
        calls.append(prompt_value)
        # The system message holds the retrieved context; echo the document text.
        return AIMessage(content=prompt_value.to_messages()[0].content.split("Context:")[1].strip())

    monkeypatch.setattr(rag, "llm", RunnableLambda(fake_llm))
    return data_dir, calls


@pytest.mark.asyncio
async def test_repeated_question_is_served_from_cache(cache_env):
    data_dir, calls = cache_env
    (data_dir / "policy.md").write_text("Budget is 500.", encoding="utf-8")

    first = await rag.generate_rag_response("What is the budget?")
    second = await rag.generate_rag_response("what is the budget?  ")

    assert first == second == "Budget is 500."
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_ingest_invalidates_cached_answers(cache_env):
    data_dir, calls = cache_env
    doc = data_dir / "policy.md"
    doc.write_text("Budget is 500.", encoding="utf-8")
    await rag.ingest_document("data/policy.md")
    assert await rag.generate_rag_response("What is the budget?") == "Budget is 500."

    doc.write_text("Budget is 900.", encoding="utf-8")
    await rag.ingest_document("data/policy.md")

    assert await rag.generate_rag_response("What is the budget?") == "Budget is 900."
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_works_without_redis(cache_env, monkeypatch):
    data_dir, _ = cache_env
    monkeypatch.setattr(rag.db_pools, "redis_client", None)
    (data_dir / "policy.md").write_text("Budget is 500.", encoding="utf-8")

    assert await rag.generate_rag_response("What is the budget?") == "Budget is 500."
    await rag.ingest_document("data/policy.md")  # must not fail with no Redis


# --- Path traversal protection ---

_ADMIN = Principal(user_id="root", role="admin")


def test_accepts_file_inside_data_dir(fake_env):
    data_dir, _ = fake_env
    (data_dir / "a.md").write_text("x", encoding="utf-8")
    assert resolve_ingest_path("data/a.md") == str((data_dir / "a.md").resolve())


def test_accepts_file_in_subfolder(fake_env):
    data_dir, _ = fake_env
    (data_dir / "hr").mkdir()
    assert resolve_ingest_path("data/hr/a.md").endswith("a.md")


def test_rejects_sibling_folder_with_same_prefix(fake_env):
    # The original bug: "data_secret" starts with "data", so startswith() let it through.
    data_dir, _ = fake_env
    (data_dir.parent / "data_secret").mkdir()
    with pytest.raises(UnsafePathError):
        resolve_ingest_path("data_secret/passwords.md")


@pytest.mark.parametrize("path", ["../outside.md", "data/../../outside.md", "data/../.env"])
def test_rejects_dot_dot_traversal(fake_env, path):
    with pytest.raises(UnsafePathError):
        resolve_ingest_path(path)


def test_rejects_absolute_path_elsewhere(fake_env, tmp_path):
    with pytest.raises(UnsafePathError):
        resolve_ingest_path(str(tmp_path / "elsewhere.md"))


def test_rejects_data_dir_itself(fake_env):
    with pytest.raises(UnsafePathError):
        resolve_ingest_path("data")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows paths are case-insensitive")
def test_accepts_different_letter_case_on_windows(fake_env):
    assert resolve_ingest_path("DATA/a.md").lower().endswith("a.md")


def test_error_message_does_not_leak_server_path(fake_env, tmp_path):
    with pytest.raises(UnsafePathError) as exc:
        resolve_ingest_path("../outside.md")
    assert str(tmp_path) not in str(exc.value)


@pytest.mark.asyncio
async def test_ingest_document_refuses_unsafe_path(fake_env):
    data_dir, fake = fake_env
    secret = data_dir.parent / "data_secret"
    secret.mkdir()
    (secret / "passwords.md").write_text("hunter2", encoding="utf-8")

    with pytest.raises(UnsafePathError):
        await rag.ingest_document("data_secret/passwords.md")
    assert fake.points == {}


@pytest.mark.asyncio
async def test_ingest_route_returns_400_for_unsafe_path(fake_env):
    with pytest.raises(HTTPException) as exc:
        await api_router.ingest_rag_document(IngestRequest(file_path="../outside.md"), _ADMIN)
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_ingest_route_returns_404_for_missing_file(fake_env):
    with pytest.raises(HTTPException) as exc:
        await api_router.ingest_rag_document(IngestRequest(file_path="data/missing.md"), _ADMIN)
    assert exc.value.status_code == 404
