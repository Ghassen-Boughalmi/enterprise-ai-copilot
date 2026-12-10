"""Tests for RAG ingestion, answer caching and path safety.

- Chunk IDs must be unique per document, so ingesting one file never
  overwrites another file's chunks in Qdrant.
- Cached answers must not be served after the documents change.
- Only files inside the data directory may be ingested (path traversal).

Uses in-memory fakes for Qdrant, Redis, embeddings and the LLM, so no Docker is
needed.
"""

import asyncio
import sys
import time
import uuid

import fastapi
from langchain_core import messages
from langchain_core import runnables
import pytest

from app.api import router as api_router
from app.api import schemas
from app.core import db
from app.services import llm_clients
from app.services import rag

# --- chunk_id / normalize_source ---


def test_chunk_id_is_deterministic():
    assert rag.chunk_id("data/a.md", 0) == rag.chunk_id("data/a.md", 0)


def test_chunk_id_is_valid_uuid():
    uuid.UUID(rag.chunk_id("data/a.md", 0))  # Raises if not a valid UUID.


def test_chunk_id_differs_between_documents():
    assert rag.chunk_id("data/a.md", 0) != rag.chunk_id("data/b.md", 0)


def test_chunk_id_differs_between_chunks():
    assert rag.chunk_id("data/a.md", 0) != rag.chunk_id("data/a.md", 1)


def test_normalize_source_unifies_path_spellings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    full_path = str(tmp_path / "data" / "a.md")
    assert rag.normalize_source(full_path) == "data/a.md"


# --- ingest_document with a fake Qdrant ---


class _FakeQdrant:
    """Stores points in a dict and supports delete-by-`source`.

    That is all `ingest_document` uses of the real AsyncQdrantClient.
    """

    def __init__(self):
        self.points = {}

    async def upsert(self, collection_name, points):
        del collection_name  # Unused.
        for point in points:
            self.points[point.id] = point

    async def delete(self, collection_name, points_selector):
        del collection_name  # Unused.
        source = points_selector.filter.must[0].match.value
        self.points = {
            point_id: point
            for point_id, point in self.points.items()
            if point.payload["source"] != source
        }

    def sources(self):
        return [point.payload["source"] for point in self.points.values()]


class _FakeEmbeddings:
    def embed_documents(self, texts):
        return [[0.0] * 384 for _ in texts]


class _FakeRedis:
    """An in-memory stand-in for the async Redis get/set/incr calls."""

    def __init__(self):
        self.store = {}

    async def get(self, key):
        return self.store.get(key)

    async def set(self, key, value, ex=None):
        del ex  # Unused.
        self.store[key] = value

    async def incr(self, key):
        self.store[key] = str(int(self.store.get(key, "0")) + 1)
        return int(self.store[key])


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    """Runs ingestion in a temp folder with its own data/ dir and fakes."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rag, "ALLOWED_DATA_DIR", str(data_dir))
    embeddings = _FakeEmbeddings()
    monkeypatch.setattr(llm_clients, "get_embeddings", lambda: embeddings)
    fake = _FakeQdrant()
    monkeypatch.setattr(db._pools, "qdrant_client", fake)
    return data_dir, fake


def _write_doc(path, paragraphs):
    # ~200-character paragraphs; with chunk_size=300 that is one chunk each.
    text = "\n\n".join(paragraph * 200 for paragraph in paragraphs)
    path.write_text(text, encoding="utf-8")


@pytest.mark.asyncio
async def test_second_document_does_not_overwrite_first(fake_env):
    data_dir, fake = fake_env
    _write_doc(data_dir / "a.md", ["a", "b", "c"])
    _write_doc(data_dir / "b.md", ["x", "y"])

    count_a = await rag.ingest_document("data/a.md")
    count_b = await rag.ingest_document("data/b.md")

    assert len(fake.points) == count_a + count_b
    assert fake.sources().count("data/a.md") == count_a
    assert fake.sources().count("data/b.md") == count_b


@pytest.mark.asyncio
async def test_reingesting_shorter_file_removes_stale_chunks(fake_env):
    data_dir, fake = fake_env
    doc = data_dir / "a.md"
    _write_doc(doc, ["a", "b", "c", "d"])
    await rag.ingest_document("data/a.md")

    _write_doc(doc, ["a"])
    count_new = await rag.ingest_document("data/a.md")

    assert len(fake.points) == count_new


@pytest.mark.asyncio
async def test_same_file_different_path_spelling_is_one_document(fake_env):
    data_dir, fake = fake_env
    _write_doc(data_dir / "a.md", ["a", "b"])

    first_count = await rag.ingest_document("data/a.md")
    second_count = await rag.ingest_document("./data/a.md")

    assert first_count == second_count
    assert len(fake.points) == first_count


# --- RAG answer cache ---


def test_cache_key_ignores_case_and_whitespace():
    assert rag._rag_cache_key("  Budget? ", "1") == rag._rag_cache_key(
        "budget?", "1"
    )


def test_cache_key_changes_with_version():
    assert rag._rag_cache_key("budget?", "1") != rag._rag_cache_key(
        "budget?", "2"
    )


@pytest.fixture
def cache_env(fake_env, monkeypatch):
    """Fake Redis plus a fake LLM that echoes the retrieved context.

    The LLM counts its calls, so a test can tell a cached answer from a
    freshly generated one.
    """
    data_dir, _ = fake_env
    monkeypatch.setattr(db._pools, "redis_client", _FakeRedis())

    async def fake_search(query, limit=3):
        del query, limit  # Unused.
        text = (data_dir / "policy.md").read_text(encoding="utf-8")
        return [{"score": 1.0, "content": text, "source": "data/policy.md"}]

    monkeypatch.setattr(rag, "search_knowledge_base", fake_search)

    calls = []

    def reply(prompt_value):
        calls.append(prompt_value)
        # The system message holds the retrieved context; echo the document.
        system_text = prompt_value.to_messages()[0].content
        return messages.AIMessage(
            content=system_text.split("Context:")[1].strip()
        )

    model = runnables.RunnableLambda(reply)
    monkeypatch.setattr(llm_clients, "get_llm", lambda: model)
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
    first = await rag.generate_rag_response("What is the budget?")
    assert first == "Budget is 500."

    doc.write_text("Budget is 900.", encoding="utf-8")
    await rag.ingest_document("data/policy.md")

    second = await rag.generate_rag_response("What is the budget?")
    assert second == "Budget is 900."
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_works_without_redis(cache_env, monkeypatch):
    data_dir, _ = cache_env
    monkeypatch.setattr(db._pools, "redis_client", None)
    (data_dir / "policy.md").write_text("Budget is 500.", encoding="utf-8")

    answer = await rag.generate_rag_response("What is the budget?")
    assert answer == "Budget is 500."
    await rag.ingest_document("data/policy.md")  # Must not fail without Redis.


# --- Path traversal protection ---


def test_accepts_file_inside_data_dir(fake_env):
    data_dir, _ = fake_env
    (data_dir / "a.md").write_text("x", encoding="utf-8")
    expected = str((data_dir / "a.md").resolve())
    assert rag.resolve_ingest_path("data/a.md") == expected


def test_accepts_file_in_subfolder(fake_env):
    data_dir, _ = fake_env
    (data_dir / "hr").mkdir()
    assert rag.resolve_ingest_path("data/hr/a.md").endswith("a.md")


def test_rejects_sibling_folder_with_same_prefix(fake_env):
    # The original bug: "data_secret" starts with "data", so startswith()
    # let it through.
    data_dir, _ = fake_env
    (data_dir.parent / "data_secret").mkdir()
    with pytest.raises(rag.UnsafePathError):
        rag.resolve_ingest_path("data_secret/passwords.md")


@pytest.mark.usefixtures("fake_env")
@pytest.mark.parametrize(
    "path", ["../outside.md", "data/../../outside.md", "data/../.env"]
)
def test_rejects_dot_dot_traversal(path):
    with pytest.raises(rag.UnsafePathError):
        rag.resolve_ingest_path(path)


@pytest.mark.usefixtures("fake_env")
def test_rejects_absolute_path_elsewhere(tmp_path):
    with pytest.raises(rag.UnsafePathError):
        rag.resolve_ingest_path(str(tmp_path / "elsewhere.md"))


@pytest.mark.usefixtures("fake_env")
def test_rejects_data_dir_itself():
    with pytest.raises(rag.UnsafePathError):
        rag.resolve_ingest_path("data")


@pytest.mark.usefixtures("fake_env")
@pytest.mark.skipif(
    sys.platform != "win32", reason="Windows paths are case-insensitive"
)
def test_accepts_different_letter_case_on_windows():
    assert rag.resolve_ingest_path("DATA/a.md").lower().endswith("a.md")


@pytest.mark.usefixtures("fake_env")
def test_error_message_does_not_leak_server_path(tmp_path):
    with pytest.raises(rag.UnsafePathError) as exc:
        rag.resolve_ingest_path("../outside.md")
    assert str(tmp_path) not in str(exc.value)


@pytest.mark.asyncio
async def test_ingest_document_refuses_unsafe_path(fake_env):
    data_dir, fake = fake_env
    secret = data_dir.parent / "data_secret"
    secret.mkdir()
    (secret / "passwords.md").write_text("hunter2", encoding="utf-8")

    with pytest.raises(rag.UnsafePathError):
        await rag.ingest_document("data_secret/passwords.md")
    assert not fake.points


@pytest.mark.usefixtures("fake_env")
@pytest.mark.asyncio
async def test_ingest_route_returns_400_for_unsafe_path():
    request = schemas.IngestRequest(file_path="../outside.md")
    with pytest.raises(fastapi.HTTPException) as exc:
        await api_router.ingest_rag_document(request)
    assert exc.value.status_code == 400


@pytest.mark.usefixtures("fake_env")
@pytest.mark.asyncio
async def test_ingest_route_returns_404_for_missing_file():
    request = schemas.IngestRequest(file_path="data/missing.md")
    with pytest.raises(fastapi.HTTPException) as exc:
        await api_router.ingest_rag_document(request)
    assert exc.value.status_code == 404


# --- Blocking work runs off the event loop ---


class _SlowEmbeddings:
    """Blocks its thread like a real CPU-bound embedding model."""

    def embed_documents(self, texts):
        time.sleep(0.3)
        return [[0.0] * 384 for _ in texts]

    def embed_query(self, query):
        del query  # Unused.
        time.sleep(0.3)
        return [0.0] * 384


async def _count_ticks(stop):
    """Counts how often the event loop gets to run while `stop` is unset."""
    ticks = 0
    while not stop.is_set():
        await asyncio.sleep(0.01)
        ticks += 1
    return ticks


@pytest.mark.asyncio
async def test_ingest_does_not_block_other_requests(fake_env, monkeypatch):
    data_dir, _ = fake_env
    embeddings = _SlowEmbeddings()
    monkeypatch.setattr(llm_clients, "get_embeddings", lambda: embeddings)
    _write_doc(data_dir / "a.md", ["a", "b"])

    stop = asyncio.Event()
    ticker = asyncio.create_task(_count_ticks(stop))
    await rag.ingest_document("data/a.md")
    stop.set()

    # With the 0.3 s of embedding on the event loop, the ticker would be
    # frozen (0-1 ticks). In a worker thread it keeps running.
    assert await ticker >= 10


class _FakeQueryResponse:
    points = []


class _FakeQdrantQuery:
    async def query_points(self, collection_name, query, limit):
        del collection_name, query, limit  # Unused.
        return _FakeQueryResponse()


@pytest.mark.asyncio
async def test_search_does_not_block_other_requests(monkeypatch):
    embeddings = _SlowEmbeddings()
    monkeypatch.setattr(llm_clients, "get_embeddings", lambda: embeddings)
    monkeypatch.setattr(db._pools, "qdrant_client", _FakeQdrantQuery())

    stop = asyncio.Event()
    ticker = asyncio.create_task(_count_ticks(stop))
    await rag.search_knowledge_base("budget")
    stop.set()

    assert await ticker >= 10
