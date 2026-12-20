"""Retrieval-augmented generation (RAG) over the company's documents.

Documents from the `data/` directory are split into chunks, embedded and
stored in Qdrant. Questions are answered from the most similar chunks, and
answers are cached in Redis until the documents change.

Typical usage example:

  await rag.init_qdrant_collection()
  await rag.ingest_document("data/company_policy.md")
  answer = await rag.generate_rag_response("What is the hardware budget?")
"""

import asyncio
import hashlib
import logging
import os
from typing import Any
import uuid

from langchain_community import document_loaders
from langchain_core import documents
from langchain_core import prompts
import langchain_text_splitters
from qdrant_client import models as qdrant_models

from app.core import db
from app.services import llm_clients

_LOGGER = logging.getLogger(__name__)

COLLECTION_NAME = "enterprise_knowledge"

# Only files inside this directory may be ingested (path traversal guard).
ALLOWED_DATA_DIR = os.path.abspath("data")

# Fixed namespace for deterministic chunk IDs. Never change it: every stored
# point's ID derives from it, so changing it would orphan existing chunks.
_CHUNK_ID_NAMESPACE = uuid.uuid5(
    uuid.NAMESPACE_URL, "enterprise-ai-copilot/rag-chunks"
)

_CHUNK_SIZE = 300
_CHUNK_OVERLAP = 50
_RETRIEVED_CHUNKS = 3

# Redis counter that is part of every RAG cache key. Bumping it on ingest
# makes all previously cached answers unreachable at once (they then expire
# via TTL), which is O(1) and avoids scanning/deleting individual keys.
RAG_CACHE_VERSION_KEY = "rag_cache:version"
RAG_CACHE_TTL_SECONDS = 3600

SYSTEM_PROMPT = """\
You are an Enterprise AI Co-Pilot. Answer the user's question accurately \
based strictly on the provided context.
If the context does not contain enough information, say you don't know \
based on internal policies.

Context:
{context}
"""

# Added after the documents when the agent has working memory for the caller.
MEMORY_SECTION = """
{memory}

Company facts and policies must come only from the context, never from the \
user facts or past chats.
"""


class UnsafePathError(ValueError):
    """A requested document path lies outside the allowed data directory."""


def normalize_source(full_path: str) -> str:
    r"""Returns the canonical name of a document.

    The name is the path relative to the working directory, with forward
    slashes, so "data/x.md", "./data/x.md" and "data\x.md" all map to the
    same name and the same file always gets the same chunk IDs.

    Args:
        full_path: Path to the document.
    """
    return os.path.relpath(full_path).replace(os.sep, "/")


def chunk_id(source: str, index: int) -> str:
    """Returns a deterministic, globally unique Qdrant point ID for a chunk.

    A per-document UUID (instead of a plain 1, 2, 3 counter) stops one
    document's chunks from overwriting another's in the shared collection.

    Args:
        source: The document's canonical name, from `normalize_source`.
        index: The chunk's position within the document.
    """
    return str(uuid.uuid5(_CHUNK_ID_NAMESPACE, f"{source}#{index}"))


def resolve_ingest_path(file_path: str) -> str:
    r"""Resolves a requested document path, refusing paths outside the data dir.

    A plain `startswith` check is not enough: "C:\app\data_secret\x" starts
    with "C:\app\data" but is outside it. Whole path components are compared
    instead, after resolving "..", symlinks and (on Windows) letter case.

    Args:
        file_path: The path as requested by the API caller.

    Returns:
        The real absolute path.

    Raises:
        UnsafePathError: The path is not a file inside ALLOWED_DATA_DIR. The
          message does not reveal the server's directory layout.
    """
    full_path = os.path.realpath(file_path)
    full_compare = os.path.normcase(full_path)
    allowed_compare = os.path.normcase(os.path.realpath(ALLOWED_DATA_DIR))
    try:
        common = os.path.commonpath([full_compare, allowed_compare])
    except ValueError:
        # Raised on Windows when the paths are on different drives.
        common = ""
    if common != allowed_compare or full_compare == allowed_compare:
        raise UnsafePathError(
            "file_path must point to a file inside the 'data' directory"
        )
    return full_path


async def ensure_collection(name: str) -> bool:
    """Creates a Qdrant collection sized for the app's embedding model.

    Returns:
        True if it was created, False if it already existed.
    """
    client = db.get_qdrant_client()
    if await client.collection_exists(name):
        return False
    await client.create_collection(
        collection_name=name,
        vectors_config=qdrant_models.VectorParams(
            size=llm_clients.EMBEDDING_DIMENSIONS,
            distance=qdrant_models.Distance.COSINE,
        ),
    )
    _LOGGER.info("Created Qdrant collection %r", name)
    return True


async def init_qdrant_collection() -> None:
    """Creates the document collection if it does not exist yet."""
    await ensure_collection(COLLECTION_NAME)


def embed_query(query: str) -> list[float]:
    """Embeds a search query (blocking; call via asyncio.to_thread)."""
    return llm_clients.get_embeddings().embed_query(query)


def _load_chunks(full_path: str) -> list[documents.Document]:
    """Loads and chunks a text document (blocking; use asyncio.to_thread)."""
    loader = document_loaders.TextLoader(full_path, encoding="utf-8")
    splitter = langchain_text_splitters.RecursiveCharacterTextSplitter(
        chunk_size=_CHUNK_SIZE, chunk_overlap=_CHUNK_OVERLAP
    )
    return splitter.split_documents(loader.load())


def _build_points(
    source: str, chunks: list[documents.Document]
) -> list[qdrant_models.PointStruct]:
    """Embeds chunks as Qdrant points (blocking; use asyncio.to_thread)."""
    texts = [chunk.page_content for chunk in chunks]
    vectors = llm_clients.get_embeddings().embed_documents(texts)
    return [
        qdrant_models.PointStruct(
            id=chunk_id(source, index),
            vector=vector,
            payload={"content": text, "source": source},
        )
        for index, (text, vector) in enumerate(zip(texts, vectors, strict=True))
    ]


async def _replace_document_points(
    source: str, points: list[qdrant_models.PointStruct]
) -> None:
    """Replaces all stored chunks of one document with `points`.

    Deleting first matters when a re-ingested file got shorter: otherwise its
    old trailing chunks would stay in the index and keep showing up.
    """
    client = db.get_qdrant_client()
    source_filter = qdrant_models.Filter(
        must=[
            qdrant_models.FieldCondition(
                key="source", match=qdrant_models.MatchValue(value=source)
            )
        ]
    )
    await client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=qdrant_models.FilterSelector(filter=source_filter),
    )
    await client.upsert(collection_name=COLLECTION_NAME, points=points)


async def ingest_document(file_path: str) -> int:
    """Loads, chunks, embeds and stores a document in Qdrant.

    Re-ingesting a document replaces its previous chunks, and invalidates
    every cached RAG answer.

    Args:
        file_path: Path to a text file inside ALLOWED_DATA_DIR.

    Returns:
        The number of chunks stored.

    Raises:
        UnsafePathError: The path is outside ALLOWED_DATA_DIR.
        FileNotFoundError: No file exists at the path.
    """
    full_path = resolve_ingest_path(file_path)
    if not os.path.isfile(full_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # File reading, chunking and embedding are blocking CPU/disk work: run
    # them in a worker thread so other requests are served meanwhile.
    chunks = await asyncio.to_thread(_load_chunks, full_path)
    source = normalize_source(full_path)
    points = await asyncio.to_thread(_build_points, source, chunks)
    await _replace_document_points(source, points)
    await invalidate_rag_cache()

    _LOGGER.info("Ingested %d chunks from %s", len(points), source)
    return len(points)


async def search_knowledge_base(
    query: str, limit: int = _RETRIEVED_CHUNKS
) -> list[dict[str, Any]]:
    """Finds the document chunks most similar to a query.

    Args:
        query: The search text.
        limit: Maximum number of chunks to return.

    Returns:
        Up to `limit` dicts with keys "score", "content" and "source", most
        similar first.
    """
    query_vector = await asyncio.to_thread(embed_query, query)
    response = await db.get_qdrant_client().query_points(
        collection_name=COLLECTION_NAME, query=query_vector, limit=limit
    )
    results = []
    for point in response.points:
        payload = point.payload or {}
        results.append(
            {
                "score": point.score,
                "content": payload.get("content", ""),
                "source": payload.get("source", ""),
            }
        )
    return results


def _rag_cache_key(query: str, version: str, memory_text: str = "") -> str:
    """Returns the cache key of a query under a knowledge-base version.

    Keys ignore letter case and surrounding whitespace. The working memory is
    part of the key: the cache is shared by all users, so an answer written
    with one user's memory must never be served to another.
    """
    normalized = query.strip().lower()
    if memory_text:
        normalized = f"{normalized}\n{memory_text}"
    digest = hashlib.sha256(normalized.encode()).hexdigest()
    return f"rag_cache:v{version}:{digest}"


async def invalidate_rag_cache() -> None:
    """Marks every cached RAG answer as stale.

    Call after any change to the documents in Qdrant. Does nothing when Redis
    is not connected.
    """
    redis_client = db.get_optional_redis_client()
    if redis_client is not None:
        await redis_client.incr(RAG_CACHE_VERSION_KEY)


async def _answer_from_documents(query: str, memory_text: str) -> str:
    """Retrieves context for a query and asks the LLM to answer from it."""
    results = await search_knowledge_base(query=query)
    if not results:
        return "No relevant internal policy documents were found."
    context_text = "\n\n---\n\n".join(item["content"] for item in results)
    prompt = prompts.ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT + (MEMORY_SECTION if memory_text else "")),
            ("human", "{question}"),
        ]
    )
    chain = prompt | llm_clients.get_llm()
    response = await chain.ainvoke(
        {"context": context_text, "question": query, "memory": memory_text}
    )
    return str(response.content)


async def generate_rag_response(query: str, memory_text: str = "") -> str:
    """Answers a question from the company's documents.

    Answers are cached in Redis for an hour per question (ignoring case and
    surrounding whitespace), and invalidated whenever documents are ingested,
    so they never outlive the documents they were based on. Without Redis,
    every call generates a fresh answer.

    Args:
        query: The user's question.
        memory_text: The caller's working memory, from `app.services.memory`.

    Returns:
        The answer text.
    """
    redis_client = db.get_optional_redis_client()
    if redis_client is None:
        return await _answer_from_documents(query, memory_text)

    # Read the version once, before retrieval: if an ingest happens while this
    # answer is being generated, it is stored under the old version and never
    # served afterwards.
    version = await redis_client.get(RAG_CACHE_VERSION_KEY) or "0"
    cache_key = _rag_cache_key(query, version, memory_text)
    cached = await redis_client.get(cache_key)
    if cached:
        return cached

    answer = await _answer_from_documents(query, memory_text)
    await redis_client.set(cache_key, answer, ex=RAG_CACHE_TTL_SECONDS)
    return answer
