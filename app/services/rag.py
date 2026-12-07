import hashlib
import os
import uuid

from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.config import settings
from app.core.db import db_pools

# Name for our vector collection in Qdrant
COLLECTION_NAME = "enterprise_knowledge"

# Restrict document ingestion to this directory only (prevents path traversal)
ALLOWED_DATA_DIR = os.path.abspath("data")

# Fixed namespace for deterministic chunk IDs. Never change it: every stored
# point's ID is derived from it, so changing it would orphan existing chunks.
_CHUNK_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "enterprise-ai-copilot/rag-chunks")


def normalize_source(full_path: str) -> str:
    """Canonical name for a document: its path relative to the working directory,
    with forward slashes. "data/x.md", "./data/x.md" and "data\\x.md" all map to the
    same name, so the same file always gets the same chunk IDs."""
    return os.path.relpath(full_path).replace(os.sep, "/")


def chunk_id(source: str, index: int) -> str:
    """Deterministic, globally unique Qdrant point ID for chunk `index` of `source`.
    Using a per-document UUID (instead of a plain 1, 2, 3 counter) stops one
    document's chunks from overwriting another's in the shared collection."""
    return str(uuid.uuid5(_CHUNK_ID_NAMESPACE, f"{source}#{index}"))


class UnsafePathError(ValueError):
    """Raised when a requested document path is outside ALLOWED_DATA_DIR."""


def resolve_ingest_path(file_path: str) -> str:
    """Returns the real absolute path of `file_path` if it lies inside
    ALLOWED_DATA_DIR, otherwise raises UnsafePathError (path traversal protection).

    A plain `startswith` check is not enough: "C:\\app\\data_secret\\x" starts with
    "C:\\app\\data" but is outside it. Instead we compare whole path components with
    os.path.commonpath, after resolving "..", symlinks and (on Windows) letter case."""
    full_path = os.path.realpath(file_path)
    full_cmp = os.path.normcase(full_path)
    allowed_cmp = os.path.normcase(os.path.realpath(ALLOWED_DATA_DIR))
    try:
        common = os.path.commonpath([full_cmp, allowed_cmp])
    except ValueError:
        # Raised on Windows when the paths are on different drives (e.g. D:\ vs C:\).
        common = ""
    if common != allowed_cmp or full_cmp == allowed_cmp:
        # Don't echo the server's absolute directory back to the API caller.
        raise UnsafePathError("file_path must point to a file inside the 'data' directory")
    return full_path


# Use local fast embeddings (runs on CPU without requiring an OpenAI API key)
embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

# Full-quality LLM for generation (answers, summaries — needs real reasoning)
llm = ChatGroq(model=settings.LLM_MODEL, temperature=0, api_key=SecretStr(settings.GROQ_API_KEY))

# Cheaper/faster LLM for lightweight tasks (classification, rewriting, SQL generation)
# reasoning_effort="low": gpt-oss models "think" before answering, and those hidden
# reasoning tokens count against max_tokens. At the default effort they used up to
# the full 300-token budget, leaving the visible answer cut off or empty (which then
# crashed the router). "low" averaged ~60 tokens with the same routing accuracy.
# max_tokens is only a ceiling against runaway generations (you pay for tokens used,
# not for the limit). 300 was still occasionally hit when the model went in circles
# while reasoning about a follow-up rewrite, so it allows 1000.
fast_llm = ChatGroq(
    model=settings.FAST_LLM_MODEL,
    temperature=0,
    max_tokens=1000,
    reasoning_effort="low",
    api_key=SecretStr(settings.GROQ_API_KEY),
)

SYSTEM_PROMPT = """You are an Enterprise AI Co-Pilot. Answer the user's question accurately based strictly on the provided context.
If the context does not contain enough information, say you don't know based on internal policies.

Context:
{context}
"""


async def init_qdrant_collection():
    """Ensures the Qdrant vector collection exists."""
    assert db_pools.qdrant_client is not None, "Qdrant client not initialized"
    client = db_pools.qdrant_client
    collections = await client.get_collections()
    collection_names = [c.name for c in collections.collections]

    if COLLECTION_NAME not in collection_names:
        # BAAI/bge-small-en-v1.5 produces 384-dimensional vectors
        await client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE)
        )
        print(f"📦 Created Qdrant collection: '{COLLECTION_NAME}'")


async def ingest_document(file_path: str) -> int:
    """Loads a document, chunks it, generates embeddings, and uploads to Qdrant.
    file_path must resolve inside ALLOWED_DATA_DIR to prevent path traversal."""
    full_path = resolve_ingest_path(file_path)

    if not os.path.isfile(full_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # 1. Load Document
    loader = TextLoader(full_path, encoding="utf-8")
    docs = loader.load()

    # 2. Chunk Document into Overlapping Windows
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(docs)
    print(f"📄 Split {file_path} into {len(chunks)} chunks.")

    # 3. Generate Embeddings & Prepare Qdrant Points
    source = normalize_source(full_path)
    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings.embed_documents(texts)

    points = []
    for idx, (text, vector) in enumerate(zip(texts, vectors)):
        points.append(
            PointStruct(
                id=chunk_id(source, idx),
                vector=vector,
                payload={"content": text, "source": source}
            )
        )

    # 4. Remove this document's previous chunks, then upsert the new ones.
    # Deleting first matters when a re-ingested file got shorter: otherwise its
    # old trailing chunks would stay in the index and keep showing up in search.
    assert db_pools.qdrant_client is not None, "Qdrant client not initialized"
    await db_pools.qdrant_client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=FilterSelector(
            filter=Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])
        ),
    )
    await db_pools.qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    # 5. The knowledge base changed, so every cached RAG answer may now be stale.
    await invalidate_rag_cache()

    print(f"✅ Successfully ingested {len(points)} vector chunks into Qdrant!")
    return len(points)


async def search_knowledge_base(query: str, limit: int = 3) -> list[dict]:
    """Searches Qdrant for the most contextually relevant document chunks."""
    query_vector = embeddings.embed_query(query)

    assert db_pools.qdrant_client is not None, "Qdrant client not initialized"
    response = await db_pools.qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit
    )

    results = []
    for point in response.points:
        payload = point.payload or {}
        results.append({
            "score": point.score,
            "content": payload.get("content", ""),
            "source": payload.get("source", "")
        })
    return results


# Redis counter that is part of every RAG cache key. Bumping it on ingest makes
# all previously cached answers unreachable at once (they then expire via TTL),
# which is O(1) and avoids scanning/deleting individual keys.
RAG_CACHE_VERSION_KEY = "rag_cache:version"
RAG_CACHE_TTL_SECONDS = 3600


def _rag_cache_key(query: str, version: str) -> str:
    """Cache key for a query under a given knowledge-base version.
    Case- and surrounding-whitespace-insensitive."""
    normalized = query.strip().lower()
    digest = hashlib.sha256(normalized.encode()).hexdigest()
    return f"rag_cache:v{version}:{digest}"


async def _current_cache_version() -> str:
    """Reads the knowledge-base version; "0" until the first ingest bumps it."""
    assert db_pools.redis_client is not None
    return await db_pools.redis_client.get(RAG_CACHE_VERSION_KEY) or "0"


async def invalidate_rag_cache() -> None:
    """Marks every cached RAG answer as stale. Call after any change to the
    documents in Qdrant (ingest, re-ingest, delete)."""
    if db_pools.redis_client is not None:
        await db_pools.redis_client.incr(RAG_CACHE_VERSION_KEY)


async def generate_rag_response(query: str) -> str:
    """Retrieves context and generates a natural-language answer using the LLM.
    Caches identical (case/whitespace-insensitive) queries in Redis for 1 hour
    to avoid paying for repeated LLM calls on the same question. The cache is
    invalidated whenever documents are ingested, so answers never outlive the
    documents they were based on."""
    cache_key = None
    if db_pools.redis_client is not None:
        # Read the version once, before retrieval: if an ingest happens while this
        # answer is being generated, it gets stored under the old version and is
        # never served afterwards.
        cache_key = _rag_cache_key(query, await _current_cache_version())
        cached = await db_pools.redis_client.get(cache_key)
        if cached:
            return cached

    results = await search_knowledge_base(query=query, limit=3)

    if not results:
        return "No relevant internal policy documents were found."

    context_text = "\n\n---\n\n".join([item["content"] for item in results])

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}")
    ])

    chain = prompt | llm
    response = await chain.ainvoke({"context": context_text, "question": query})
    answer = str(response.content)

    if db_pools.redis_client is not None and cache_key is not None:
        await db_pools.redis_client.set(cache_key, answer, ex=RAG_CACHE_TTL_SECONDS)

    return answer