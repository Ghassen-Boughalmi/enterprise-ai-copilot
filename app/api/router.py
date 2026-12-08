"""API routes for RAG retrieval/generation and the multi-agent chat pipeline.
Route handlers stay thin — all real logic lives in app.services and app.agents."""

import logging
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException
from app.core.security import AdminUser, CurrentUser, Principal
from app.services.rag import UnsafePathError, ingest_document, search_knowledge_base, generate_rag_response
from app.agents import orchestrator
from app.api.schemas import (
    IngestRequest, IngestResponse,
    SearchRequest, SearchResponse, SearchResult,
    GenerateResponse,
    ChatRequest, ChatResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/rag", tags=["RAG"])


def internal_error(action: str) -> HTTPException:
    """Builds the 500 response for an unexpected failure. Call it from inside an
    `except` block: the full exception is logged with a short reference ID, while
    the client only gets a generic message plus that ID. Raw exception text can
    reveal internals (table/column names, LLM provider and model, file paths)."""
    error_id = uuid4().hex[:8]
    logger.exception("%s failed (error_id=%s)", action, error_id)
    return HTTPException(
        status_code=500,
        detail=f"{action} failed due to an internal error. Please try again. (reference: {error_id})",
    )


def memory_thread_key(user: Principal, thread_id: UUID) -> str:
    """Key under which LangGraph stores a conversation in Redis. Prefixing it with
    the user's ID keeps threads private: another user sending the same thread_id
    gets a different key, so they can never read or extend someone else's history."""
    return f"{user.user_id}:{thread_id}"


@router.post("/ingest", response_model=IngestResponse)
async def ingest_rag_document(payload: IngestRequest, _admin: AdminUser):
    """Chunks a document and upserts its embeddings into the Qdrant collection.
    Admin only: it changes the knowledge base every user's answers come from."""
    try:
        chunks_count = await ingest_document(payload.file_path)
        return IngestResponse(status="success", file_path=payload.file_path, chunks_ingested=chunks_count)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except UnsafePathError as e:
        # Rejected file_path (outside the data directory): the client's fault, not ours.
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:  # noqa: BLE001 — intentional catch-all at API boundary, logged in internal_error
        raise internal_error("Ingestion") from e


@router.post("/search", response_model=SearchResponse)
async def search_rag(payload: SearchRequest, _user: CurrentUser):
    """Returns the top-N semantically similar document chunks for a query, with no LLM step."""
    try:
        raw_results = await search_knowledge_base(payload.query, payload.limit)
        results = [SearchResult(**r) for r in raw_results]
        return SearchResponse(query=payload.query, results=results)
    except Exception as e:  # noqa: BLE001 — intentional catch-all at API boundary, logged in internal_error
        raise internal_error("Search") from e


@router.post("/generate", response_model=GenerateResponse)
async def generate_rag(payload: SearchRequest, _user: CurrentUser):
    """Direct RAG: retrieve context + generate an answer, bypassing the agent router.
    Useful for testing retrieval quality in isolation from routing/memory."""
    try:
        answer = await generate_rag_response(payload.query)
        return GenerateResponse(query=payload.query, answer=answer)
    except Exception as e:  # noqa: BLE001 — intentional catch-all at API boundary, logged in internal_error
        raise internal_error("Generation") from e


@router.post("/chat", response_model=ChatResponse)
async def chat_with_copilot(payload: ChatRequest, user: CurrentUser):
    """Main entry point: runs the full LangGraph pipeline (contextualize → route →
    rag/analytics/general) with Redis-backed memory scoped to the caller and thread_id.
    Without a thread_id a new conversation is started under a fresh random ID."""
    if orchestrator.agent_app is None:
        raise HTTPException(status_code=503, detail="Agent not yet initialized. Try again shortly.")
    thread_id = payload.thread_id or uuid4()
    try:
        config = {"configurable": {"thread_id": memory_thread_key(user, thread_id)}}
        result = await orchestrator.agent_app.ainvoke({"question": payload.message}, config=config)
        return ChatResponse(query=payload.message, response=result["response"], thread_id=str(thread_id))
    except Exception as e:  # noqa: BLE001 — intentional catch-all at API boundary, logged in internal_error
        raise internal_error("Chat") from e