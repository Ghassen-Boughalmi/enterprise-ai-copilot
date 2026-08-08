import logging

from fastapi import APIRouter, HTTPException
from app.services.rag import ingest_document, search_knowledge_base, generate_rag_response
from app.agents import orchestrator
from app.api.schemas import (
    IngestRequest, IngestResponse,
    SearchRequest, SearchResponse,
    GenerateResponse,
    ChatRequest, ChatResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/rag", tags=["RAG"])


@router.post("/ingest", response_model=IngestResponse)
async def ingest_rag_document(payload: IngestRequest):
    try:
        chunks_count = await ingest_document(payload.file_path)
        return IngestResponse(status="success", file_path=payload.file_path, chunks_ingested=chunks_count)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:  # noqa: BLE001 — intentional catch-all at API boundary, logged above
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")


@router.post("/search", response_model=SearchResponse)
async def search_rag(payload: SearchRequest):
    try:
        results = await search_knowledge_base(payload.query, payload.limit)
        return SearchResponse(query=payload.query, results=results)
    except Exception as e:  # noqa: BLE001 — intentional catch-all at API boundary, logged above
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")


@router.post("/generate", response_model=GenerateResponse)
async def generate_rag(payload: SearchRequest):
    try:
        answer = await generate_rag_response(payload.query)
        return GenerateResponse(query=payload.query, answer=answer)
    except Exception as e:  # noqa: BLE001 — intentional catch-all at API boundary, logged above
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")


@router.post("/chat", response_model=ChatResponse)
async def chat_with_copilot(payload: ChatRequest):
    if orchestrator.agent_app is None:
        raise HTTPException(status_code=503, detail="Agent not yet initialized. Try again shortly.")
    try:
        config = {"configurable": {"thread_id": payload.thread_id}}
        result = await orchestrator.agent_app.ainvoke({"question": payload.message}, config=config)
        return ChatResponse(query=payload.message, response=result["response"], thread_id=payload.thread_id)
    except Exception as e:  # noqa: BLE001 — intentional catch-all at API boundary, logged above
        logger.exception("Chat pipeline failed")
        raise HTTPException(status_code=500, detail=str(e))