from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from app.services.rag import ingest_document, search_knowledge_base, generate_rag_response
from app.agents import orchestrator

router = APIRouter(prefix="/rag", tags=["RAG"])


class IngestRequest(BaseModel):
    file_path: str = Field(default="data/company_policy.md", description="Path to the document to ingest")


class IngestResponse(BaseModel):
    status: str
    file_path: str
    chunks_ingested: int


class SearchRequest(BaseModel):
    query: str
    limit: int = Field(default=3, ge=1, le=20)


class SearchResult(BaseModel):
    score: float | None
    content: str
    source: str


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


class GenerateResponse(BaseModel):
    query: str
    answer: str


class ChatRequest(BaseModel):
    message: str
    thread_id: str = Field(default="default", description="Conversation thread identifier for memory")


class ChatResponse(BaseModel):
    query: str
    response: str
    thread_id: str


@router.post("/ingest", response_model=IngestResponse)
async def ingest_rag_document(payload: IngestRequest):
    try:
        chunks_count = await ingest_document(payload.file_path)
        return IngestResponse(status="success", file_path=payload.file_path, chunks_ingested=chunks_count)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")


@router.post("/search", response_model=SearchResponse)
async def search_rag(payload: SearchRequest):
    try:
        results = await search_knowledge_base(payload.query, payload.limit)
        return SearchResponse(query=payload.query, results=results)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")


@router.post("/generate", response_model=GenerateResponse)
async def generate_rag(payload: SearchRequest):
    try:
        answer = await generate_rag_response(payload.query)
        return GenerateResponse(query=payload.query, answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")


@router.post("/chat", response_model=ChatResponse)
async def chat_with_copilot(payload: ChatRequest):
    if orchestrator.agent_app is None:
        raise HTTPException(status_code=503, detail="Agent not yet initialized. Try again shortly.")
    try:
        config = {"configurable": {"thread_id": payload.thread_id}}
        result = await orchestrator.agent_app.ainvoke({"question": payload.message}, config=config)
        return ChatResponse(query=payload.message, response=result["response"], thread_id=payload.thread_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))