"""Pydantic request/response models for the /rag API routes.
Kept separate from router.py so route handlers stay focused on behavior,
not data shape definitions."""

from pydantic import BaseModel, Field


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