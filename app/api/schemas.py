"""Request and response models for the `/rag` API routes.

Kept apart from the route handlers so those stay focused on behaviour.
"""

import uuid

import pydantic


class IngestRequest(pydantic.BaseModel):
    """A request to (re-)ingest one document."""

    file_path: str = pydantic.Field(
        default="data/company_policy.md",
        description="Path to the document to ingest",
    )


class IngestResponse(pydantic.BaseModel):
    """The result of ingesting a document."""

    status: str
    file_path: str
    chunks_ingested: int


class SearchRequest(pydantic.BaseModel):
    """A semantic search (or direct RAG) request."""

    query: str
    limit: int = pydantic.Field(default=3, ge=1, le=20)


class SearchResult(pydantic.BaseModel):
    """One matching document chunk."""

    score: float | None
    content: str
    source: str


class SearchResponse(pydantic.BaseModel):
    """The chunks most similar to a query, best first."""

    query: str
    results: list[SearchResult]


class GenerateResponse(pydantic.BaseModel):
    """A direct RAG answer."""

    query: str
    answer: str


class ChatRequest(pydantic.BaseModel):
    """A chat message, optionally continuing an earlier conversation."""

    message: str
    thread_id: uuid.UUID | None = pydantic.Field(
        default=None,
        description=(
            "Conversation to continue. Omit it to start a new conversation: "
            "the server generates a random ID and returns it in the "
            "response. Threads are private to the API key's user, so another "
            "user cannot continue them."
        ),
    )


class ChatResponse(pydantic.BaseModel):
    """The assistant's reply and the conversation it belongs to."""

    query: str
    response: str
    thread_id: str
