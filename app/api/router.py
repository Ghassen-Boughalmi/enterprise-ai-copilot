"""HTTP routes for document ingestion, search, RAG and the chat agent.

Route handlers stay thin: the real logic lives in `app.services` and
`app.agents`. Every route needs an API key (see `app.core.security`);
ingestion needs an admin key.
"""

import logging
import uuid

import fastapi
from langchain_core import runnables

from app.agents import orchestrator
from app.api import schemas
from app.core import security
from app.services import memory
from app.services import rag

_LOGGER = logging.getLogger(__name__)

router = fastapi.APIRouter(prefix="/rag", tags=["RAG"])


def internal_error(action: str) -> fastapi.HTTPException:
    """Builds the 500 response for an unexpected failure.

    Call it from inside an `except` block: the full exception is logged with a
    short reference ID, while the client only gets a generic message and that
    ID. Raw exception text can reveal internals (table and column names, the
    LLM provider and model, file paths).

    Args:
        action: What failed, e.g. "Chat"; starts the client message.

    Returns:
        The exception to raise.
    """
    error_id = uuid.uuid4().hex[:8]
    _LOGGER.exception("%s failed (error_id=%s)", action, error_id)
    return fastapi.HTTPException(
        status_code=500,
        detail=(
            f"{action} failed due to an internal error. Please try again. "
            f"(reference: {error_id})"
        ),
    )


def memory_thread_key(user: security.Principal, thread_id: uuid.UUID) -> str:
    """Returns the key under which a conversation is stored in Redis.

    Prefixing the user's ID keeps threads private: another user sending the
    same thread_id gets a different key, so they can never read or extend
    someone else's history.
    """
    return f"{user.user_id}:{thread_id}"


@router.post(
    "/ingest",
    response_model=schemas.IngestResponse,
    dependencies=[fastapi.Depends(security.require_admin)],
)
async def ingest_rag_document(
    payload: schemas.IngestRequest,
) -> schemas.IngestResponse:
    """Chunks a document and stores its embeddings (admin only).

    Admin only because it changes the knowledge base every user's answers
    come from.

    Raises:
        fastapi.HTTPException: 400 for a path outside the data directory, 404
          for a missing file, 500 for anything else.
    """
    try:
        chunks_count = await rag.ingest_document(payload.file_path)
    except rag.UnsafePathError as e:
        raise fastapi.HTTPException(status_code=400, detail=str(e)) from e
    except FileNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e)) from e
    # API boundary: log the failure and return a generic 500.
    except Exception as e:  # pylint: disable=broad-exception-caught
        raise internal_error("Ingestion") from e
    return schemas.IngestResponse(
        status="success",
        file_path=payload.file_path,
        chunks_ingested=chunks_count,
    )


@router.post(
    "/search",
    response_model=schemas.SearchResponse,
    dependencies=[fastapi.Depends(security.get_current_user)],
)
async def search_rag(payload: schemas.SearchRequest) -> schemas.SearchResponse:
    """Returns the document chunks most similar to a query, with no LLM step.

    Raises:
        fastapi.HTTPException: 500 if the search fails.
    """
    try:
        raw_results = await rag.search_knowledge_base(
            payload.query, payload.limit
        )
    # API boundary: log the failure and return a generic 500.
    except Exception as e:  # pylint: disable=broad-exception-caught
        raise internal_error("Search") from e
    return schemas.SearchResponse(
        query=payload.query,
        results=[schemas.SearchResult(**result) for result in raw_results],
    )


@router.post(
    "/generate",
    response_model=schemas.GenerateResponse,
    dependencies=[fastapi.Depends(security.get_current_user)],
)
async def generate_rag(
    payload: schemas.SearchRequest,
) -> schemas.GenerateResponse:
    """Answers from the documents directly, bypassing the agent and memory.

    Useful for testing retrieval quality in isolation from routing.

    Raises:
        fastapi.HTTPException: 500 if generation fails.
    """
    try:
        answer = await rag.generate_rag_response(payload.query)
    # API boundary: log the failure and return a generic 500.
    except Exception as e:  # pylint: disable=broad-exception-caught
        raise internal_error("Generation") from e
    return schemas.GenerateResponse(query=payload.query, answer=answer)


@router.post("/chat", response_model=schemas.ChatResponse)
async def chat_with_copilot(
    payload: schemas.ChatRequest,
    user: security.CurrentUser,
    background_tasks: fastapi.BackgroundTasks,
) -> schemas.ChatResponse:
    """Runs the full agent with memory private to the caller and thread.

    Without a thread_id a new conversation starts under a fresh random ID. The
    chat is saved to long-term memory after the reply has been sent.

    Raises:
        fastapi.HTTPException: 503 before the agent is initialized, 500 if
          the agent fails.
    """
    agent_app = orchestrator.get_agent_app()
    if agent_app is None:
        raise fastapi.HTTPException(
            status_code=503,
            detail="Agent not yet initialized. Try again shortly.",
        )
    thread_id = payload.thread_id or uuid.uuid4()
    caller = memory.Caller(
        user_id=user.user_id, thread_id=str(thread_id), is_admin=user.is_admin
    )
    # The role comes from the authenticated key, not from the request body;
    # the agent uses it to decide who may see salaries.
    config: runnables.RunnableConfig = {
        "configurable": {
            "thread_id": memory_thread_key(user, thread_id),
            orchestrator.USER_ROLE_KEY: user.role,
            orchestrator.CALLER_KEY: caller,
        }
    }
    try:
        result = await agent_app.ainvoke(
            {"question": payload.message}, config=config
        )
    # API boundary: log the failure and return a generic 500.
    except Exception as e:  # pylint: disable=broad-exception-caught
        raise internal_error("Chat") from e
    # Database answers go stale and can contain salaries: remember only that
    # the question was asked.
    from_database = result.get("intent") == "analytics"
    background_tasks.add_task(
        memory.remember_turn,
        caller,
        payload.message,
        None if from_database else result["response"],
    )
    return schemas.ChatResponse(
        query=payload.message,
        response=result["response"],
        thread_id=str(thread_id),
    )
