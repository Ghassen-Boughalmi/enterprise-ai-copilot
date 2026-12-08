#!/usr/bin/env python3
"""FastAPI application entry point.

Startup opens the database pools, makes sure the Qdrant collection exists and
compiles the agent; shutdown closes the connections.

Typical usage:

  python -m app.main          # Development server with auto-reload.
  uvicorn app.main:app        # Any ASGI server.
"""

from collections.abc import AsyncIterator
import contextlib
import logging

import fastapi
import uvicorn

from app.agents import orchestrator
from app.api import router as api_router
from app.core import config
from app.core import db
from app.core import security
from app.services import rag

_LOGGER = logging.getLogger(__name__)


@contextlib.asynccontextmanager
async def lifespan(app_instance: fastapi.FastAPI) -> AsyncIterator[None]:
    """Opens resources before the first request and closes them at shutdown.

    Order matters: the pools must exist before the Qdrant collection and the
    agent are set up.

    Args:
        app_instance: The application (required by FastAPI, unused).

    Yields:
        Nothing; the application runs while the context is open.
    """
    del app_instance  # Unused.
    # Show this app's own INFO messages (Python's default level hides them),
    # but keep third-party libraries (e.g. httpx, one line per request) at
    # WARNING. basicConfig is a no-op if logging is already configured.
    logging.basicConfig(format="%(levelname)s:     %(name)s - %(message)s")
    logging.getLogger("app").setLevel(logging.INFO)
    # Fail fast on a malformed API_KEYS before opening any connection.
    security.validate_api_key_config()
    await db.init_pools()
    await rag.init_qdrant_collection()
    await orchestrator.init_agent_app()
    _LOGGER.info("Connected to Postgres, Redis and Qdrant.")
    try:
        yield
    finally:
        await db.close_pools()
        _LOGGER.info("Closed database connections.")


async def health_check() -> dict[str, object]:
    """Reports whether Postgres and Redis are reachable."""
    # redis-py shares type stubs between its sync and async clients, so
    # ping() is typed as "bool | Awaitable[bool]"; the async client awaits.
    redis_ok = await db.get_redis_client().ping()  # type: ignore[misc]
    async with db.get_pg_pool().acquire() as connection:
        postgres_ok = await connection.fetchval("SELECT 1") == 1
    return {
        "status": "healthy",
        "postgres": postgres_ok,
        "redis": redis_ok,
        "qdrant": "connected",
    }


def create_app() -> fastapi.FastAPI:
    """Builds the FastAPI application with all routes."""
    application = fastapi.FastAPI(
        title=config.get_settings().project_name, lifespan=lifespan
    )
    application.include_router(api_router.router)
    application.add_api_route("/health", health_check, methods=["GET"])
    return application


# The ASGI entry point that uvicorn and the tests import.
app = create_app()


def main() -> None:
    """Runs the development server with auto-reload."""
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()
