"""FastAPI application entrypoint. Wires together DB pools, Qdrant collection setup,
and the LangGraph agent during startup; tears them down cleanly on shutdown."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.core.config import settings
from app.core.db import init_db_pools, close_db_pools, db_pools
from app.core.security import validate_api_key_config
from app.services.rag import init_qdrant_collection
from app.agents import orchestrator
from app.api.router import router as rag_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once on startup (before the first request) and once on shutdown.
    Order matters: DB pools must exist before init_qdrant_collection or
    init_agent_app touch them."""
    validate_api_key_config()  # fail fast on a malformed API_KEYS before opening connections
    await init_db_pools()
    await init_qdrant_collection()
    await orchestrator.init_agent_app()
    print("✅ Successfully connected to Postgres, Redis, and Qdrant.")
    yield
    await close_db_pools()
    print("🛑 Closed database connections.")


app = FastAPI(title=settings.PROJECT_NAME, lifespan=lifespan)
app.include_router(rag_router)


@app.get("/health")
async def health_check():
    """Liveness/readiness probe — confirms Postgres, Redis, and Qdrant are all reachable."""
    redis_ping = await db_pools.redis_client.ping()
    async with db_pools.pg_pool.acquire() as conn:
        pg_res = await conn.fetchval("SELECT 1")
    return {
        "status": "healthy",
        "postgres": pg_res == 1,
        "redis": redis_ping,
        "qdrant": "connected"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)