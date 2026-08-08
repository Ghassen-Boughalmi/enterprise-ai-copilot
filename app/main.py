import os

from app.core.config import settings

os.environ["LANGCHAIN_TRACING_V2"] = str(settings.LANGCHAIN_TRACING_V2).lower()
os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.agents import orchestrator
from app.api.router import router as rag_router
from app.core.db import close_db_pools, db_pools, init_db_pools
from app.services.rag import init_qdrant_collection


@asynccontextmanager
async def lifespan(app: FastAPI):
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
    redis_ping = await db_pools.redis_client.ping()
    async with db_pools.pg_pool.acquire() as conn:
        pg_res = await conn.fetchval("SELECT 1")
    return {
        "status": "healthy",
        "postgres": pg_res == 1,
        "redis": redis_ping,
        "qdrant": "connected",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
