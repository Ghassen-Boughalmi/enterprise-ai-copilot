import asyncpg
import redis.asyncio as aioredis
from qdrant_client import AsyncQdrantClient
from app.core.config import settings


class DatabasePools:
    """Holds shared async connection pools/clients for the app's lifetime."""

    pg_pool: asyncpg.Pool | None = None
    readonly_pg_pool: asyncpg.Pool | None = None
    redis_client: aioredis.Redis | None = None
    qdrant_client: AsyncQdrantClient | None = None


db_pools = DatabasePools()


async def init_db_pools():
    """Opens all database/cache connections. Must run once at app startup
    before any route or agent node touches db_pools."""
    # Asynchronous PostgreSQL Pool (admin, read-write)
    db_pools.pg_pool = await asyncpg.create_pool(
        dsn=settings.ASYNC_DATABASE_URI,
        min_size=2,
        max_size=10
    )
    # Asynchronous PostgreSQL Pool (read-only, used by analytics/Text-to-SQL —
    # kept separate from pg_pool so the analytics engine can never write, even
    # if the generated SQL somehow passed validation)
    db_pools.readonly_pg_pool = await asyncpg.create_pool(
        dsn=settings.ANALYTICS_DATABASE_URI,
        min_size=1,
        max_size=5
    )
    # Asynchronous Redis Client
    db_pools.redis_client = aioredis.Redis(
        host=settings.REDIS_HOST,
        port=settings.REDIS_PORT,
        decode_responses=True
    )
    # Asynchronous Qdrant Client
    db_pools.qdrant_client = AsyncQdrantClient(
        host=settings.QDRANT_HOST,
        port=settings.QDRANT_PORT
    )


async def close_db_pools():
    """Gracefully closes all connections on app shutdown."""
    if db_pools.pg_pool:
        await db_pools.pg_pool.close()
    if db_pools.readonly_pg_pool:
        await db_pools.readonly_pg_pool.close()
    if db_pools.redis_client:
        await db_pools.redis_client.aclose()
    if db_pools.qdrant_client:
        await db_pools.qdrant_client.close()