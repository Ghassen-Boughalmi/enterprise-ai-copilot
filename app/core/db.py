import asyncpg
import redis.asyncio as aioredis
from qdrant_client import AsyncQdrantClient
from app.core.config import settings

class DatabasePools:
    pg_pool: asyncpg.Pool = None
    readonly_pg_pool: asyncpg.Pool = None
    redis_client: aioredis.Redis = None
    qdrant_client: AsyncQdrantClient = None

db_pools = DatabasePools()

async def init_db_pools():
    # Asynchronous PostgreSQL Pool (admin, read-write)
    db_pools.pg_pool = await asyncpg.create_pool(
        dsn=settings.ASYNC_DATABASE_URI,
        min_size=2,
        max_size=10
    )
    # Asynchronous PostgreSQL Pool (read-only, used by analytics/Text-to-SQL)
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
    if db_pools.pg_pool:
        await db_pools.pg_pool.close()
    if db_pools.readonly_pg_pool:
        await db_pools.readonly_pg_pool.close()
    if db_pools.redis_client:
        await db_pools.redis_client.close()
    if db_pools.qdrant_client:
        await db_pools.qdrant_client.close()