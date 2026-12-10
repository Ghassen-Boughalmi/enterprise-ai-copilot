"""Shared database and cache connections for the application's lifetime.

`init_pools()` opens every connection at startup and `close_pools()` closes
them at shutdown. Code in between gets a connection through the `get_*`
functions, which fail loudly if called before startup.

Typical usage example:

  await db.init_pools()
  async with db.get_pg_pool().acquire() as connection:
      ...
  await db.close_pools()
"""

import dataclasses

import asyncpg
from qdrant_client import async_qdrant_client
from redis import asyncio as aioredis

from app.core import config


@dataclasses.dataclass
class _Pools:
    """The open connections; all None until `init_pools()` has run."""

    pg_pool: asyncpg.Pool | None = None
    readonly_pg_pool: asyncpg.Pool | None = None
    restricted_pg_pool: asyncpg.Pool | None = None
    redis_client: aioredis.Redis | None = None
    qdrant_client: async_qdrant_client.AsyncQdrantClient | None = None


# Mutable global state, deliberately: the pools are expensive, shared by every
# request, and must live exactly as long as the application (opened and closed
# by the FastAPI lifespan). Access goes through the functions below; tests
# replace individual clients with monkeypatch.setattr(db._pools, ...).
_pools = _Pools()


class NotInitializedError(RuntimeError):
    """A connection was requested before `init_pools()` opened it."""


async def init_pools() -> None:
    """Opens all database and cache connections.

    Must run once at application startup, before any request is handled.
    """
    settings = config.get_settings()
    _pools.pg_pool = await asyncpg.create_pool(
        dsn=settings.database_uri, min_size=2, max_size=10
    )
    # A separate read-only pool for Text-to-SQL, so generated SQL can never
    # write, even if it slipped past validation.
    _pools.readonly_pg_pool = await asyncpg.create_pool(
        dsn=settings.analytics_database_uri, min_size=1, max_size=5
    )
    # For non-admin callers: this user cannot read sensitive columns
    # (salaries), so the database itself enforces the access rule.
    _pools.restricted_pg_pool = await asyncpg.create_pool(
        dsn=settings.restricted_analytics_database_uri, min_size=1, max_size=5
    )
    _pools.redis_client = aioredis.Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        decode_responses=True,
    )
    _pools.qdrant_client = async_qdrant_client.AsyncQdrantClient(
        host=settings.qdrant_host, port=settings.qdrant_port
    )


async def close_pools() -> None:
    """Closes every open connection. Safe to call if some never opened."""
    if _pools.pg_pool is not None:
        await _pools.pg_pool.close()
    if _pools.readonly_pg_pool is not None:
        await _pools.readonly_pg_pool.close()
    if _pools.restricted_pg_pool is not None:
        await _pools.restricted_pg_pool.close()
    if _pools.redis_client is not None:
        await _pools.redis_client.aclose()
    if _pools.qdrant_client is not None:
        await _pools.qdrant_client.close()


async def connect_as_admin() -> asyncpg.Connection:
    """Opens a single admin (read-write) Postgres connection.

    For maintenance scripts that run without the application's pools. The
    caller must close the connection.
    """
    settings = config.get_settings()
    return await asyncpg.connect(
        user=settings.postgres_user,
        password=settings.postgres_password,
        host=settings.postgres_server,
        port=settings.postgres_port,
        database=settings.postgres_db,
    )


def get_pg_pool() -> asyncpg.Pool:
    """Returns the admin (read-write) Postgres pool.

    Raises:
        NotInitializedError: `init_pools()` has not run.
    """
    if _pools.pg_pool is None:
        raise NotInitializedError("Postgres pool is not initialized.")
    return _pools.pg_pool


def get_readonly_pg_pool() -> asyncpg.Pool:
    """Returns the read-only Postgres pool used for Text-to-SQL.

    Raises:
        NotInitializedError: `init_pools()` has not run.
    """
    if _pools.readonly_pg_pool is None:
        raise NotInitializedError("Read-only Postgres pool is not initialized.")
    return _pools.readonly_pg_pool


def get_restricted_pg_pool() -> asyncpg.Pool:
    """Returns the read-only pool without access to sensitive columns.

    Raises:
        NotInitializedError: `init_pools()` has not run.
    """
    if _pools.restricted_pg_pool is None:
        raise NotInitializedError(
            "Restricted read-only Postgres pool is not initialized."
        )
    return _pools.restricted_pg_pool


def get_redis_client() -> aioredis.Redis:
    """Returns the Redis client.

    Raises:
        NotInitializedError: `init_pools()` has not run.
    """
    if _pools.redis_client is None:
        raise NotInitializedError("Redis client is not initialized.")
    return _pools.redis_client


def get_optional_redis_client() -> aioredis.Redis | None:
    """Returns the Redis client, or None if Redis is not available.

    For optional features such as caching, which should be skipped rather
    than fail when Redis is not connected.
    """
    return _pools.redis_client


def get_qdrant_client() -> async_qdrant_client.AsyncQdrantClient:
    """Returns the Qdrant vector database client.

    Raises:
        NotInitializedError: `init_pools()` has not run.
    """
    if _pools.qdrant_client is None:
        raise NotInitializedError("Qdrant client is not initialized.")
    return _pools.qdrant_client
