"""Tests for /health, with every database replaced by a fake.

The lifespan never runs (TestClient without `with`), so the pools are only
what each test puts into `db._pools`.
"""

import asyncio
import contextlib

from fastapi import testclient
import pytest

from app import main
from app.core import db


class _FakeConnection:
    async def fetchval(self, query):
        del query  # Unused.
        return 1


class _FakePgPool:
    @contextlib.asynccontextmanager
    async def acquire(self):
        yield _FakeConnection()


class _FakeRedis:
    def __init__(self, error=None):
        self.error = error

    async def ping(self):
        if self.error:
            raise self.error
        return True


class _FakeQdrant:
    def __init__(self, delay=0.0):
        self.delay = delay

    async def get_collections(self):
        await asyncio.sleep(self.delay)
        return []


@pytest.fixture
def healthy_pools(monkeypatch):
    monkeypatch.setattr(db._pools, "pg_pool", _FakePgPool())
    monkeypatch.setattr(db._pools, "redis_client", _FakeRedis())
    monkeypatch.setattr(db._pools, "qdrant_client", _FakeQdrant())


@pytest.mark.usefixtures("healthy_pools")
def test_all_services_up_is_200():
    response = testclient.TestClient(main.app).get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "postgres": True,
        "redis": True,
        "qdrant": True,
    }


@pytest.mark.usefixtures("healthy_pools")
def test_one_service_down_is_503_and_does_not_leak_the_error(monkeypatch):
    # Used to crash with a 500 instead of reporting the broken service.
    error = ConnectionError("redis://secret-host:6379 refused")
    monkeypatch.setattr(db._pools, "redis_client", _FakeRedis(error=error))

    response = testclient.TestClient(main.app).get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "unhealthy"
    assert body["redis"] is False
    assert body["postgres"] is True
    assert "secret-host" not in response.text


@pytest.mark.usefixtures("healthy_pools")
def test_qdrant_is_really_checked(monkeypatch):
    # Used to be hard-coded as "connected" without contacting Qdrant.
    monkeypatch.setattr(db._pools, "qdrant_client", None)
    response = testclient.TestClient(main.app).get("/health")
    assert response.status_code == 503
    assert response.json()["qdrant"] is False


@pytest.mark.usefixtures("healthy_pools")
def test_slow_service_times_out(monkeypatch):
    monkeypatch.setattr(main, "_HEALTH_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(db._pools, "qdrant_client", _FakeQdrant(delay=1.0))
    response = testclient.TestClient(main.app).get("/health")
    assert response.status_code == 503
    assert response.json()["qdrant"] is False


def test_not_started_is_503():
    # Before startup no pool exists; report it instead of raising.
    response = testclient.TestClient(main.app).get("/health")
    assert response.status_code == 503
