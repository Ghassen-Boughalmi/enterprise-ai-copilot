"""Full API integration tests.

Require Docker (Postgres, Redis, Qdrant) and a valid `.env`. A throwaway API
key is configured for the duration of the module, so these tests do not
depend on the keys in your `.env`.
"""

import uuid

from fastapi import testclient
import pytest

from app import main
from app.core import config
from app.core import security

# Skipped in CI: run with `pytest -m integration` while Docker is up.
pytestmark = pytest.mark.integration

_TEST_KEY = "integration-test-key-0123456789abcdef"


@pytest.fixture(scope="module")
def client():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            config.get_settings(),
            "api_keys",
            f"pytest:user:{security.hash_api_key(_TEST_KEY)}",
        )
        with testclient.TestClient(
            main.app, headers={"X-API-Key": _TEST_KEY}
        ) as test_client:
            yield test_client


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["postgres"] is True
    assert body["redis"] is True


def test_rag_endpoints_reject_missing_key(client):
    response = client.post(
        "/rag/search", json={"query": "test"}, headers={"X-API-Key": ""}
    )
    assert response.status_code == 401


def test_search_requires_query_field(client):
    assert client.post("/rag/search", json={}).status_code == 422


def test_search_rejects_invalid_limit(client):
    response = client.post("/rag/search", json={"query": "test", "limit": 0})
    assert response.status_code == 422


def test_search_returns_results_structure(client):
    response = client.post(
        "/rag/search", json={"query": "home office budget", "limit": 3}
    )
    assert response.status_code == 200
    body = response.json()
    assert "query" in body
    assert isinstance(body["results"], list)


def test_generate_requires_query_field(client):
    assert client.post("/rag/generate", json={}).status_code == 422


def test_generate_returns_answer(client):
    response = client.post(
        "/rag/generate", json={"query": "What is the home office budget?"}
    )
    assert response.status_code == 200
    assert response.json()["answer"]


def test_chat_requires_message_field(client):
    assert client.post("/rag/chat", json={}).status_code == 422


def test_chat_generates_thread_id_when_omitted(client):
    response = client.post("/rag/chat", json={"message": "Hello"})
    assert response.status_code == 200
    uuid.UUID(response.json()["thread_id"])  # Server-generated random UUID.


def test_chat_respects_provided_thread_id(client):
    thread_id = str(uuid.uuid4())
    response = client.post(
        "/rag/chat", json={"message": "Hello", "thread_id": thread_id}
    )
    assert response.status_code == 200
    assert response.json()["thread_id"] == thread_id
