"""Full API integration tests: require Docker (Postgres, Redis, Qdrant) and a valid .env.
A throwaway API key is configured for the duration of the module, so these tests
do not depend on the keys in your .env."""

import uuid

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.security import hash_api_key
from app.main import app

TEST_KEY = "integration-test-key-0123456789abcdef"


@pytest.fixture(scope="module")
def client():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "API_KEYS", f"pytest:user:{hash_api_key(TEST_KEY)}")
        with TestClient(app, headers={"X-API-Key": TEST_KEY}) as c:
            yield c


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["postgres"] is True
    assert body["redis"] is True


def test_rag_endpoints_reject_missing_key(client):
    response = client.post("/rag/search", json={"query": "test"}, headers={"X-API-Key": ""})
    assert response.status_code == 401


def test_search_requires_query_field(client):
    response = client.post("/rag/search", json={})
    assert response.status_code == 422


def test_search_rejects_invalid_limit(client):
    response = client.post("/rag/search", json={"query": "test", "limit": 0})
    assert response.status_code == 422


def test_search_returns_results_structure(client):
    response = client.post("/rag/search", json={"query": "home office budget", "limit": 3})
    assert response.status_code == 200
    body = response.json()
    assert "query" in body
    assert "results" in body
    assert isinstance(body["results"], list)


def test_generate_requires_query_field(client):
    response = client.post("/rag/generate", json={})
    assert response.status_code == 422


def test_generate_returns_answer(client):
    response = client.post("/rag/generate", json={"query": "What is the home office budget?"})
    assert response.status_code == 200
    body = response.json()
    assert "answer" in body
    assert len(body["answer"]) > 0


def test_chat_requires_message_field(client):
    response = client.post("/rag/chat", json={})
    assert response.status_code == 422


def test_chat_generates_thread_id_when_omitted(client):
    response = client.post("/rag/chat", json={"message": "Hello"})
    assert response.status_code == 200
    body = response.json()
    uuid.UUID(body["thread_id"])  # server-generated random UUID


def test_chat_respects_provided_thread_id(client):
    thread_id = str(uuid.uuid4())
    response = client.post("/rag/chat", json={"message": "Hello", "thread_id": thread_id})
    assert response.status_code == 200
    body = response.json()
    assert body["thread_id"] == thread_id