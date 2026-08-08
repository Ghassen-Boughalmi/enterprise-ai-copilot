import pytest
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["postgres"] is True
    assert body["redis"] is True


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


def test_chat_uses_default_thread_id_when_omitted(client):
    response = client.post("/rag/chat", json={"message": "Hello"})
    assert response.status_code == 200
    body = response.json()
    assert body["thread_id"] == "default"


def test_chat_respects_provided_thread_id(client):
    response = client.post("/rag/chat", json={"message": "Hello", "thread_id": "pytest-thread"})
    assert response.status_code == 200
    body = response.json()
    assert body["thread_id"] == "pytest-thread"