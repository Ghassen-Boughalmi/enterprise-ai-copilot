"""Tests for API-key authentication and per-user conversation threads.

No Docker needed: TestClient is used *without* a `with` block, so the app's
lifespan (DB pools, Qdrant, Redis) never runs, and the LangGraph agent is
replaced by a fake that records which memory thread it was given."""

import uuid

import pytest
from fastapi.testclient import TestClient

from app.agents import orchestrator
from app.core import security
from app.core.config import settings
from app.core.security import Principal, hash_api_key, parse_api_keys
from app.main import app
from scripts.create_api_key import key_entry, make_key

ADMIN_KEY = "admin-test-key-0123456789abcdef"
ALICE_KEY = "alice-test-key-0123456789abcdef"
BOB_KEY = "bob-test-key-0123456789abcdef"


# --- parse_api_keys ---

def _entry(user, role, key):
    return f"{user}:{role}:{hash_api_key(key)}"


def test_parses_valid_entries():
    keys = parse_api_keys(f"{_entry('root', 'admin', ADMIN_KEY)}, {_entry('alice', 'user', ALICE_KEY)}")
    assert keys[hash_api_key(ADMIN_KEY)] == Principal("root", "admin")
    assert keys[hash_api_key(ALICE_KEY)] == Principal("alice", "user")


def test_empty_config_means_no_keys():
    assert parse_api_keys("") == {}
    assert parse_api_keys(" , ") == {}


@pytest.mark.parametrize(
    "raw",
    [
        "alice:user",                                   # missing hash
        f"alice:superuser:{hash_api_key('k')}",         # unknown role
        f"al ice:user:{hash_api_key('k')}",             # invalid user_id
        "alice:user:not-a-sha256",                      # malformed hash
        f"a:user:{hash_api_key('k')},b:user:{hash_api_key('k')}",  # same key twice
    ],
)
def test_rejects_malformed_config(raw):
    with pytest.raises(ValueError):
        parse_api_keys(raw)


def test_error_messages_do_not_echo_key_hashes():
    bad_hash = "f" * 63  # one character short
    with pytest.raises(ValueError) as exc:
        parse_api_keys(f"alice:user:{bad_hash}")
    assert bad_hash not in str(exc.value)


# --- scripts/create_api_key.py ---

def test_generated_keys_are_long_and_unique():
    a, b = make_key(), make_key()
    assert a != b
    assert len(a) >= 40


def test_script_entry_matches_server_hashing():
    key = make_key()
    keys = parse_api_keys(key_entry("carol", "user", key))
    assert keys[hash_api_key(key)] == Principal("carol", "user")


# --- Endpoints ---

class FakeAgent:
    """Records the memory thread each call uses instead of running LangGraph."""

    def __init__(self):
        self.threads = []

    async def ainvoke(self, state, config):
        self.threads.append(config["configurable"]["thread_id"])
        return {"response": f"echo: {state['question']}"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        settings,
        "API_KEYS",
        ",".join([
            _entry("root", "admin", ADMIN_KEY),
            _entry("alice", "user", ALICE_KEY),
            _entry("bob", "user", BOB_KEY),
        ]),
    )
    return TestClient(app)  # no `with`: lifespan (real databases) is not started


@pytest.fixture
def agent(monkeypatch):
    fake = FakeAgent()
    monkeypatch.setattr(orchestrator, "agent_app", fake)
    return fake


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/rag/ingest", {"file_path": "data/company_policy.md"}),
        ("/rag/search", {"query": "budget"}),
        ("/rag/generate", {"query": "budget"}),
        ("/rag/chat", {"message": "hi"}),
    ],
)
def test_protected_endpoints_require_a_key(client, path, body):
    assert client.post(path, json=body).status_code == 401
    assert client.post(path, json=body, headers={"X-API-Key": "wrong"}).status_code == 401


def test_no_configured_keys_rejects_everyone(client, monkeypatch, agent):
    monkeypatch.setattr(settings, "API_KEYS", "")
    response = client.post("/rag/chat", json={"message": "hi"}, headers={"X-API-Key": ALICE_KEY})
    assert response.status_code == 401


def test_ingest_requires_admin(client, monkeypatch):
    async def fake_ingest(file_path):
        return 7

    monkeypatch.setattr("app.api.router.ingest_document", fake_ingest)
    body = {"file_path": "data/company_policy.md"}

    assert client.post("/rag/ingest", json=body, headers={"X-API-Key": ALICE_KEY}).status_code == 403
    response = client.post("/rag/ingest", json=body, headers={"X-API-Key": ADMIN_KEY})
    assert response.status_code == 200
    assert response.json()["chunks_ingested"] == 7


def test_chat_without_thread_id_starts_new_random_thread(client, agent):
    headers = {"X-API-Key": ALICE_KEY}
    first = client.post("/rag/chat", json={"message": "hi"}, headers=headers).json()
    second = client.post("/rag/chat", json={"message": "hi"}, headers=headers).json()

    uuid.UUID(first["thread_id"])  # a real UUID, not "default"
    assert first["thread_id"] != second["thread_id"]


def test_chat_continues_given_thread_for_same_user(client, agent):
    thread = str(uuid.uuid4())
    headers = {"X-API-Key": ALICE_KEY}
    client.post("/rag/chat", json={"message": "hi", "thread_id": thread}, headers=headers)
    response = client.post("/rag/chat", json={"message": "again", "thread_id": thread}, headers=headers)

    assert response.json()["thread_id"] == thread
    assert agent.threads == [f"alice:{thread}", f"alice:{thread}"]


def test_same_thread_id_is_private_per_user(client, agent):
    thread = str(uuid.uuid4())
    client.post("/rag/chat", json={"message": "secret", "thread_id": thread}, headers={"X-API-Key": ALICE_KEY})
    client.post("/rag/chat", json={"message": "peek", "thread_id": thread}, headers={"X-API-Key": BOB_KEY})

    alice_memory, bob_memory = agent.threads
    assert alice_memory != bob_memory


def test_chat_rejects_non_uuid_thread_id(client, agent):
    response = client.post(
        "/rag/chat", json={"message": "hi", "thread_id": "default"}, headers={"X-API-Key": ALICE_KEY}
    )
    assert response.status_code == 422
    assert agent.threads == []


def test_health_stays_public():
    # /health has no auth dependency (used by load balancers / docker healthchecks).
    route = next(r for r in app.routes if getattr(r, "path", None) == "/health")
    assert route.dependant.dependencies == []


def test_startup_validation_fails_on_bad_config(monkeypatch):
    monkeypatch.setattr(settings, "API_KEYS", "alice:user:not-a-hash")
    with pytest.raises(ValueError):
        security.validate_api_key_config()


# --- Internal errors are not leaked to clients ---

class FailingAgent:
    async def ainvoke(self, state, config):
        raise RuntimeError("Error code: 404 - model `secret-model` does not exist (asyncpg password=hunter2)")


def test_internal_error_is_generic_with_reference(client, monkeypatch, caplog):
    monkeypatch.setattr(orchestrator, "agent_app", FailingAgent())

    response = client.post("/rag/chat", json={"message": "hi"}, headers={"X-API-Key": ALICE_KEY})

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "secret-model" not in detail and "hunter2" not in detail
    assert "Chat failed due to an internal error" in detail
    reference = detail.split("reference: ")[1].rstrip(")")
    # The full error is still in the server log, tagged with the same reference.
    assert any(reference in r.getMessage() and r.exc_info for r in caplog.records)
    assert "secret-model" in caplog.text
