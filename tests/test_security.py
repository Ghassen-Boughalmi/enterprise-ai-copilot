"""Tests for API-key authentication and per-user conversation threads.

No Docker needed: TestClient is used *without* a `with` block, so the app's
lifespan (database pools, Qdrant, Redis) never runs, and the agent is replaced
by a fake that records which memory thread it was given.
"""

import uuid

from fastapi import testclient
import pytest

from app import main
from app.agents import orchestrator
from app.core import config
from app.core import security
from app.services import rag
from scripts import create_api_key

_ADMIN_KEY = "admin-test-key-0123456789abcdef"
_ALICE_KEY = "alice-test-key-0123456789abcdef"
_BOB_KEY = "bob-test-key-0123456789abcdef"


def _entry(user, role, key):
    return f"{user}:{role}:{security.hash_api_key(key)}"


# --- parse_api_keys ---


def test_parses_valid_entries():
    keys = security.parse_api_keys(
        f"{_entry('root', 'admin', _ADMIN_KEY)}, "
        f"{_entry('alice', 'user', _ALICE_KEY)}"
    )
    assert keys[security.hash_api_key(_ADMIN_KEY)] == security.Principal(
        "root", "admin"
    )
    assert keys[security.hash_api_key(_ALICE_KEY)] == security.Principal(
        "alice", "user"
    )


def test_empty_config_means_no_keys():
    assert not security.parse_api_keys("")
    assert not security.parse_api_keys(" , ")


@pytest.mark.parametrize(
    "raw",
    [
        "alice:user",  # Missing hash.
        f"alice:superuser:{security.hash_api_key('k')}",  # Unknown role.
        f"al ice:user:{security.hash_api_key('k')}",  # Invalid user_id.
        "alice:user:not-a-sha256",  # Malformed hash.
        (  # Same key twice.
            f"a:user:{security.hash_api_key('k')},"
            f"b:user:{security.hash_api_key('k')}"
        ),
    ],
)
def test_rejects_malformed_config(raw):
    with pytest.raises(ValueError):
        security.parse_api_keys(raw)


def test_error_messages_do_not_echo_key_hashes():
    bad_hash = "f" * 63  # One character short.
    with pytest.raises(ValueError) as exc:
        security.parse_api_keys(f"alice:user:{bad_hash}")
    assert bad_hash not in str(exc.value)


# --- scripts/create_api_key.py ---


def test_generated_keys_are_long_and_unique():
    first, second = create_api_key.make_key(), create_api_key.make_key()
    assert first != second
    assert len(first) >= 40


def test_script_entry_matches_server_hashing():
    key = create_api_key.make_key()
    keys = security.parse_api_keys(
        create_api_key.key_entry("carol", "user", key)
    )
    assert keys[security.hash_api_key(key)] == security.Principal(
        "carol", "user"
    )


# --- Endpoints ---


class _FakeAgent:
    """Records the memory thread each call uses instead of running LangGraph."""

    def __init__(self):
        self.threads = []
        self.roles = []

    async def ainvoke(self, state, config):
        self.threads.append(config["configurable"]["thread_id"])
        self.roles.append(config["configurable"]["user_role"])
        return {"response": f"echo: {state['question']}"}


class _FailingAgent:
    """Fails with an error message full of internals that must not leak."""

    async def ainvoke(self, state, config):
        del state, config  # Unused.
        raise RuntimeError(
            "Error code: 404 - model `secret-model` does not exist "
            "(asyncpg password=hunter2)"
        )


@pytest.fixture
def client(monkeypatch):
    keys = [
        _entry("root", "admin", _ADMIN_KEY),
        _entry("alice", "user", _ALICE_KEY),
        _entry("bob", "user", _BOB_KEY),
    ]
    monkeypatch.setattr(config.get_settings(), "api_keys", ",".join(keys))
    # Long-term memory has its own tests and needs Qdrant.
    monkeypatch.setattr(config.get_settings(), "memory_enabled", False)
    # No `with`: the lifespan (real databases) is not started.
    return testclient.TestClient(main.app)


@pytest.fixture
def agent(monkeypatch):
    fake = _FakeAgent()
    monkeypatch.setattr(orchestrator._runtime, "agent_app", fake)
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
    wrong_key = {"X-API-Key": "wrong"}
    assert client.post(path, json=body, headers=wrong_key).status_code == 401


@pytest.mark.usefixtures("agent")
def test_no_configured_keys_rejects_everyone(client, monkeypatch):
    monkeypatch.setattr(config.get_settings(), "api_keys", "")
    response = client.post(
        "/rag/chat", json={"message": "hi"}, headers={"X-API-Key": _ALICE_KEY}
    )
    assert response.status_code == 401


def test_ingest_requires_admin(client, monkeypatch):
    async def fake_ingest(file_path):
        del file_path  # Unused.
        return 7

    monkeypatch.setattr(rag, "ingest_document", fake_ingest)
    body = {"file_path": "data/company_policy.md"}

    user_response = client.post(
        "/rag/ingest", json=body, headers={"X-API-Key": _ALICE_KEY}
    )
    assert user_response.status_code == 403
    response = client.post(
        "/rag/ingest", json=body, headers={"X-API-Key": _ADMIN_KEY}
    )
    assert response.status_code == 200
    assert response.json()["chunks_ingested"] == 7


@pytest.mark.usefixtures("agent")
def test_chat_without_thread_id_starts_new_random_thread(client):
    headers = {"X-API-Key": _ALICE_KEY}
    first = client.post("/rag/chat", json={"message": "hi"}, headers=headers)
    second = client.post("/rag/chat", json={"message": "hi"}, headers=headers)

    uuid.UUID(first.json()["thread_id"])  # A real UUID, not "default".
    assert first.json()["thread_id"] != second.json()["thread_id"]


def test_chat_continues_given_thread_for_same_user(client, agent):
    thread = str(uuid.uuid4())
    headers = {"X-API-Key": _ALICE_KEY}
    client.post(
        "/rag/chat",
        json={"message": "hi", "thread_id": thread},
        headers=headers,
    )
    response = client.post(
        "/rag/chat",
        json={"message": "again", "thread_id": thread},
        headers=headers,
    )

    assert response.json()["thread_id"] == thread
    assert agent.threads == [f"alice:{thread}", f"alice:{thread}"]


def test_same_thread_id_is_private_per_user(client, agent):
    thread = str(uuid.uuid4())
    for message, key in (("secret", _ALICE_KEY), ("peek", _BOB_KEY)):
        client.post(
            "/rag/chat",
            json={"message": message, "thread_id": thread},
            headers={"X-API-Key": key},
        )

    alice_memory, bob_memory = agent.threads
    assert alice_memory != bob_memory


def test_chat_rejects_non_uuid_thread_id(client, agent):
    response = client.post(
        "/rag/chat",
        json={"message": "hi", "thread_id": "default"},
        headers={"X-API-Key": _ALICE_KEY},
    )
    assert response.status_code == 422
    assert not agent.threads


def test_health_stays_public():
    """/health has no auth dependency (used by load balancers/healthchecks)."""
    route = next(
        route
        for route in main.app.routes
        if getattr(route, "path", None) == "/health"
    )
    assert not route.dependant.dependencies


def test_startup_validation_fails_on_bad_config(monkeypatch):
    monkeypatch.setattr(
        config.get_settings(), "api_keys", "alice:user:not-a-hash"
    )
    with pytest.raises(ValueError):
        security.validate_api_key_config()


# --- Internal errors are not leaked to clients ---


def test_internal_error_is_generic_with_reference(client, monkeypatch, caplog):
    monkeypatch.setattr(orchestrator._runtime, "agent_app", _FailingAgent())

    response = client.post(
        "/rag/chat", json={"message": "hi"}, headers={"X-API-Key": _ALICE_KEY}
    )

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "secret-model" not in detail
    assert "hunter2" not in detail
    assert "Chat failed due to an internal error" in detail
    reference = detail.split("reference: ")[1].rstrip(")")
    # The full error is still in the server log, tagged with the same ID.
    assert any(
        reference in record.getMessage() and record.exc_info
        for record in caplog.records
    )
    assert "secret-model" in caplog.text


def test_chat_passes_the_role_from_the_api_key(client, agent):
    for key in (_ALICE_KEY, _ADMIN_KEY):
        client.post(
            "/rag/chat", json={"message": "hi"}, headers={"X-API-Key": key}
        )
    assert agent.roles == ["user", "admin"]


def test_chat_ignores_a_role_sent_in_the_request_body(client, agent):
    client.post(
        "/rag/chat",
        json={"message": "hi", "user_role": "admin"},
        headers={"X-API-Key": _ALICE_KEY},
    )
    assert agent.roles == ["user"]
