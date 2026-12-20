"""Tests for the agent's long-term memory.

They use Qdrant's real engine in its in-memory mode, so user filters and
searches are exercised for real. Embeddings are a word-overlap fake and the
summarizer returns canned updates: no Docker, network or Groq key is needed.
"""

import re
import zlib

from fastapi import testclient
from langchain_core import messages
from langchain_core import runnables
import pytest
import pytest_asyncio
from qdrant_client import async_qdrant_client

from app import main
from app.agents import orchestrator
from app.core import config
from app.core import db
from app.core import security
from app.services import llm_clients
from app.services import memory
from app.services import rag

_ALICE = memory.Caller("alice", "thread-now")
_ALICE_BEFORE = memory.Caller("alice", "thread-before")
_BOB = memory.Caller("bob", "thread-bob")


class _WordEmbeddings:
    """Texts sharing words get similar vectors (one dimension per word)."""

    def embed_query(self, text):
        vector = [0.0] * llm_clients.EMBEDDING_DIMENSIONS
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[zlib.crc32(word.encode()) % len(vector)] += 1.0
        return vector

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


class _FakeSummarizer:
    """Stands in for the cheap model; returns `update`, records its prompts."""

    def __init__(self):
        self.update = memory.ProfileUpdate(add=[], remove=[])
        self.error = None
        self.prompts = []

    def with_structured_output(self, schema, method):
        assert schema is memory.ProfileUpdate
        assert method == "json_schema"
        return runnables.RunnableLambda(self._reply)

    def _reply(self, prompt_value):
        self.prompts.append(prompt_value.to_messages())
        if self.error:
            raise self.error
        return self.update


@pytest_asyncio.fixture
async def store(monkeypatch):
    """An empty in-memory Qdrant with both memory collections."""
    client = async_qdrant_client.AsyncQdrantClient(":memory:")
    embeddings = _WordEmbeddings()
    monkeypatch.setattr(db._pools, "qdrant_client", client)
    monkeypatch.setattr(db._pools, "redis_client", None)
    monkeypatch.setattr(llm_clients, "get_embeddings", lambda: embeddings)
    monkeypatch.setattr(memory, "_EPISODE_MIN_SCORE", 0.3)
    monkeypatch.setattr(config.get_settings(), "memory_enabled", True)
    monkeypatch.setattr(config.get_settings(), "memory_consolidate_every", 3)
    await memory.init_memory_collections()
    yield client
    await client.close()


@pytest.fixture
def summarizer(monkeypatch):
    fake = _FakeSummarizer()
    monkeypatch.setattr(llm_clients, "get_fast_llm", lambda: fake)
    return fake


async def _facts(client, user_id):
    points, _ = await client.scroll(memory.SEMANTIC_COLLECTION, limit=100)
    return sorted(
        point.payload["content"]
        for point in points
        if point.payload["user_id"] == user_id
    )


async def _chat(caller, *questions):
    for question in questions:
        await memory.remember_turn(caller, question, "Noted.")


# --- Procedural memory ---


@pytest.mark.parametrize("name", ["rag", "general"])
def test_skill_files_exist_for_both_answer_nodes(name):
    assert memory.load_skill(name)


def test_unknown_skill_is_empty():
    assert memory.load_skill("does-not-exist") == ""


def test_working_memory_is_empty_without_any_memory():
    assert memory.format_working_memory("", [], []) == ""


# --- Episodic memory ---


@pytest.mark.asyncio
@pytest.mark.usefixtures("store")
async def test_past_chat_is_recalled_with_its_date():
    await memory.save_episode(_ALICE_BEFORE, "two monitors for my desk", "Yes")
    text = await memory.build_working_memory("rag", _ALICE, "my two monitors")
    assert "two monitors for my desk" in text
    assert re.search(r"\[\d{4}-\d{2}-\d{2}\] User:", text)


@pytest.mark.asyncio
@pytest.mark.usefixtures("store")
async def test_memory_is_private_to_each_user(summarizer):
    summarizer.update = memory.ProfileUpdate(
        add=["The user works in Marketing."], remove=[]
    )
    await _chat(_ALICE_BEFORE, "secret berlin launch", "a", "b")

    alice = await memory.build_working_memory("rag", _ALICE, "berlin launch")
    bob = await memory.build_working_memory("rag", _BOB, "berlin launch")

    assert "berlin" in alice and "Marketing" in alice
    assert "berlin" not in bob and "Marketing" not in bob


@pytest.mark.asyncio
@pytest.mark.usefixtures("store")
async def test_current_conversation_is_not_recalled_as_past():
    await memory.save_episode(_ALICE, "two monitors", "Yes")
    text = await memory.build_working_memory("rag", _ALICE, "two monitors")
    assert "past chats" not in text


@pytest.mark.asyncio
@pytest.mark.usefixtures("store")
async def test_unrelated_past_chat_is_not_recalled():
    await memory.save_episode(_ALICE_BEFORE, "two monitors", "Yes")
    text = await memory.build_working_memory(
        "rag", _ALICE, "explain decorators"
    )
    assert "monitors" not in text


@pytest.mark.asyncio
@pytest.mark.usefixtures("store")
async def test_admin_chats_stay_hidden_once_the_key_is_not_admin():
    admin = memory.Caller("alice", "thread-before", is_admin=True)
    await memory.save_episode(admin, "salary review list", "Bob: 105000")

    now_user = await memory.build_working_memory(
        "general", _ALICE, "salary review list"
    )
    still_admin = await memory.build_working_memory(
        "general",
        memory.Caller("alice", "thread-now", is_admin=True),
        "salary review list",
    )

    assert "105000" not in now_user
    assert "105000" in still_admin


# --- Consolidation into semantic memory ---


@pytest.mark.asyncio
async def test_consolidates_only_after_n_new_chats(store, summarizer):
    summarizer.update = memory.ProfileUpdate(
        add=["The user works in Marketing."], remove=[]
    )
    await _chat(_ALICE, "I work in Marketing", "hello")
    assert not summarizer.prompts
    assert not await _facts(store, "alice")

    await _chat(_ALICE, "third chat")
    assert len(summarizer.prompts) == 1
    assert await _facts(store, "alice") == ["The user works in Marketing."]

    # The same chats are not distilled again: counting restarts from zero.
    await _chat(_ALICE, "fourth", "fifth")
    assert len(summarizer.prompts) == 1
    await _chat(_ALICE, "sixth")
    assert len(summarizer.prompts) == 2
    assert "I work in Marketing" not in summarizer.prompts[1][1].content


@pytest.mark.asyncio
@pytest.mark.usefixtures("store")
async def test_chats_of_other_users_do_not_count(summarizer):
    await _chat(_ALICE, "one", "two")
    await _chat(_BOB, "one")
    assert not summarizer.prompts


@pytest.mark.asyncio
async def test_outdated_fact_is_replaced(store, summarizer):
    summarizer.update = memory.ProfileUpdate(
        add=["The user works in Marketing."], remove=[]
    )
    await _chat(_ALICE, "I work in Marketing", "a", "b")
    summarizer.update = memory.ProfileUpdate(
        add=["The user works in HR."], remove=[1]
    )
    await _chat(_ALICE, "I moved to HR", "c", "d")
    assert "1. The user works in Marketing." in summarizer.prompts[1][0].content
    assert await _facts(store, "alice") == ["The user works in HR."]


@pytest.mark.asyncio
async def test_same_fact_is_stored_once_and_bad_numbers_ignored(
    store, summarizer
):
    summarizer.update = memory.ProfileUpdate(
        add=["The user likes short answers."], remove=[0, 7, -1]
    )
    await _chat(_ALICE, "a", "b", "c", "d", "e", "f")
    assert len(summarizer.prompts) == 2
    assert await _facts(store, "alice") == ["The user likes short answers."]


@pytest.mark.asyncio
async def test_failed_consolidation_is_retried(store, summarizer):
    summarizer.error = RuntimeError("Groq is down")
    await _chat(_ALICE, "I work in Marketing", "a", "b")  # Must not raise.
    assert not await _facts(store, "alice")

    summarizer.error = None
    summarizer.update = memory.ProfileUpdate(
        add=["The user works in Marketing."], remove=[]
    )
    await _chat(_ALICE, "c")
    assert "I work in Marketing" in summarizer.prompts[-1][1].content
    assert await _facts(store, "alice") == ["The user works in Marketing."]


@pytest.mark.asyncio
@pytest.mark.usefixtures("store")
async def test_summarizer_sees_only_the_users_own_words(summarizer):
    for question in ("q1", "q2", "q3"):
        await memory.remember_turn(_ALICE, question, "ASSISTANT TEXT")
    prompt_text = "".join(m.content for m in summarizer.prompts[0])
    assert "q1" in prompt_text
    assert "ASSISTANT TEXT" not in prompt_text


# --- Failures and the off switch ---


@pytest.mark.asyncio
async def test_memory_failure_does_not_break_chat(monkeypatch):
    monkeypatch.setattr(config.get_settings(), "memory_enabled", True)
    embeddings = _WordEmbeddings()
    monkeypatch.setattr(llm_clients, "get_embeddings", lambda: embeddings)
    monkeypatch.setattr(db._pools, "qdrant_client", None)
    text = await memory.build_working_memory("rag", _ALICE, "hi")
    assert text == f"How to answer:\n{memory.load_skill('rag')}"
    await memory.remember_turn(_ALICE, "hi", "hello")  # Must not raise.


@pytest.mark.asyncio
async def test_disabled_memory_stores_nothing(store, monkeypatch):
    monkeypatch.setattr(config.get_settings(), "memory_enabled", False)
    await memory.remember_turn(_ALICE, "hi", "hello")
    count = await store.count(memory.EPISODIC_COLLECTION)
    assert count.count == 0


# --- Use in the agent and the API ---


def test_personalised_answers_have_their_own_cache_entry():
    shared = rag._rag_cache_key("budget?", "1")
    alice = rag._rag_cache_key("budget?", "1", "works in Marketing")
    bob = rag._rag_cache_key("budget?", "1", "works in HR")
    assert len({shared, alice, bob}) == 3


@pytest.mark.asyncio
@pytest.mark.usefixtures("store")
async def test_general_node_gets_memory_and_current_history(monkeypatch):
    await memory.save_episode(_ALICE_BEFORE, "berlin launch plan", "Good luck")
    seen = []

    def reply(prompt_value):
        seen.append(prompt_value.to_messages()[0].content)
        return messages.AIMessage(content="ok")

    model = runnables.RunnableLambda(reply)
    monkeypatch.setattr(llm_clients, "get_llm", lambda: model)
    state = {
        "question": "berlin launch plan",
        "standalone_question": "berlin launch plan",
        "history": [{"question": "earlier", "response": "in this thread"}],
    }
    out = await orchestrator.general_node(
        state, {"configurable": {orchestrator.CALLER_KEY: _ALICE}}
    )

    assert memory.load_skill("general") in seen[0]
    assert "Good luck" in seen[0]
    assert "in this thread" in seen[0]
    # Working memory is ephemeral: nothing recalled enters the saved state.
    assert "Good luck" not in str(out)


@pytest.mark.parametrize(
    ("intent", "remembered"), [("rag", "the reply"), ("analytics", None)]
)
def test_api_saves_each_chat_but_never_database_answers(
    monkeypatch, intent, remembered
):
    class _Agent:
        async def ainvoke(
            self, state, config
        ):  # pylint: disable=redefined-outer-name
            del state, config  # Unused.
            return {"response": "the reply", "intent": intent}

    saved = []

    async def fake_remember(caller, question, answer):
        saved.append((caller.user_id, caller.is_admin, question, answer))

    monkeypatch.setattr(memory, "remember_turn", fake_remember)
    monkeypatch.setattr(orchestrator._runtime, "agent_app", _Agent())
    key = "memory-test-key-0123456789abcdef"
    monkeypatch.setattr(
        config.get_settings(),
        "api_keys",
        f"alice:user:{security.hash_api_key(key)}",
    )
    response = testclient.TestClient(main.app).post(
        "/rag/chat", json={"message": "hi"}, headers={"X-API-Key": key}
    )
    assert response.json()["response"] == "the reply"
    assert saved == [("alice", False, "hi", remembered)]
