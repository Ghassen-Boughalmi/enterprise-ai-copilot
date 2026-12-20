"""Tests for the agent nodes, with the LLM replaced by a fake.

No network or Groq key is needed: `llm_clients.get_llm`/`get_fast_llm` are
monkeypatched to return a RunnableLambda with a canned reply.
"""

import typing

from langchain_core import messages
from langchain_core import runnables
from langgraph.checkpoint import memory
import pytest

from app.agents import orchestrator
from app.core import config
from app.services import llm_clients


def _fake_llm_factory(reply_function):
    """Returns a `get_*llm` replacement whose model calls `reply_function`."""
    model = runnables.RunnableLambda(reply_function)
    return lambda: model


# --- route_intent ---


@pytest.mark.parametrize("intent", ["rag", "analytics", "general"])
def test_route_intent_returns_intent(intent):
    assert orchestrator.route_intent({"intent": intent}) == intent


# --- _format_history ---


def test_format_history_empty_returns_placeholder():
    assert orchestrator._format_history([]) == "No prior conversation."


def test_format_history_single_turn():
    history = [{"question": "What is X?", "response": "X is Y."}]
    result = orchestrator._format_history(history)
    assert "User: What is X?" in result
    assert "Assistant: X is Y." in result


def test_format_history_limits_to_max_turns():
    history = [{"question": f"Q{i}", "response": f"A{i}"} for i in range(5)]
    result = orchestrator._format_history(history, max_turns=3)
    assert "Q0" not in result
    assert "Q1" not in result
    assert "Q4" in result
    assert result.count("User:") == 3


def test_format_history_preserves_order():
    history = [
        {"question": "first", "response": "resp1"},
        {"question": "second", "response": "resp2"},
    ]
    result = orchestrator._format_history(history, max_turns=3)
    assert result.index("first") < result.index("second")


# --- contextualize_node fallback ---

_HISTORY = [{"question": "Highest average salary?", "response": "Engineering."}]


@pytest.mark.parametrize(
    ("content", "finish_reason", "expected"),
    [
        (
            "Who works in the Engineering department?",
            "stop",
            "Who works in the Engineering department?",
        ),
        ("", "stop", "Who works there?"),  # Empty rewrite -> original.
        ("   ", "stop", "Who works there?"),  # Blank rewrite -> original.
        ("Who works in the Engin", "length", "Who works there?"),  # Cut off.
    ],
)
@pytest.mark.asyncio
async def test_contextualize_falls_back_to_original_question(
    monkeypatch, content, finish_reason, expected
):
    reply = messages.AIMessage(
        content=content, response_metadata={"finish_reason": finish_reason}
    )
    monkeypatch.setattr(
        llm_clients, "get_fast_llm", _fake_llm_factory(lambda _: reply)
    )
    out = await orchestrator.contextualize_node(
        {"question": "Who works there?", "history": _HISTORY}
    )
    assert out["standalone_question"] == expected


# --- general_node identity ---


@pytest.mark.asyncio
async def test_general_node_sends_identity_system_prompt(monkeypatch):
    """Without a system prompt the model called itself "ChatGPT"."""
    seen = []

    def reply(prompt_value):
        seen.append(prompt_value.to_messages())
        return messages.AIMessage(content="Hello!")

    monkeypatch.setattr(llm_clients, "get_llm", _fake_llm_factory(reply))
    monkeypatch.setattr(config.get_settings(), "project_name", "Acme Co-Pilot")

    out = await orchestrator.general_node(
        {"question": "Who are you?", "standalone_question": "Who are you?"}, {}
    )

    system, human = seen[0]
    assert system.type == "system"
    assert "You are Acme Co-Pilot" in system.content
    assert "ChatGPT" in system.content  # The "do not say ChatGPT" rule.
    assert human.content == "Who are you?"
    assert out == {
        "response": "Hello!",
        "history": [{"question": "Who are you?", "response": "Hello!"}],
    }


# --- Conversation memory limits ---


def test_history_keeps_only_the_newest_turns():
    existing = [{"question": f"Q{i}", "response": "A"} for i in range(25)]
    new = [{"question": "latest", "response": "A"}]

    result = orchestrator.append_recent_turns(existing, new)

    assert len(result) == orchestrator.MAX_STORED_TURNS
    assert result[-1]["question"] == "latest"
    assert result[0]["question"] == f"Q{26 - orchestrator.MAX_STORED_TURNS}"


def test_history_reducer_is_wired_into_the_state():
    hints = typing.get_type_hints(orchestrator.AgentState, include_extras=True)
    assert orchestrator.append_recent_turns in hints["history"].__metadata__


@pytest.mark.asyncio
async def test_conversations_expire_when_idle(monkeypatch):
    created = {}

    # These abstract methods are unimplemented in LangGraph's InMemorySaver.
    class _FakeSaver(memory.InMemorySaver):  # pylint: disable=abstract-method
        """An in-memory saver that records the arguments it was built with."""

        def __init__(self, **kwargs):
            created.update(kwargs)
            super().__init__()

        async def asetup(self):
            pass

    # A private holder, so the compiled test agent never leaks into other tests.
    monkeypatch.setattr(orchestrator, "_runtime", orchestrator._Runtime())

    monkeypatch.setattr(
        orchestrator.redis_checkpoint, "AsyncRedisSaver", _FakeSaver
    )
    monkeypatch.setattr(config.get_settings(), "conversation_ttl_days", 2)

    await orchestrator.init_agent_app()

    assert created["ttl"] == {
        "default_ttl": 2 * 24 * 60,
        "refresh_on_read": True,
    }
    assert orchestrator.get_agent_app() is not None


# --- Caller role for analytics ---


@pytest.mark.parametrize(
    ("run_config", "expected"),
    [
        ({"configurable": {"user_role": "admin"}}, True),
        ({"configurable": {"user_role": "user"}}, False),
        ({"configurable": {}}, False),  # Missing role fails closed.
        ({}, False),
    ],
)
def test_caller_is_admin(run_config, expected):
    assert orchestrator.caller_is_admin(run_config) is expected


@pytest.mark.asyncio
async def test_analytics_node_passes_the_callers_access(monkeypatch):
    seen = []

    async def fake_query(question, *, include_sensitive):
        seen.append(include_sensitive)
        return f"answer to {question}"

    monkeypatch.setattr(
        orchestrator.analytics, "run_analytics_query", fake_query
    )
    state = {"question": "q", "standalone_question": "q"}

    await orchestrator.analytics_node(
        state, {"configurable": {"user_role": "user"}}
    )
    await orchestrator.analytics_node(
        state, {"configurable": {"user_role": "admin"}}
    )

    assert seen == [False, True]
