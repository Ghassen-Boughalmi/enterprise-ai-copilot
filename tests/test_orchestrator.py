"""Tests for the agent nodes, with the LLM replaced by a fake.

No network or Groq key is needed: `llm_clients.get_llm`/`get_fast_llm` are
monkeypatched to return a RunnableLambda with a canned reply.
"""

from langchain_core import messages
from langchain_core import runnables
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
        {"question": "Who are you?", "standalone_question": "Who are you?"}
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
