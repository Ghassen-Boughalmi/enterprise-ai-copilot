import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.agents import orchestrator
from app.agents.orchestrator import _format_history, route_intent

# --- route_intent ---

def test_route_intent_returns_rag():
    state = {"intent": "rag"}
    assert route_intent(state) == "rag"


def test_route_intent_returns_analytics():
    state = {"intent": "analytics"}
    assert route_intent(state) == "analytics"


def test_route_intent_returns_general():
    state = {"intent": "general"}
    assert route_intent(state) == "general"


# --- _format_history ---

def test_format_history_empty_returns_placeholder():
    assert _format_history([]) == "No prior conversation."


def test_format_history_single_turn():
    history = [{"question": "What is X?", "response": "X is Y."}]
    result = _format_history(history)
    assert "User: What is X?" in result
    assert "Assistant: X is Y." in result


def test_format_history_limits_to_max_turns():
    history = [
        {"question": f"Q{i}", "response": f"A{i}"} for i in range(5)
    ]
    result = _format_history(history, max_turns=3)
    # Only the last 3 turns should appear
    assert "Q0" not in result
    assert "Q1" not in result
    assert "Q4" in result
    assert result.count("User:") == 3


def test_format_history_preserves_order():
    history = [
        {"question": "first", "response": "resp1"},
        {"question": "second", "response": "resp2"},
    ]
    result = _format_history(history, max_turns=3)
    assert result.index("first") < result.index("second")

# --- contextualize_node fallback ---

class _FakeLLM:
    """Stands in for fast_llm: returns a fixed reply with a given finish_reason."""

    def __init__(self, content, finish_reason="stop"):
        self.reply = AIMessage(content=content, response_metadata={"finish_reason": finish_reason})

    def __call__(self, _prompt_value):
        return self.reply


_HISTORY = [{"question": "Highest average salary?", "response": "Engineering."}]


@pytest.mark.parametrize(
    ("content", "finish_reason", "expected"),
    [
        ("Who works in the Engineering department?", "stop", "Who works in the Engineering department?"),
        ("", "stop", "Who works there?"),                         # empty rewrite -> original
        ("   ", "stop", "Who works there?"),                      # blank rewrite -> original
        ("Who works in the Engin", "length", "Who works there?"),  # cut off -> original
    ],
)
@pytest.mark.asyncio
async def test_contextualize_falls_back_to_original_question(monkeypatch, content, finish_reason, expected):
    monkeypatch.setattr(orchestrator, "fast_llm", RunnableLambda(_FakeLLM(content, finish_reason)))
    out = await orchestrator.contextualize_node({"question": "Who works there?", "history": _HISTORY})
    assert out["standalone_question"] == expected


# --- general_node identity ---

@pytest.mark.asyncio
async def test_general_node_sends_identity_system_prompt(monkeypatch):
    """The general branch must give the model its co-pilot identity; without a system
    prompt it introduced itself as "ChatGPT, created by OpenAI"."""
    seen = []

    def fake_llm(prompt_value):
        seen.append(prompt_value.to_messages())
        return AIMessage(content="Hello!")

    monkeypatch.setattr(orchestrator, "llm", RunnableLambda(fake_llm))
    monkeypatch.setattr(orchestrator.settings, "PROJECT_NAME", "Acme Co-Pilot")

    out = await orchestrator.general_node({"question": "Who are you?", "standalone_question": "Who are you?"})

    system, human = seen[0]
    assert system.type == "system"
    assert "You are Acme Co-Pilot" in system.content
    assert "ChatGPT" in system.content  # the explicit "do not say you are ChatGPT" rule
    assert human.content == "Who are you?"
    assert out == {"response": "Hello!", "history": [{"question": "Who are you?", "response": "Hello!"}]}
