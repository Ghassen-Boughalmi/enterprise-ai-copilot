from app.agents.orchestrator import route_intent, _format_history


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