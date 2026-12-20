"""LangGraph agent that answers a chat message with the right pipeline.

Each message flows through four steps:

  contextualize -> router -> rag | analytics | general

`contextualize` rewrites follow-ups ("And HR?") into standalone questions,
`router` classifies the question, and one of the three answer nodes replies.
Conversation history is stored per thread in Redis. The rag and general nodes
also get the caller's long-term memory (see `app.services.memory`).

Typical usage example:

  await orchestrator.init_agent_app()  # Once, at startup.
  agent = orchestrator.get_agent_app()
  result = await agent.ainvoke({"question": "Hi"}, config=thread_config)
"""

import dataclasses
import logging
from typing import Annotated, Any, Literal, TypedDict

from langchain_core import prompts
from langchain_core import runnables
from langgraph import graph
from langgraph.checkpoint.redis import aio as redis_checkpoint
from langgraph.graph import state as langgraph_state
import pydantic

from app.core import config as app_config
from app.services import analytics
from app.services import llm_clients
from app.services import memory
from app.services import rag

_LOGGER = logging.getLogger(__name__)

# Rewrites follow-ups into standalone questions and must leave everything
# else untouched: an earlier version told the model to "include all necessary
# context", so it also injected history into new topics and greetings (e.g.
# "What is Python?" became a question about the home office budget).
CONTEXTUALIZE_SYSTEM_PROMPT = """\
You decide whether the user's latest message depends on the conversation \
history, and if so, rewrite it so it can be understood on its own.

Rewrite ONLY if the message cannot be understood without the history, \
because it:
- refers back to something earlier ("it", "that", "there", "they", \
"the same", "the lowest"), or
- is a fragment that continues the previous question ("And HR?", \
"What about Marketing?").
When rewriting, add only the specific detail being referred to, nothing more.

Otherwise return the message EXACTLY as written, word for word. This \
includes greetings, thanks, small talk, questions about you, and any new \
question on a different topic. Never add facts, numbers or topics from the \
history to a message that did not refer to them.

Examples (history: "Which department has the highest average salary?" / \
"Engineering, at $115,000."):
- "And HR?" -> What is the average salary in the HR department?
- "Who works there?" -> Who works in the Engineering department?
- "Hi! Who are you?" -> Hi! Who are you?
- "What is Python?" -> What is Python?
- "What is the password policy?" -> What is the password policy?

Output ONLY the resulting question, with no quotes or explanation.

Conversation history:
{history}"""

# Identity and scope for the 'general' branch (greetings, small talk, general
# knowledge). Without it the model introduced itself as "ChatGPT, created by
# OpenAI". The rag and analytics branches have their own prompts.
GENERAL_SYSTEM_PROMPT = """\
You are {project_name}, an internal assistant for the company's employees.

What you can do:
- Answer questions about internal company policies and guidelines (for \
example the home office budget, security rules, the employee handbook), \
using the company's documents.
- Answer questions about company data: employees (departments, roles, \
salaries, hire dates, headcounts) and transactions (spending by category, \
amounts, dates).
- Help with general questions, explanations and programming.

Rules:
- When asked who or what you are, introduce yourself as {project_name}, the \
company's internal assistant. Do not say you are ChatGPT, or that you were \
created by OpenAI, Meta or any other AI company.
- Do not invent company-specific facts such as policies, budgets, names or \
figures. If a question needs company information you were not given, ask \
the user to ask it directly, e.g. "What is the home office budget?" or \
"How many employees work in HR?".
- Be concise and professional.

{memory}

Current conversation (only relevant if the message refers to it):
{history}"""

ROUTER_SYSTEM_PROMPT = """\
You are an enterprise query classifier.
Categorize the user query into strictly one of these buckets:
- 'rag': Internal company policies, security guidelines, home office \
budgets, employee handbooks.
- 'analytics': Questions answered from the company database: employee \
records (who works where, names, roles, departments, salaries, hire dates, \
headcounts) and transactions (spending, amounts, categories), plus any \
numbers, reports or statistics about them. Never for what the user says or \
asks about themselves ("I", "my"): the database does not know who is asking.
- 'general': Greetings, chit-chat, questions about the assistant itself, \
programming questions, general knowledge. Also everything the user says or \
asks about themselves ("I work in...", "which team am I in?", "what do you \
remember about me?") and about earlier chats ("what did I ask before?"): \
the assistant answers those from its memory, not from the database or the \
documents."""

# Short or pronoun-containing questions are checked against the history;
# long, clearly standalone ones skip the contextualize LLM call to save cost.
_PRONOUN_HINTS = frozenset(
    {"it", "that", "this", "they", "them", "he", "she", "his", "her", "their"}
)
_AMBIGUOUS_WORD_THRESHOLD = 6
_HISTORY_TURNS_IN_PROMPT = 3
# Key in the run configuration's "configurable" dict holding the caller's
# role ("admin" or "user"), set by the API from the authenticated key.
USER_ROLE_KEY = "user_role"
# Key in the same dict holding the caller (`memory.Caller`) whose long-term
# memory to use. Also set by the API from the authenticated key.
CALLER_KEY = "memory_caller"
# Turns kept in a conversation's stored state. Only the last
# _HISTORY_TURNS_IN_PROMPT reach the LLM; keeping a few more gives headroom,
# while the cap stops long conversations from growing without bound (every
# checkpoint stores the whole state).
MAX_STORED_TURNS = 20
_MINUTES_PER_DAY = 24 * 60

Intent = Literal["rag", "analytics", "general"]


def append_recent_turns(
    existing: list[dict[str, str]], new: list[dict[str, str]]
) -> list[dict[str, str]]:
    """LangGraph reducer for the history: appends, keeps the newest turns.

    Args:
        existing: The stored turns, oldest first.
        new: The turns a node just produced.

    Returns:
        The combined turns, cut to the last MAX_STORED_TURNS.
    """
    return (existing + new)[-MAX_STORED_TURNS:]


class AgentState(TypedDict, total=False):
    """The graph state for one message.

    Attributes:
        question: The user's message as sent.
        standalone_question: The message rewritten to stand on its own.
        intent: Which answer node handles the message.
        response: The answer.
        history: All (question, response) turns of the thread; LangGraph
          appends each node's new turns and keeps the last MAX_STORED_TURNS
          (`append_recent_turns`).
    """

    question: str
    standalone_question: str
    intent: str
    response: str
    history: Annotated[list[dict[str, str]], append_recent_turns]


class RouteDecision(pydantic.BaseModel):
    """The router's classification of a question."""

    intent: Intent = pydantic.Field(
        description=(
            "The routing target: 'rag' for policy/docs, 'analytics' for "
            "DB/sql/metrics, 'general' for conversational/other."
        )
    )


@dataclasses.dataclass
class _Runtime:
    """The compiled agent and its checkpointer, set by `init_agent_app()`."""

    agent_app: langgraph_state.CompiledStateGraph | None = None
    checkpointer: redis_checkpoint.AsyncRedisSaver | None = None


# Mutable global state, deliberately: the compiled agent holds a Redis
# checkpointer that is created once at startup (FastAPI lifespan) and shared
# by every request. Read it with get_agent_app(); tests replace it with
# monkeypatch.setattr(orchestrator._runtime, "agent_app", fake).
_runtime = _Runtime()


def _format_history(
    history: list[dict[str, str]], max_turns: int = _HISTORY_TURNS_IN_PROMPT
) -> str:
    """Formats the last `max_turns` turns as plain text for a prompt."""
    if not history:
        return "No prior conversation."
    return "\n\n".join(
        f"User: {turn['question']}\nAssistant: {turn['response']}"
        for turn in history[-max_turns:]
    )


def _looks_ambiguous(question: str) -> bool:
    """Whether a question is short or contains a pronoun.

    Such questions likely need the history to be understood.
    """
    words = question.strip().split()
    if len(words) <= _AMBIGUOUS_WORD_THRESHOLD:
        return True
    return any(word.strip("?.,!").lower() in _PRONOUN_HINTS for word in words)


def _turn(state: AgentState, answer: str) -> dict[str, Any]:
    """Builds an answer node's state update: the answer and its history turn."""
    return {
        "response": answer,
        "history": [{"question": state["question"], "response": answer}],
    }


async def contextualize_node(state: AgentState) -> dict[str, Any]:
    """Rewrites a follow-up question into a standalone one.

    The LLM is only called when there is history and the question looks
    ambiguous. An empty or truncated rewrite falls back to the original
    question, which is always safer than a blank or half question.

    Args:
        state: Needs "question"; uses "history" if present.

    Returns:
        A state update with "standalone_question".
    """
    history = state.get("history", [])
    question = state["question"]
    if not history or not _looks_ambiguous(question):
        return {"standalone_question": question}

    prompt = prompts.ChatPromptTemplate.from_messages(
        [("system", CONTEXTUALIZE_SYSTEM_PROMPT), ("human", "{question}")]
    )
    chain = prompt | llm_clients.get_fast_llm()
    result = await chain.ainvoke(
        {"history": _format_history(history), "question": question}
    )
    rewritten = str(result.content).strip()
    truncated = result.response_metadata.get("finish_reason") == "length"
    if not rewritten or truncated:
        return {"standalone_question": question}
    return {"standalone_question": rewritten}


async def router_node(state: AgentState) -> dict[str, Any]:
    """Classifies the standalone question as rag, analytics or general.

    Uses the fast model: a three-way classification needs no full reasoning.

    Args:
        state: Needs "standalone_question".

    Returns:
        A state update with "intent".

    Raises:
        TypeError: The model returned something other than a RouteDecision.
    """
    classifier = llm_clients.get_fast_llm().with_structured_output(
        RouteDecision
    )
    prompt = prompts.ChatPromptTemplate.from_messages(
        [("system", ROUTER_SYSTEM_PROMPT), ("human", "{question}")]
    )
    decision = await (prompt | classifier).ainvoke(
        {"question": state["standalone_question"]}
    )
    if not isinstance(decision, RouteDecision):
        raise TypeError(f"Unexpected router output: {type(decision)!r}")
    return {"intent": decision.intent}


async def _working_memory(
    skill_name: str, state: AgentState, run_config: runnables.RunnableConfig
) -> str:
    """Recalls the caller's long-term memory for the current question.

    The result is only used in the prompt, never put into the graph state:
    working memory is ephemeral.
    """
    configurable = run_config.get("configurable") or {}
    return await memory.build_working_memory(
        skill_name, configurable.get(CALLER_KEY), state["standalone_question"]
    )


async def rag_node(
    state: AgentState, config: runnables.RunnableConfig
) -> dict[str, Any]:
    """Answers policy and documentation questions from the documents."""
    answer = await rag.generate_rag_response(
        state["standalone_question"],
        await _working_memory("rag", state, config),
    )
    return _turn(state, answer)


def caller_is_admin(run_config: runnables.RunnableConfig) -> bool:
    """Whether the request was made with an admin API key.

    The role comes from the run configuration that the API builds from the
    authenticated key, never from the conversation state, so nothing a user
    sends can change it. A missing role counts as non-admin (fails closed).
    """
    configurable = run_config.get("configurable") or {}
    return configurable.get(USER_ROLE_KEY) == "admin"


async def analytics_node(
    state: AgentState, config: runnables.RunnableConfig
) -> dict[str, Any]:
    """Answers data questions with the read-only Text-to-SQL pipeline.

    Non-admins query through the restricted database user, which cannot read
    salaries. LangGraph passes the run configuration as `config` (the name
    is required by LangGraph).
    """
    answer = await analytics.run_analytics_query(
        state["standalone_question"], include_sensitive=caller_is_admin(config)
    )
    return _turn(state, answer)


async def general_node(
    state: AgentState, config: runnables.RunnableConfig
) -> dict[str, Any]:
    """Answers conversational and general-knowledge messages.

    The model gets GENERAL_SYSTEM_PROMPT so it answers as the co-pilot rather
    than with its training identity.
    """
    memory_text = await _working_memory("general", state, config)
    prompt = prompts.ChatPromptTemplate.from_messages(
        [("system", GENERAL_SYSTEM_PROMPT), ("human", "{question}")]
    )
    chain = prompt | llm_clients.get_llm()
    response = await chain.ainvoke(
        {
            "project_name": app_config.get_settings().project_name,
            "memory": memory_text,
            "history": _format_history(state.get("history", [])),
            "question": state["standalone_question"],
        }
    )
    return _turn(state, str(response.content))


def route_intent(state: AgentState) -> str:
    """Returns the node name for the router's decision (conditional edge)."""
    return state["intent"]


def _build_workflow() -> graph.StateGraph:
    """Builds the (uncompiled) agent graph."""
    workflow = graph.StateGraph(AgentState)
    workflow.add_node("contextualize", contextualize_node)
    workflow.add_node("router", router_node)
    workflow.add_node("rag", rag_node)
    workflow.add_node("analytics", analytics_node)
    workflow.add_node("general", general_node)

    workflow.set_entry_point("contextualize")
    workflow.add_edge("contextualize", "router")
    workflow.add_conditional_edges(
        "router",
        route_intent,
        {"rag": "rag", "analytics": "analytics", "general": "general"},
    )
    workflow.add_edge("rag", graph.END)
    workflow.add_edge("analytics", graph.END)
    workflow.add_edge("general", graph.END)
    return workflow


async def init_agent_app() -> None:
    """Compiles the agent with Redis-backed conversation memory.

    Must run once at startup, after Redis is reachable.
    """
    settings = app_config.get_settings()
    redis_url = f"redis://{settings.redis_host}:{settings.redis_port}"
    # Idle conversations expire after conversation_ttl_days; reading a
    # conversation restarts its clock, so active ones are kept.
    checkpointer = redis_checkpoint.AsyncRedisSaver(
        redis_url=redis_url,
        ttl={
            "default_ttl": settings.conversation_ttl_days * _MINUTES_PER_DAY,
            "refresh_on_read": True,
        },
    )
    await checkpointer.asetup()
    _runtime.checkpointer = checkpointer
    _runtime.agent_app = _build_workflow().compile(checkpointer=checkpointer)
    _LOGGER.info("Agent compiled with Redis conversation memory.")


def get_agent_app() -> langgraph_state.CompiledStateGraph | None:
    """Returns the compiled agent, or None before `init_agent_app()` ran."""
    return _runtime.agent_app
