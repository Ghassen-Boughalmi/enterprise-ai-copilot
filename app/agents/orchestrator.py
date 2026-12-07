import operator
from typing import Annotated, TypedDict, Literal

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.services.rag import generate_rag_response, llm, fast_llm
from app.services.analytics import run_analytics_query
from app.core.config import settings


class AgentState(TypedDict):
    question: str
    standalone_question: str
    intent: str
    response: str
    history: Annotated[list, operator.add]


class RouteDecision(BaseModel):
    intent: Literal["rag", "analytics", "general"] = Field(
        description="The routing target: 'rag' for policy/docs, 'analytics' for DB/sql/metrics, 'general' for conversational/other."
    )


# Short/ambiguous questions are worth checking against history; long, clearly
# standalone questions skip the contextualize LLM call entirely to save cost.
_PRONOUN_HINTS = {"it", "that", "this", "they", "them", "he", "she", "his", "her", "their"}
_AMBIGUOUS_WORD_THRESHOLD = 6

# Rewrites follow-ups into standalone questions. It must leave everything else
# untouched: an earlier version told the model to "include all necessary context",
# so it also injected history into new topics and greetings (e.g. "What is Python?"
# became a question about the home office budget, and greetings got routed to
# analytics after a salary question).
CONTEXTUALIZE_SYSTEM_PROMPT = """You decide whether the user's latest message depends on the conversation history, and if so, rewrite it so it can be understood on its own.

Rewrite ONLY if the message cannot be understood without the history, because it:
- refers back to something earlier ("it", "that", "there", "they", "the same", "the lowest"), or
- is a fragment that continues the previous question ("And HR?", "What about Marketing?").
When rewriting, add only the specific detail being referred to, nothing more.

Otherwise return the message EXACTLY as written, word for word. This includes greetings, thanks, small talk, questions about you, and any new question on a different topic. Never add facts, numbers or topics from the history to a message that did not refer to them.

Examples (history: "Which department has the highest average salary?" / "Engineering, at $115,000."):
- "And HR?" -> What is the average salary in the HR department?
- "Who works there?" -> Who works in the Engineering department?
- "Hi! Who are you?" -> Hi! Who are you?
- "What is Python?" -> What is Python?
- "What is the password policy?" -> What is the password policy?

Output ONLY the resulting question, with no quotes or explanation.

Conversation history:
{history}"""

# Identity and scope for the 'general' branch (greetings, small talk, general
# knowledge). The rag and analytics branches have their own prompts.
GENERAL_SYSTEM_PROMPT = """You are {project_name}, an internal assistant for the company's employees.

What you can do:
- Answer questions about internal company policies and guidelines (for example the home office budget, security rules, the employee handbook), using the company's documents.
- Answer questions about company data: employees (departments, roles, salaries, hire dates, headcounts) and transactions (spending by category, amounts, dates).
- Help with general questions, explanations and programming.

Rules:
- When asked who or what you are, introduce yourself as {project_name}, the company's internal assistant. Do not say you are ChatGPT, or that you were created by OpenAI, Meta or any other AI company.
- Do not invent company-specific facts such as policies, budgets, names or figures. If a question needs company information you were not given, ask the user to ask it directly, e.g. "What is the home office budget?" or "How many employees work in HR?".
- Be concise and professional."""

ROUTER_SYSTEM_PROMPT = """You are an enterprise query classifier.
Categorize the user query into strictly one of these buckets:
- 'rag': Internal company policies, security guidelines, home office budgets, employee handbooks.
- 'analytics': Questions answered from the company database: employee records (who works where, names, roles, departments, salaries, hire dates, headcounts) and transactions (spending, amounts, categories), plus any numbers, reports or statistics about them.
- 'general': Greetings, chit-chat, questions about the assistant itself, programming questions, general knowledge."""


def _format_history(history: list, max_turns: int = 3) -> str:
    """Formats the last N turns of conversation into a plain-text block for prompt context."""
    if not history:
        return "No prior conversation."
    recent = history[-max_turns:]
    return "\n\n".join(f"User: {t['question']}\nAssistant: {t['response']}" for t in recent)


def _looks_ambiguous(question: str) -> bool:
    """Heuristic: short questions or ones containing an unresolved pronoun likely
    need history context to be understood correctly."""
    words = question.strip().split()
    if len(words) <= _AMBIGUOUS_WORD_THRESHOLD:
        return True
    return any(w.strip("?.,!").lower() in _PRONOUN_HINTS for w in words)


async def contextualize_node(state: AgentState):
    """Rewrites follow-up questions into standalone questions using conversation
    history — but only calls the LLM when the question is genuinely short or
    contains an ambiguous pronoun, to avoid paying for a rewrite on questions
    that are already standalone."""
    history = state.get("history", [])
    question = state["question"]

    if not history or not _looks_ambiguous(question):
        return {"standalone_question": question}

    prompt = ChatPromptTemplate.from_messages([
        ("system", CONTEXTUALIZE_SYSTEM_PROMPT),
        ("human", "{question}")
    ])
    chain = prompt | fast_llm
    result = await chain.ainvoke({"history": _format_history(history), "question": question})
    rewritten = str(result.content).strip()
    # Safety net: an empty or truncated rewrite (model hit max_tokens) would send a
    # blank or half question to the router. The original question is always safer.
    if not rewritten or result.response_metadata.get("finish_reason") == "length":
        return {"standalone_question": question}
    return {"standalone_question": rewritten}


async def router_node(state: AgentState):
    """Classifies the standalone question into rag / analytics / general so the graph
    can branch to the right specialized node. Uses the cheap/fast model since
    3-way classification doesn't need full reasoning capability."""
    classifier_llm = fast_llm.with_structured_output(RouteDecision)
    prompt = ChatPromptTemplate.from_messages([
        ("system", ROUTER_SYSTEM_PROMPT),
        ("human", "{question}")
    ])
    chain = prompt | classifier_llm
    decision = await chain.ainvoke({"question": state["standalone_question"]})
    assert isinstance(decision, RouteDecision)
    return {"intent": decision.intent}


async def rag_node(state: AgentState):
    """Handles company documentation and policy lookups using Qdrant + Groq."""
    answer = await generate_rag_response(state["standalone_question"])
    return {"response": answer, "history": [{"question": state["question"], "response": answer}]}


async def analytics_node(state: AgentState):
    """Handles database analytics via the Text-to-SQL pipeline (schema-grounded,
    read-only, LIMIT-enforced)."""
    answer = await run_analytics_query(state["standalone_question"])
    return {"response": answer, "history": [{"question": state["question"], "response": answer}]}


async def general_node(state: AgentState):
    """Handles conversational/general-knowledge prompts directly, with no retrieval step.
    Uses GENERAL_SYSTEM_PROMPT so the model answers as the co-pilot: without it the
    model fell back to its training identity ("I'm ChatGPT, created by OpenAI")."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", GENERAL_SYSTEM_PROMPT),
        ("human", "{question}")
    ])
    chain = prompt | llm
    res = await chain.ainvoke({"project_name": settings.PROJECT_NAME, "question": state["standalone_question"]})
    answer = str(res.content)
    return {"response": answer, "history": [{"question": state["question"], "response": answer}]}


def route_intent(state: AgentState) -> str:
    """Conditional-edge selector: reads the classified intent to pick the next node."""
    return state["intent"]


workflow = StateGraph(AgentState)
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
    {"rag": "rag", "analytics": "analytics", "general": "general"}
)

workflow.add_edge("rag", END)
workflow.add_edge("analytics", END)
workflow.add_edge("general", END)

# Compiled graph app - set during FastAPI startup via init_agent_app()
agent_app = None
_checkpointer = None


async def init_agent_app():
    """Initializes the Redis checkpointer and compiles the graph with memory support.
    Must run once at FastAPI startup, after Redis itself is reachable."""
    global agent_app, _checkpointer
    redis_url = f"redis://{settings.REDIS_HOST}:{settings.REDIS_PORT}"
    _checkpointer = AsyncRedisSaver(redis_url=redis_url)
    await _checkpointer.asetup()
    agent_app = workflow.compile(checkpointer=_checkpointer)
    print("✅ LangGraph compiled with Redis checkpointer (conversation memory enabled).")