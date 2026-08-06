from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from app.services.rag import generate_rag_response, llm
from app.services.analytics import run_analytics_query


# 1. Define State
class AgentState(TypedDict):
    question: str
    intent: str
    response: str


# Structured output model for classification
class RouteDecision(BaseModel):
    intent: Literal["rag", "analytics", "general"] = Field(
        description="The routing target: 'rag' for policy/docs, 'analytics' for DB/sql/metrics, 'general' for conversational/other."
    )


# 2. Define Nodes

async def router_node(state: AgentState):
    """Classifies user intent to decide graph execution branch."""
    classifier_llm = llm.with_structured_output(RouteDecision)

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an enterprise query classifier.
Categorize the user query into strictly one of these buckets:
- 'rag': Internal company policies, security guidelines, home office budgets, employee handbooks.
- 'analytics': Financial numbers, database reports, metrics, SQL data, user statistics.
- 'general': Greetings, chit-chat, programming questions, general knowledge."""),
        ("human", "{question}")
    ])

    chain = prompt | classifier_llm
    decision = await chain.ainvoke({"question": state["question"]})

    return {"intent": decision.intent}


async def rag_node(state: AgentState):
    """Handles company documentation and policy lookups using Qdrant."""
    answer = await generate_rag_response(state["question"])
    return {"response": answer}


async def analytics_node(state: AgentState):
    """Handles database analytics via Text-to-SQL."""
    answer = await run_analytics_query(state["question"])
    return {"response": answer}


async def general_node(state: AgentState):
    """Handles standard conversational prompts directly."""
    res = await llm.ainvoke(state["question"])
    return {"response": res.content}


# 3. Define Conditional Routing Function
def route_intent(state: AgentState) -> str:
    return state["intent"]


# 4. Build LangGraph Workflow
workflow = StateGraph(AgentState)

workflow.add_node("router", router_node)
workflow.add_node("rag", rag_node)
workflow.add_node("analytics", analytics_node)
workflow.add_node("general", general_node)

workflow.set_entry_point("router")

workflow.add_conditional_edges(
    "router",
    route_intent,
    {
        "rag": "rag",
        "analytics": "analytics",
        "general": "general"
    }
)

workflow.add_edge("rag", END)
workflow.add_edge("analytics", END)
workflow.add_edge("general", END)

agent_app = workflow.compile()