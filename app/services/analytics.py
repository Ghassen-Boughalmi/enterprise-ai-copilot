import logging
import re

from langchain_core.prompts import ChatPromptTemplate

from app.core.db import db_pools
from app.services.rag import fast_llm, llm

logger = logging.getLogger(__name__)

# Hardcoded schema description (kept simple and explicit for the LLM's grounding).
# Update this manually if the schema changes.
SCHEMA_DESCRIPTION = """
Table: employees
  - id (INTEGER, primary key)
  - name (VARCHAR)
  - role (VARCHAR)
  - department (VARCHAR)
  - salary (NUMERIC)
  - hired_date (DATE)

Table: transactions
  - id (INTEGER, primary key)
  - employee_id (INTEGER, foreign key -> employees.id)
  - category (VARCHAR)
  - amount (NUMERIC)
  - department (VARCHAR)
  - transaction_date (DATE)
"""

SQL_SYSTEM_PROMPT = """You are a PostgreSQL expert. Given the schema below, write a single, safe, read-only SQL SELECT query that answers the user's question.

Rules:
- ONLY output the raw SQL query, nothing else. No markdown, no explanation, no backticks.
- ONLY use SELECT statements. Never use INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, or any DDL/DML.
- Never use multiple statements separated by semicolons.
- Use table/column names exactly as given in the schema.
- Always include any columns directly relevant to answering the question (e.g. if asked about salary, SELECT the salary column, not just the name).
- If the question cannot be answered with the given schema, output exactly: NO_QUERY

Schema:
{schema}
"""

SUMMARY_SYSTEM_PROMPT = """You are an Enterprise AI Co-Pilot. Given a user's question and the raw SQL query results below, 
write a concise, human-friendly answer. Use natural language, mention specific numbers/names from the data.
If the results are empty, say no matching data was found.

Question: {question}
Query Results: {results}
"""

# Basic safety guardrail: only allow single SELECT statements
_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|EXECUTE|CALL)\b",
    re.IGNORECASE
)

_LIMIT_PATTERN = re.compile(r"\bLIMIT\s+\d+\b", re.IGNORECASE)


def is_safe_select(sql: str) -> bool:
    """Validates that the SQL is a single, read-only SELECT statement."""
    sql_clean = sql.strip().rstrip(";").strip()

    if not sql_clean:
        return False
    if not sql_clean.upper().startswith("SELECT"):
        return False
    if ";" in sql_clean:
        # Reject stacked statements
        return False

    return not _FORBIDDEN_KEYWORDS.search(sql_clean)


def enforce_limit(sql: str, max_rows: int = 100) -> str:
    """Ensures the query has a LIMIT clause; appends one if missing."""
    sql_clean = sql.strip().rstrip(";").strip()
    if _LIMIT_PATTERN.search(sql_clean):
        return sql_clean
    return f"{sql_clean} LIMIT {max_rows}"


async def generate_sql(question: str) -> str:
    """Uses a fast/cheap LLM to convert a natural language question into a SQL query.
    SQL generation from a fixed schema doesn't need the full reasoning model."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", SQL_SYSTEM_PROMPT),
        ("human", "{question}")
    ])
    chain = prompt | fast_llm
    response = await chain.ainvoke({"schema": SCHEMA_DESCRIPTION, "question": question})
    sql = str(response.content).strip()
    # Strip potential markdown code fences just in case the LLM adds them
    sql = re.sub(r"^```sql\s*|^```\s*|```$", "", sql, flags=re.IGNORECASE | re.MULTILINE).strip()
    return sql


async def execute_query(sql: str, timeout: float = 5.0) -> list[dict]:
    """Executes a validated read-only SQL query against Postgres with a timeout."""
    assert db_pools.readonly_pg_pool is not None, "Read-only pool not initialized"
    async with db_pools.readonly_pg_pool.acquire() as conn:
        rows = await conn.fetch(sql, timeout=timeout)
        return [dict(row) for row in rows]


async def summarize_results(question: str, results: list) -> str:
    """Uses the full LLM to turn raw query results into a natural-language answer."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", SUMMARY_SYSTEM_PROMPT),
        ("human", "Summarize the results for me.")
    ])
    chain = prompt | llm
    response = await chain.ainvoke({"question": question, "results": str(results)})
    return str(response.content)


def _try_trivial_summary(results: list[dict]) -> str | None:
    """If the query returned exactly one row with exactly one column (e.g. a COUNT
    or SUM), format it directly without spending an LLM call on summarization."""
    if len(results) == 1 and len(results[0]) == 1:
        key, value = next(iter(results[0].items()))
        label = key.replace("_", " ")
        return f"The {label} is {value}."
    return None


async def run_analytics_query(question: str) -> str:
    """Full text-to-SQL pipeline: generate SQL, validate, execute, summarize."""
    sql = await generate_sql(question)

    if sql.strip().upper() == "NO_QUERY":
        return "I couldn't map that question to the available data (employees and transactions records)."

    if not is_safe_select(sql):
        return "I generated a query that didn't pass safety validation, so I won't run it. Try rephrasing your question."

    sql = enforce_limit(sql)

    try:
        results = await execute_query(sql)
    except Exception as e:  # noqa: BLE001 — intentional catch-all around a dynamically generated query, logged above
        logger.exception("Analytics query execution failed. SQL: %s", sql)
        return f"The query failed to execute: {e}"

    if not results:
        return "No matching data was found for that query."

    trivial = _try_trivial_summary(results)
    if trivial is not None:
        return trivial

    summary = await summarize_results(question, results)
    return summary