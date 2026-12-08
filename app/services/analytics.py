import logging
import re
from decimal import Decimal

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

# --- SQL guardrails ---------------------------------------------------------
# First layer of defence only: the real protection is the read-only database role
# (see scripts/create_readonly_role.py), which cannot write whatever SQL reaches it.
# These checks are therefore allowed to be precise rather than blunt: they look at
# the SQL *outside* string literals and comments, so a value such as
# 'Software Update' no longer gets a harmless query rejected.

# Write/DDL/admin keywords that must never appear in code (outside strings).
# INTO blocks SELECT ... INTO (which creates a table); MERGE/COPY/etc. are writes.
_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|"
    r"EXECUTE|CALL|COPY|INTO|VACUUM|LOCK|REINDEX|CLUSTER|REFRESH)\b",
    re.IGNORECASE,
)

# Standard SQL string literal ('' is an escaped quote), line comment, block comment.
_LITERAL_OR_COMMENT = re.compile(r"'(?:[^']|'')*'|--[^\n]*|/\*.*?\*/", re.DOTALL)

# A LIMIT at the very end of the query (optionally followed by OFFSET n).
_TRAILING_LIMIT = re.compile(r"\bLIMIT\s+(\d+)(\s+OFFSET\s+\d+)?\s*$", re.IGNORECASE)


def _strip_literals_and_comments(sql: str, keep_literals: bool = False) -> str:
    """Blanks out comments, and string literals unless keep_literals is True.
    Literals become a quote-free placeholder (so any quote left over afterwards
    reveals an unterminated literal); comments become a space."""
    def repl(match: re.Match) -> str:
        token = match.group(0)
        if token.startswith("'"):
            return token if keep_literals else " _str_ "
        return " "
    return _LITERAL_OR_COMMENT.sub(repl, sql)


def is_safe_select(sql: str) -> bool:
    """Validates that the SQL is a single, read-only SELECT (or WITH ... SELECT)
    statement. Keywords and semicolons are only checked outside string literals
    and comments."""
    # Postgres escape strings (E'\''), dollar quoting ($$...$$) and backslashes can
    # make our simple scanner disagree with Postgres about where a string ends.
    # The LLM never needs them for read queries, so refuse rather than guess.
    if "\\" in sql or "$" in sql:
        return False

    code = _strip_literals_and_comments(sql).strip().rstrip(";").strip()

    if not code:
        return False
    if "'" in code:
        # A quote left after stripping means an unterminated string literal.
        return False
    if not re.match(r"(SELECT|WITH)\b", code, re.IGNORECASE):
        return False
    if ";" in code:
        # Reject stacked statements
        return False

    return not _FORBIDDEN_KEYWORDS.search(code)


def enforce_limit(sql: str, max_rows: int = 100) -> str:
    """Ensures the query returns at most max_rows rows.
    - Comments are removed first: a trailing "-- comment" used to swallow the
      appended LIMIT ("... -- all rows LIMIT 100"), silently disabling it.
    - A trailing LIMIT above max_rows is lowered to max_rows.
    - Otherwise LIMIT is appended on its own line."""
    sql_clean = _strip_literals_and_comments(sql, keep_literals=True).strip().rstrip(";").strip()

    # Anchored at the end of the query, a match cannot lie inside a string literal
    # (a literal would end with a quote), so 'LIMIT 5' as a value never counts.
    match = _TRAILING_LIMIT.search(sql_clean)
    if match is None:
        return f"{sql_clean}\nLIMIT {max_rows}"
    if int(match.group(1)) <= max_rows:
        return sql_clean
    return sql_clean[: match.start(1)] + str(max_rows) + sql_clean[match.end(1):]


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


def format_value(value: object) -> str:
    """Human-friendly text for a single database value.

    Postgres returns AVG() and NUMERIC columns as Decimals with many digits
    (e.g. Decimal('96400.000000000000')), which used to be shown verbatim.
    - Decimals with a fractional part, and floats: 2 decimals, thousands separators
      (96400.000000000000 -> "96,400.00", 11769.00 -> "11,769.00").
    - Whole numbers: thousands separators only from 10,000 up, so years and small
      counts stay natural (2024 -> "2024", 5 -> "5", 125000 -> "125,000").
    - Dates and everything else: as-is."""
    if isinstance(value, bool):  # bool is a subclass of int; keep True/False
        return str(value)
    if isinstance(value, Decimal) and value.is_finite():
        exponent = value.as_tuple().exponent
        if isinstance(exponent, int) and exponent >= 0:  # integral, e.g. EXTRACT(YEAR ...)
            value = int(value)
        else:
            value = float(value)
    if isinstance(value, int):
        return f"{value:,}" if abs(value) >= 10_000 else str(value)
    if isinstance(value, float):
        if value != 0 and abs(value) < 0.01:
            return f"{value:.4g}"  # don't round tiny values (e.g. ratios) down to 0.00
        return f"{value:,.2f}"
    return str(value)


def _try_trivial_summary(results: list[dict]) -> str | None:
    """If the query returned exactly one row with exactly one column (e.g. a COUNT
    or SUM), format it directly without spending an LLM call on summarization."""
    if len(results) == 1 and len(results[0]) == 1:
        key, value = next(iter(results[0].items()))
        if value is None:  # e.g. AVG() over zero matching rows
            return "No matching data was found for that query."
        label = key.replace("_", " ")
        return f"The {label} is {format_value(value)}."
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
    except Exception:  # noqa: BLE001 — intentional catch-all around a dynamically generated query, logged below
        # Full details (SQL + database error) go to the server log only: the raw
        # database message would expose table/column names to the user.
        logger.exception("Analytics query execution failed. SQL: %s", sql)
        return (
            "I couldn't run the query for that question. "
            "Try rephrasing it, for example by naming the department, category or time period."
        )

    if not results:
        return "No matching data was found for that query."

    trivial = _try_trivial_summary(results)
    if trivial is not None:
        return trivial

    summary = await summarize_results(question, results)
    return summary