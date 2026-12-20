"""Text-to-SQL analytics over the company database.

A question is turned into SQL by the fast LLM, checked by the guardrails in
this module, run with the read-only database user, and turned back into a
natural-language answer.

Typical usage example:

  answer = await analytics.run_analytics_query("Average salary in HR?")
"""

import decimal
import logging
import re
from typing import Any

from asyncpg import exceptions as asyncpg_exceptions
from langchain_core import prompts

from app.core import db
from app.services import llm_clients

_LOGGER = logging.getLogger(__name__)

# Hardcoded schema description, kept simple and explicit to ground the LLM.
# Update it manually if the schema changes.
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

# Columns only admins may read. The rule is enforced by the database:
# scripts/create_readonly_role.py grants the restricted user every column
# except these. They are also left out of the schema non-admins' SQL is
# generated from, so the LLM does not try to use them.
SENSITIVE_COLUMNS: dict[str, tuple[str, ...]] = {"employees": ("salary",)}

ADMIN_ONLY_MESSAGE = "Salary information is only available to administrators."

# Words that suggest a question is about the sensitive data; only used to
# choose a clearer message for non-admins, never to grant access.
_SENSITIVE_TOPIC = re.compile(
    r"\b(salar(y|ies)|pays?|paid|compensation|wages?|earn(s|ed|ing|ings)?|"
    r"income)\b",
    re.IGNORECASE,
)

_RESTRICTED_SCHEMA_NOTE = (
    "\nNote: some columns are hidden at this access level. Always name the "
    "columns you need explicitly; never use SELECT *.\n"
    "Employee pay (salary, earnings, compensation, who is paid most or least) "
    "is not available. The transactions table holds company expenses, never "
    "pay: do not use it to answer questions about what employees are paid or "
    "earn; output NO_QUERY for those. Questions about spending or expenses "
    "are fine.\n"
)


def _remove_sensitive_columns(schema: str) -> str:
    """Drops the SENSITIVE_COLUMNS lines from a schema description."""
    kept = []
    table = ""
    for line in schema.split("\n"):
        if line.startswith("Table: "):
            table = line.removeprefix("Table: ").strip()
        if line.startswith("  - "):
            column = line.removeprefix("  - ").split(" ", 1)[0]
            if column in SENSITIVE_COLUMNS.get(table, ()):
                continue
        kept.append(line)
    return "\n".join(kept)


# What non-admins' SQL is generated from. SELECT * would fail for them (it
# includes the hidden columns), hence the note.
RESTRICTED_SCHEMA_DESCRIPTION = (
    _remove_sensitive_columns(SCHEMA_DESCRIPTION) + _RESTRICTED_SCHEMA_NOTE
)

SQL_SYSTEM_PROMPT = """\
You are a PostgreSQL expert. Given the schema below, write a single, safe, \
read-only SQL SELECT query that answers the user's question.

Rules:
- ONLY output the raw SQL query, nothing else. No markdown, no explanation, \
no backticks.
- ONLY use SELECT statements. Never use INSERT, UPDATE, DELETE, DROP, ALTER, \
TRUNCATE, or any DDL/DML.
- Never use multiple statements separated by semicolons.
- Use table/column names exactly as given in the schema.
- Always include any columns directly relevant to answering the question \
(e.g. if asked about salary, SELECT the salary column, not just the name).
- If the question cannot be answered with the given schema, output exactly: \
NO_QUERY

Schema:
{schema}
"""

SUMMARY_SYSTEM_PROMPT = (
    "You are an Enterprise AI Co-Pilot. Given a user's question and the raw "
    "SQL query results below, \n"
    "write a concise, human-friendly answer. Use natural language, mention "
    "specific numbers/names from the data.\n"
    "If the results are empty, say no matching data was found.\n"
    "\n"
    "Question: {question}\n"
    "Query Results: {results}\n"
)

NO_QUERY = "NO_QUERY"
MAX_ROWS = 100
_QUERY_TIMEOUT_SECONDS = 5.0

# SQL guardrails. These are a first layer of defence only: the real protection
# is the read-only database role (see scripts/create_readonly_role.py), which
# cannot write whatever SQL reaches it. The checks can therefore be precise
# rather than blunt: they look at the SQL *outside* string literals and
# comments, so a value such as 'Software Update' is not mistaken for a command.

# Write, DDL and admin keywords that must never appear outside strings. INTO
# blocks SELECT ... INTO (which creates a table); MERGE, COPY etc. are writes.
_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|"
    r"EXECUTE|CALL|COPY|INTO|VACUUM|LOCK|REINDEX|CLUSTER|REFRESH)\b",
    re.IGNORECASE,
)

# Standard SQL string literal ('' is an escaped quote), line comment, block
# comment.
_LITERAL_OR_COMMENT = re.compile(
    r"'(?:[^']|'')*'|--[^\n]*|/\*.*?\*/", re.DOTALL
)

# A LIMIT at the very end of the query, optionally followed by OFFSET n.
_TRAILING_LIMIT = re.compile(
    r"\bLIMIT\s+(\d+)(\s+OFFSET\s+\d+)?\s*$", re.IGNORECASE
)

_CODE_FENCE = re.compile(r"^```sql\s*|^```\s*|```$", re.IGNORECASE | re.M)

# Integers below this are printed without separators, so years stay "2024".
_THOUSANDS_SEPARATOR_FROM = 10_000


def _strip_literals_and_comments(sql: str, keep_literals: bool = False) -> str:
    """Blanks out comments, and string literals unless `keep_literals`.

    Literals become a quote-free placeholder, so any quote left over
    afterwards reveals an unterminated literal. Comments become a space.
    """

    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith("'"):
            return token if keep_literals else " _str_ "
        return " "

    return _LITERAL_OR_COMMENT.sub(replace, sql)


def is_safe_select(sql: str) -> bool:
    """Checks that SQL is a single, read-only SELECT (or WITH ... SELECT).

    Keywords and semicolons are only checked outside string literals and
    comments.

    Args:
        sql: The generated SQL.

    Returns:
        True if the query may be run.
    """
    # Postgres escape strings (E'\''), dollar quoting ($$...$$) and
    # backslashes can make this simple scanner disagree with Postgres about
    # where a string ends. Read queries never need them: refuse, don't guess.
    if "\\" in sql or "$" in sql:
        return False

    code = _strip_literals_and_comments(sql).strip().rstrip(";").strip()
    if not code:
        return False
    if "'" in code:  # A leftover quote means an unterminated literal.
        return False
    if not re.match(r"(SELECT|WITH)\b", code, re.IGNORECASE):
        return False
    if ";" in code:  # Stacked statements.
        return False
    return not _FORBIDDEN_KEYWORDS.search(code)


def enforce_limit(sql: str, max_rows: int = MAX_ROWS) -> str:
    """Makes a query return at most `max_rows` rows.

    Comments are removed first: a trailing "-- comment" used to swallow the
    appended LIMIT ("... -- all rows LIMIT 100"), silently disabling it. A
    trailing LIMIT above `max_rows` is lowered; otherwise a LIMIT clause is
    appended on its own line.

    Args:
        sql: A query that passed `is_safe_select`.
        max_rows: The row cap.

    Returns:
        The query with comments removed and the cap applied.
    """
    sql_clean = _strip_literals_and_comments(sql, keep_literals=True)
    sql_clean = sql_clean.strip().rstrip(";").strip()

    # Anchored at the end of the query, a match cannot lie inside a string
    # literal (a literal would end with a quote), so 'LIMIT 5' never counts.
    match = _TRAILING_LIMIT.search(sql_clean)
    if match is None:
        return f"{sql_clean}\nLIMIT {max_rows}"
    if int(match.group(1)) <= max_rows:
        return sql_clean
    return (
        sql_clean[: match.start(1)] + str(max_rows) + sql_clean[match.end(1) :]
    )


async def generate_sql(question: str, schema: str = SCHEMA_DESCRIPTION) -> str:
    """Asks the fast LLM to translate a question into SQL.

    SQL generation from a fixed schema does not need the full model.

    Args:
        question: The user's question.
        schema: The schema description the SQL may use.

    Returns:
        The SQL text with any markdown code fences removed, or NO_QUERY if the
        schema cannot answer the question.
    """
    prompt = prompts.ChatPromptTemplate.from_messages(
        [("system", SQL_SYSTEM_PROMPT), ("human", "{question}")]
    )
    chain = prompt | llm_clients.get_fast_llm()
    response = await chain.ainvoke({"schema": schema, "question": question})
    return _CODE_FENCE.sub("", str(response.content).strip()).strip()


async def execute_query(
    sql: str,
    *,
    include_sensitive: bool,
    timeout: float = _QUERY_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Runs a validated query with a read-only database user.

    Args:
        sql: A query that passed `is_safe_select` and `enforce_limit`.
        include_sensitive: Use the user that may read SENSITIVE_COLUMNS
          (admins); otherwise the restricted user, for whom the database
          refuses any query touching them.
        timeout: Seconds before the query is cancelled.

    Returns:
        One dict per row, keyed by column name.

    Raises:
        asyncpg.PostgresError: The database rejected the query, e.g.
          InsufficientPrivilegeError for a sensitive column.
        TimeoutError: The query took longer than `timeout`.
    """
    if include_sensitive:
        pool = db.get_readonly_pg_pool()
    else:
        pool = db.get_restricted_pg_pool()
    async with pool.acquire() as connection:
        rows = await connection.fetch(sql, timeout=timeout)
    return [dict(row) for row in rows]


async def summarize_results(
    question: str, results: list[dict[str, Any]]
) -> str:
    """Asks the full LLM to turn query results into a natural answer."""
    prompt = prompts.ChatPromptTemplate.from_messages(
        [
            ("system", SUMMARY_SYSTEM_PROMPT),
            ("human", "Summarize the results for me."),
        ]
    )
    chain = prompt | llm_clients.get_llm()
    response = await chain.ainvoke(
        {"question": question, "results": str(results)}
    )
    return str(response.content)


def format_value(value: object) -> str:
    """Formats a single database value for people.

    Postgres returns AVG() and NUMERIC columns as Decimals with many digits
    (e.g. Decimal('96400.000000000000')), which used to be shown verbatim.

    - Decimals with a fractional part, and floats: 2 decimals and thousands
      separators (96400.000000000000 -> "96,400.00").
    - Whole numbers: separators only from 10,000 up, so years and small
      counts stay natural (2024 -> "2024", 125000 -> "125,000").
    - Tiny non-zero values keep 4 significant digits instead of "0.00".
    - Dates and everything else: unchanged.

    Args:
        value: A value from a query result row.

    Returns:
        The formatted text.
    """
    if isinstance(value, bool):  # bool is an int subclass; keep True/False.
        return str(value)
    if isinstance(value, decimal.Decimal) and value.is_finite():
        exponent = value.as_tuple().exponent
        # Integral Decimals (e.g. EXTRACT(YEAR ...)) have exponent >= 0.
        if isinstance(exponent, int) and exponent >= 0:
            value = int(value)
        else:
            value = float(value)
    if isinstance(value, int):
        if abs(value) >= _THOUSANDS_SEPARATOR_FROM:
            return f"{value:,}"
        return str(value)
    if isinstance(value, float):
        if value != 0 and abs(value) < 0.01:
            return f"{value:.4g}"
        return f"{value:,.2f}"
    return str(value)


def _try_trivial_summary(results: list[dict[str, Any]]) -> str | None:
    """Phrases a single-value result directly, saving an LLM call.

    Returns:
        A sentence for a one-row, one-column result (e.g. a COUNT or SUM),
        otherwise None.
    """
    if len(results) != 1 or len(results[0]) != 1:
        return None
    key, value = next(iter(results[0].items()))
    if value is None:  # E.g. AVG() over zero matching rows.
        return "No matching data was found for that query."
    label = key.replace("_", " ")
    return f"The {label} is {format_value(value)}."


async def _execute_for_caller(
    sql: str, include_sensitive: bool
) -> list[dict[str, Any]] | str:
    """Runs the query, or returns the message to show if it fails."""
    try:
        return await execute_query(sql, include_sensitive=include_sensitive)
    except asyncpg_exceptions.InsufficientPrivilegeError:
        # Expected for non-admins whose SQL touched a sensitive column.
        _LOGGER.info("Blocked a query needing admin access. SQL: %s", sql)
        return ADMIN_ONLY_MESSAGE
    # Isolation point around LLM-generated SQL: any failure is logged with the
    # SQL, and the user gets a generic message (the raw database error would
    # expose table and column names).
    except Exception:  # pylint: disable=broad-exception-caught
        _LOGGER.exception("Analytics query execution failed. SQL: %s", sql)
        return (
            "I couldn't run the query for that question. Try rephrasing it, "
            "for example by naming the department, category or time period."
        )


def _refusal(question: str, sql: str, include_sensitive: bool) -> str | None:
    """Returns why generated SQL will not be run, or None if it may run."""
    if sql.strip().upper() == NO_QUERY:
        if not include_sensitive and _SENSITIVE_TOPIC.search(question):
            return ADMIN_ONLY_MESSAGE
        return (
            "I couldn't map that question to the available data "
            "(employees and transactions records)."
        )
    if not is_safe_select(sql):
        return (
            "I generated a query that didn't pass safety validation, so I "
            "won't run it. Try rephrasing your question."
        )
    return None


async def run_analytics_query(
    question: str, *, include_sensitive: bool = False
) -> str:
    """Answers a question from the database: generate, check, run, summarize.

    Never raises for a bad or failing query; the user gets a message asking
    them to rephrase, and details go to the server log only.

    Args:
        question: The user's question.
        include_sensitive: Whether the caller may see SENSITIVE_COLUMNS
          (admins). Defaults to False, so a missing role fails closed.

    Returns:
        The answer text.
    """
    if include_sensitive:
        schema = SCHEMA_DESCRIPTION
    else:
        schema = RESTRICTED_SCHEMA_DESCRIPTION
    sql = await generate_sql(question, schema)
    refusal = _refusal(question, sql, include_sensitive)
    if refusal is not None:
        return refusal

    results = await _execute_for_caller(enforce_limit(sql), include_sensitive)
    if isinstance(results, str):
        return results
    if not results:
        return "No matching data was found for that query."
    trivial = _try_trivial_summary(results)
    if trivial is not None:
        return trivial
    return await summarize_results(question, results)
