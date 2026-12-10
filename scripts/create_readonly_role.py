#!/usr/bin/env python3
"""Creates (or updates) the read-only Postgres roles used by Text-to-SQL.

Both roles may connect and SELECT, and nothing else, so LLM-generated SQL can
never change data:

- `analytics_db_user` (admins' queries) reads every column of every table,
  including tables created later.
- `restricted_analytics_db_user` (everyone else's queries) reads every column
  except `analytics.SENSITIVE_COLUMNS` (salaries), of the tables that exist
  when this runs. Re-run it after adding tables or re-seeding.

Run from the project root after seeding:

  python -m scripts.create_readonly_role
"""

import asyncio

import asyncpg

from app.core import config
from app.core import db
from app.services import analytics

_LIST_COLUMNS = """
    SELECT table_name, column_name
    FROM information_schema.columns
    WHERE table_schema = 'public'
    ORDER BY table_name, ordinal_position
"""


def _quote_identifier(value: str) -> str:
    """Quotes a Postgres identifier (role or database name)."""
    escaped = value.replace('"', '""')
    return f'"{escaped}"'


def _quote_literal(value: str) -> str:
    """Quotes a Postgres string literal (used for the password)."""
    escaped = value.replace("'", "''")
    return f"'{escaped}'"


async def _create_or_update_role(
    connection: asyncpg.Connection, role: str, password: str
) -> None:
    """Creates the login role, or resets its password if it exists."""
    exists = await connection.fetchval(
        "SELECT 1 FROM pg_roles WHERE rolname = $1", role
    )
    password_literal = _quote_literal(password)
    if exists:
        print(f"Role {role!r} already exists. Updating its password...")
        await connection.execute(
            f"ALTER ROLE {_quote_identifier(role)} "
            f"WITH PASSWORD {password_literal};"
        )
    else:
        print(f"Creating read-only role {role!r}...")
        await connection.execute(
            f"CREATE ROLE {_quote_identifier(role)} "
            f"WITH LOGIN PASSWORD {password_literal};"
        )


async def _grant_read_only(
    connection: asyncpg.Connection, role: str, database: str
) -> None:
    """Grants SELECT on all current and future tables, and nothing else."""
    quoted_role = _quote_identifier(role)
    statements = (
        f"GRANT CONNECT ON DATABASE {_quote_identifier(database)} "
        f"TO {quoted_role};",
        f"GRANT USAGE ON SCHEMA public TO {quoted_role};",
        f"GRANT SELECT ON ALL TABLES IN SCHEMA public TO {quoted_role};",
        "ALTER DEFAULT PRIVILEGES IN SCHEMA public "
        f"GRANT SELECT ON TABLES TO {quoted_role};",
    )
    for statement in statements:
        await connection.execute(statement)


def restricted_grant_statements(
    role: str,
    columns_by_table: dict[str, list[str]],
    sensitive_columns: dict[str, tuple[str, ...]],
) -> list[str]:
    """Builds the statements giving `role` SELECT on all non-sensitive columns.

    Starts by revoking everything, so re-running yields exactly this set.
    Table-level REVOKE also removes earlier column-level grants.

    Args:
        role: The restricted role.
        columns_by_table: Every table's columns, from information_schema.
        sensitive_columns: Columns to withhold, per table.

    Returns:
        SQL statements, in order.
    """
    quoted_role = _quote_identifier(role)
    statements = [
        f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {quoted_role};"
    ]
    for table, columns in sorted(columns_by_table.items()):
        hidden = sensitive_columns.get(table, ())
        allowed = [column for column in columns if column not in hidden]
        if not allowed:
            continue
        column_list = ", ".join(_quote_identifier(c) for c in allowed)
        statements.append(
            f"GRANT SELECT ({column_list}) ON {_quote_identifier(table)} "
            f"TO {quoted_role};"
        )
    return statements


async def _grant_restricted(
    connection: asyncpg.Connection, role: str, database: str
) -> None:
    """Grants SELECT on every column except the sensitive ones."""
    quoted_role = _quote_identifier(role)
    await connection.execute(
        f"GRANT CONNECT ON DATABASE {_quote_identifier(database)} "
        f"TO {quoted_role};"
    )
    await connection.execute(f"GRANT USAGE ON SCHEMA public TO {quoted_role};")
    columns_by_table: dict[str, list[str]] = {}
    for row in await connection.fetch(_LIST_COLUMNS):
        columns_by_table.setdefault(row["table_name"], []).append(
            row["column_name"]
        )
    for statement in restricted_grant_statements(
        role, columns_by_table, analytics.SENSITIVE_COLUMNS
    ):
        await connection.execute(statement)


async def create_readonly_role() -> None:
    """Connects as the admin user and sets up both read-only roles."""
    settings = config.get_settings()
    print("Connecting to PostgreSQL as admin...")
    connection = await db.connect_as_admin()
    try:
        role = settings.analytics_db_user
        await _create_or_update_role(
            connection, role, settings.analytics_db_password
        )
        print("Granting read-only privileges...")
        await _grant_read_only(connection, role, settings.postgres_db)
        print(f"Read-only role {role!r} is ready: SELECT-only on all tables.")

        restricted = settings.restricted_analytics_db_user
        await _create_or_update_role(
            connection, restricted, settings.restricted_analytics_db_password
        )
        print("Granting restricted read-only privileges...")
        await _grant_restricted(connection, restricted, settings.postgres_db)
        print(
            f"Restricted role {restricted!r} is ready: SELECT-only, without "
            "the sensitive columns."
        )
    finally:
        await connection.close()


def main() -> None:
    """Runs the role setup."""
    asyncio.run(create_readonly_role())


if __name__ == "__main__":
    main()
