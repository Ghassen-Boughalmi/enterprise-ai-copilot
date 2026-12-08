#!/usr/bin/env python3
"""Creates (or updates) the read-only Postgres role used by Text-to-SQL.

The role may connect and SELECT, and nothing else, so LLM-generated SQL can
never change data. Run from the project root after seeding:

  python -m scripts.create_readonly_role
"""

import asyncio

import asyncpg

from app.core import config
from app.core import db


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


async def create_readonly_role() -> None:
    """Connects as the admin user and sets up the read-only role."""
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
    finally:
        await connection.close()


def main() -> None:
    """Runs the role setup."""
    asyncio.run(create_readonly_role())


if __name__ == "__main__":
    main()
