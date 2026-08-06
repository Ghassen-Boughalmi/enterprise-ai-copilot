import asyncio
import asyncpg
from app.core.config import settings


def _quote_ident(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _quote_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"

async def create_readonly_role():
    print("⏳ Connecting to PostgreSQL as admin...")
    conn = await asyncpg.connect(
        user=settings.POSTGRES_USER,
        password=settings.POSTGRES_PASSWORD,
        host=settings.POSTGRES_SERVER,
        port=settings.POSTGRES_PORT,
        database=settings.POSTGRES_DB
    )
    try:
        role_exists = await conn.fetchval(
            "SELECT 1 FROM pg_roles WHERE rolname = $1", settings.ANALYTICS_DB_USER
        )
        if role_exists:
            print(f"ℹ️ Role '{settings.ANALYTICS_DB_USER}' already exists. Updating password...")
            await conn.execute(
                f"ALTER ROLE {_quote_ident(settings.ANALYTICS_DB_USER)} WITH PASSWORD {_quote_literal(settings.ANALYTICS_DB_PASSWORD)};"
            )
        else:
            print(f"🔐 Creating read-only role '{settings.ANALYTICS_DB_USER}'...")
            await conn.execute(
                f"CREATE ROLE {_quote_ident(settings.ANALYTICS_DB_USER)} WITH LOGIN PASSWORD {_quote_literal(settings.ANALYTICS_DB_PASSWORD)};"
            )

        print("🔑 Granting read-only privileges...")
        await conn.execute(
            f"GRANT CONNECT ON DATABASE {_quote_ident(settings.POSTGRES_DB)} TO {_quote_ident(settings.ANALYTICS_DB_USER)};"
        )
        await conn.execute(f"GRANT USAGE ON SCHEMA public TO {_quote_ident(settings.ANALYTICS_DB_USER)};")
        await conn.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA public TO {_quote_ident(settings.ANALYTICS_DB_USER)};")
        await conn.execute(
            f"ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO {_quote_ident(settings.ANALYTICS_DB_USER)};"
        )

        print(f"✅ Read-only role '{settings.ANALYTICS_DB_USER}' is ready — SELECT-only on all tables.")
    finally:
        await conn.close()

if __name__ == "__main__":
    asyncio.run(create_readonly_role())