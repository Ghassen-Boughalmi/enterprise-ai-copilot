"""Application settings, loaded from environment variables and `.env`.

Typical usage example:

  from app.core import config

  settings = config.get_settings()
  print(settings.project_name)

Field names are matched case-insensitively, so the `.env` file keeps the
conventional upper-case names (for example `POSTGRES_USER=...`).
"""

import functools

import pydantic_settings


class Settings(pydantic_settings.BaseSettings):
    """Runtime configuration for the API, the databases and the LLM provider.

    Attributes:
        project_name: Display name, also used as the assistant's identity.
        debug: Reserved for development-only behaviour.
        postgres_user: Admin (read-write) Postgres user.
        postgres_password: Password of `postgres_user`.
        postgres_server: Postgres host name.
        postgres_port: Postgres port.
        postgres_db: Database name.
        redis_host: Redis host name.
        redis_port: Redis port.
        qdrant_host: Qdrant host name.
        qdrant_port: Qdrant port.
        groq_api_key: API key for the Groq LLM service.
        llm_model: Groq model for answers and summaries.
        fast_llm_model: Groq model for routing, rewriting and SQL generation.
        analytics_db_user: Read-only Postgres user for Text-to-SQL queries.
        analytics_db_password: Password of `analytics_db_user`.
        restricted_analytics_db_user: Read-only Postgres user for non-admin
          Text-to-SQL queries; cannot read sensitive columns (salaries).
        restricted_analytics_db_password: Password of
          `restricted_analytics_db_user`.
        api_keys: Comma-separated `user_id:role:sha256_of_key` entries; empty
          means no key is valid. See `app.core.security`.
        langchain_tracing_v2: Whether LangSmith tracing is enabled.
        langchain_api_key: LangSmith API key.
        langchain_project: LangSmith project name.
        conversation_ttl_days: Days of inactivity after which a conversation's
          stored memory is deleted from Redis.
        memory_enabled: Whether the agent keeps long-term memory of each user.
        memory_consolidate_every: New chats needed before they are distilled
          into facts about the user.
    """

    model_config = pydantic_settings.SettingsConfigDict(env_file=".env")

    project_name: str = "Enterprise AI Co-Pilot"
    debug: bool = True

    postgres_user: str
    postgres_password: str
    postgres_server: str
    postgres_port: int
    postgres_db: str

    redis_host: str
    redis_port: int

    qdrant_host: str
    qdrant_port: int

    groq_api_key: str
    # Groq retires models over time. When a model disappears (404
    # model_not_found), change these in .env instead of the code.
    llm_model: str = "openai/gpt-oss-120b"
    fast_llm_model: str = "openai/gpt-oss-20b"

    analytics_db_user: str = "readonly_ai"
    analytics_db_password: str
    restricted_analytics_db_user: str = "restricted_ai"
    restricted_analytics_db_password: str

    api_keys: str = ""

    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "enterprise-ai-copilot"

    conversation_ttl_days: int = 7

    memory_enabled: bool = True
    memory_consolidate_every: int = 5

    @property
    def database_uri(self) -> str:
        """The Postgres connection URI for the admin (read-write) user."""
        return _postgres_uri(
            self.postgres_user,
            self.postgres_password,
            self.postgres_server,
            self.postgres_port,
            self.postgres_db,
        )

    @property
    def restricted_analytics_database_uri(self) -> str:
        """The Postgres URI for the read-only user without sensitive columns."""
        return _postgres_uri(
            self.restricted_analytics_db_user,
            self.restricted_analytics_db_password,
            self.postgres_server,
            self.postgres_port,
            self.postgres_db,
        )

    @property
    def analytics_database_uri(self) -> str:
        """The Postgres connection URI for the read-only analytics user."""
        return _postgres_uri(
            self.analytics_db_user,
            self.analytics_db_password,
            self.postgres_server,
            self.postgres_port,
            self.postgres_db,
        )


def _postgres_uri(
    user: str, password: str, host: str, port: int, database: str
) -> str:
    """Builds a `postgresql://` connection URI."""
    return f"postgresql://{user}:{password}@{host}:{port}/{database}"


@functools.cache
def get_settings() -> Settings:
    """Returns the process-wide settings, loading them on first use.

    Loading lazily (instead of at import time) means modules can be imported
    without a complete `.env`, and tests can adjust the cached instance with
    `monkeypatch.setattr(config.get_settings(), "field", value)`.

    Raises:
        pydantic.ValidationError: A required setting is missing or invalid.
    """
    # Required fields come from the environment, which mypy cannot see.
    return Settings()  # type: ignore[call-arg]
