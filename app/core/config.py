from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "Enterprise AI Co-Pilot"
    DEBUG: bool = True

    POSTGRES_USER: str
    POSTGRES_PASSWORD: str
    POSTGRES_SERVER: str
    POSTGRES_PORT: int
    POSTGRES_DB: str

    REDIS_HOST: str
    REDIS_PORT: int

    QDRANT_HOST: str
    QDRANT_PORT: int

    GROQ_API_KEY: str
    # Groq retires models over time; when a model disappears (404 model_not_found),
    # change these in .env instead of the code. List current models with:
    #   python -c "from groq import Groq; print([m.id for m in Groq().models.list().data])"
    LLM_MODEL: str = "openai/gpt-oss-120b"       # answers and summaries
    FAST_LLM_MODEL: str = "openai/gpt-oss-20b"   # routing, question rewriting, SQL generation

    ANALYTICS_DB_USER: str = "readonly_ai"
    ANALYTICS_DB_PASSWORD: str

    # API authentication: comma-separated "user_id:role:sha256_of_key" entries.
    # Empty means no key is valid (every protected endpoint returns 401).
    # See app/core/security.py and scripts/create_api_key.py.
    API_KEYS: str = ""

    LANGCHAIN_TRACING_V2: bool = False
    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_PROJECT: str = "enterprise-ai-copilot"

    model_config = SettingsConfigDict(env_file=".env")

    @property
    def ASYNC_DATABASE_URI(self) -> str:
        return f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_SERVER}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

    @property
    def ANALYTICS_DATABASE_URI(self) -> str:
        return f"postgresql://{self.ANALYTICS_DB_USER}:{self.ANALYTICS_DB_PASSWORD}@{self.POSTGRES_SERVER}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"


settings = Settings()  # type: ignore[call-arg]  # pydantic-settings loads required fields from .env at runtime