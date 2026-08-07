# Enterprise AI Co-Pilot

FastAPI-based enterprise AI assistant with:
- RAG over internal policy documents (Qdrant)
- Async infrastructure integrations (PostgreSQL, Redis)
- Multi-step orchestration scaffold (LangGraph)
- Analytics node for PostgreSQL text-to-SQL with read-only safety guardrails

## Quick Start

1. Create environment file from template:
	- Copy `.env.example` to `.env`
	- Fill in real values for all required variables (especially `GROQ_API_KEY`)
2. Install dependencies:
	- `pip install -r requirements.txt`
3. Start infrastructure:
	- `docker-compose up -d`
4. Start API:
	- `uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`

## API Endpoints

- `GET /health`
- `POST /rag/ingest`
- `POST /rag/search`
- `POST /rag/generate`
- `POST /rag/chat`

## Analytics Workflow

- The analytics node routes questions to a guarded text-to-SQL pipeline.
- The database seed script lives in `scripts/seed_db.py` and creates sample `employees` and `transactions` tables.
- The generated SQL is constrained to single read-only `SELECT` queries.

## Observability

- LangSmith tracing is enabled entirely through environment variables.
- Set `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY`, and `LANGCHAIN_PROJECT` in `.env` to capture per-node latency, token usage, cost, prompts, and responses.
- The threaded follow-up flow is handled by the `contextualize` step before routing, so short follow-up questions are rewritten into standalone questions before the intent classifier decides whether the request goes to RAG, analytics, or general chat.

## Required Environment Variables

- `PROJECT_NAME`
- `DEBUG`
- `POSTGRES_USER`
- `POSTGRES_PASSWORD`
- `POSTGRES_SERVER`
- `POSTGRES_PORT`
- `POSTGRES_DB`
- `REDIS_HOST`
- `REDIS_PORT`
- `QDRANT_HOST`
- `QDRANT_PORT`
- `GROQ_API_KEY`
- `ANALYTICS_DB_USER`
- `ANALYTICS_DB_PASSWORD`

## Security Notes

- Do not commit `.env` or any real credentials.
- Rotate any API key that was ever committed or shared.
- Keep sample data only under `data/`; place generated outputs under `data/generated/`.
- Create the read-only analytics role with `python scripts/create_readonly_role.py` after setting the analytics DB credentials.

## Additional Project Docs

- `PROJECT_README.md`: detailed architecture and phase plan
- `PROJECT_STATUS.md`: current implementation status and next steps
