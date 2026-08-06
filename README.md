# Enterprise AI Co-Pilot

FastAPI-based enterprise AI assistant with:
- RAG over internal policy documents (Qdrant)
- Async infrastructure integrations (PostgreSQL, Redis)
- Multi-step orchestration scaffold (LangGraph)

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

## Security Notes

- Do not commit `.env` or any real credentials.
- Rotate any API key that was ever committed or shared.
- Keep sample data only under `data/`; place generated outputs under `data/generated/`.

## Additional Project Docs

- `PROJECT_README.md`: detailed architecture and phase plan
- `PROJECT_STATUS.md`: current implementation status and next steps
