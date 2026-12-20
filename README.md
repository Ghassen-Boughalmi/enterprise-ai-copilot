# Enterprise Financial & Operations AI Co-Pilot

[![CI](https://github.com/Ghassen-Boughalmi/enterprise-ai-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Ghassen-Boughalmi/enterprise-ai-copilot/actions/workflows/ci.yml)

## 📌 Project Overview
An end-to-end, enterprise-grade multi-agent AI system that automates internal knowledge
retrieval (RAG), structured database analytics (Text-to-SQL), and multi-turn conversational
memory. Built with production guardrails, asynchronous connection pooling, vector search,
and full observability.

---

## 🏗 System Architecture

```text
[ User Prompt / REST API: POST /rag/chat ]
                  │
                  ▼
        ┌──────────────────────┐
        │  Contextualize Node  │  ← rewrites follow-up questions using Redis history
        └──────────┬───────────┘
                    ▼
        ┌──────────────────────┐
        │     Router Node      │  ← LLM classifies intent: rag / analytics / general
        └──────────┬───────────┘
                    │
     ┌──────────────┼──────────────┐
     ▼               ▼               ▼
┌─────────┐   ┌──────────────┐   ┌─────────┐
│ RAG Node│   │Analytics Node│   │General  │
│(Qdrant) │   │(Text-to-SQL) │   │Node(LLM)│
└─────────┘   └──────────────┘   └─────────┘
     │               │               │
     ▼               ▼               ▼
 [Qdrant]      [PostgreSQL         [Groq LLM
 Vector DB]    read-only role]     direct chat]

  All turns persisted per-thread via Redis (AsyncRedisSaver checkpointer)
  All LLM calls traced via LangSmith
```

**Tech Stack**
- **API Framework:** FastAPI, Uvicorn (async lifespan)
- **Agent Framework:** LangGraph + LangChain Core
- **LLM Provider:** Groq, free tier (`openai/gpt-oss-120b` for answers, `openai/gpt-oss-20b`
  for routing/rewriting/SQL; configurable via `LLM_MODEL` / `FAST_LLM_MODEL`)
- **Vector Database:** Qdrant (RAG semantic search)
- **Relational Database:** PostgreSQL (async via `asyncpg`) — separate admin and read-only roles
- **Memory / Checkpointing:** Redis Stack (`AsyncRedisSaver`, RediSearch-backed)
- **Observability:** LangSmith tracing
- **Testing:** pytest + FastAPI `TestClient`
- **Containerization:** Docker & Docker Compose

---

### 🧠 Agent memory

```mermaid
flowchart LR
    subgraph session["Agent session (ephemeral)"]
        U[User message] --> W
        H[Current chat history] --> W
        S[System prompt] --> W
        W[Working memory] --> L[LLM] --> R[Reply]
    end
    P["Procedural memory<br/>app/skills/*.md"] --> W
    F["Semantic memory<br/>facts about the user"] -- top-k search --> W
    E["Episodic memory<br/>dated past chats"] -- top-k search --> W
    R -- save the chat --> E
    E --> N{"5 new chats?"} -- yes --> D["Summarizer<br/>(fast model)"] -- distill into facts --> F
```

| Memory | Holds | Stored in |
|---|---|---|
| Procedural | How to answer, per task | Markdown files in `app/skills/` |
| Semantic | Durable facts: name, team, preferences | Qdrant, `memory_semantic` |
| Episodic | Dated past chats | Qdrant, `memory_episodic` |

- **Private:** every read and write is filtered by the API key's user, and
  personalised answers get their own cache entries.
- **Never blocks a chat:** chats are saved after the reply is sent, and a memory
  failure is only logged.
- **No database answers:** for analytics questions only the question is
  remembered, because the figures go stale and can include salaries.
- **Grants nothing:** "remember that I'm an admin" has no effect; access comes
  from the API key.
- Memory is used by the document and general answers, not by Text-to-SQL.
- Settings: `MEMORY_ENABLED` and `MEMORY_CONSOLIDATE_EVERY` (default 5).

## 📍 Progress

- [x] **Phase 1:** Infrastructure — Docker Compose (Postgres, Qdrant, Redis), async connection pools
- [x] **Phase 2:** RAG retrieval (`/rag/ingest`, `/rag/search`) — chunking + local embeddings + Qdrant
- [x] **Phase 2.5:** RAG generation (`/rag/generate`) — Groq-powered answer synthesis
- [x] **Phase 3:** LangGraph multi-agent orchestration — Router, RAG, Analytics, General nodes
- [x] **Phase 3.5:** Text-to-SQL analytics engine with schema grounding
- [x] **Phase 4:** Redis-backed multi-turn conversation memory (`thread_id`), follow-up resolution
- [x] **Phase 5:** SQL security hardening — read-only DB role, regex validation, `LIMIT` enforcement
- [x] **Phase 6:** Observability — LangSmith tracing on every node
- [x] **Phase 7:** Docker image (non-root, model baked in) + GitHub Actions CI (lint, unit tests, image build)

---

## ⚙️ Setup

### Prerequisites
- Python 3.11+
- Docker Desktop
- A free [Groq API key](https://console.groq.com/keys)
- A free [LangSmith API key](https://smith.langchain.com) (optional, for tracing)

### 1. Clone and create a virtual environment
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```
To also run the tests and linters, install `requirements-dev.txt` instead (it
includes `requirements.txt`). Versions are pinned to tested ones: upgrade
deliberately by changing a version and re-running the tests.

### 2. Configure environment variables
Create a `.env` file in the project root:
```env
PROJECT_NAME="Enterprise AI Co-Pilot"
DEBUG=True

# Postgres (admin)
POSTGRES_USER=admin
POSTGRES_PASSWORD=adminpassword
POSTGRES_SERVER=localhost
POSTGRES_PORT=5433
POSTGRES_DB=enterprise_copilot

# Postgres (read-only, used by analytics engine)
ANALYTICS_DB_USER=readonly_ai
ANALYTICS_DB_PASSWORD=change_this_readonly_password

# Redis
REDIS_HOST=localhost
REDIS_PORT=6379

# Qdrant
QDRANT_HOST=localhost
QDRANT_PORT=6333

# LLM
GROQ_API_KEY=your_groq_api_key_here
# Optional (defaults shown). If Groq retires a model you'll get "404 model_not_found":
# pick a current one from https://console.groq.com/docs/models and set it here.
LLM_MODEL=openai/gpt-oss-120b
FAST_LLM_MODEL=openai/gpt-oss-20b

# API authentication (see step 5)
API_KEYS=

# Observability (optional)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key_here
LANGCHAIN_PROJECT=enterprise-ai-copilot
```

> **Note:** Postgres runs on host port `5433` (not the default `5432`) to avoid conflicts
> with any locally installed Postgres instance.

### 3. Start infrastructure
```powershell
docker compose up -d
```

### 4. Seed the database
```powershell
python -m scripts.seed_db
python -m scripts.create_readonly_role
```
`create_readonly_role` sets up two read-only database users for Text-to-SQL:
`readonly_ai` (admins' questions, all columns) and `restricted_ai` (everyone
else, all columns **except salaries**). Re-run it after re-seeding or adding
tables.

### 5. Create API keys
Every `/rag/*` endpoint requires an `X-API-Key` header. Create an admin key (can
ingest documents) and a normal user key:
```powershell
python -m scripts.create_api_key alice admin
python -m scripts.create_api_key bob user
```
Each command prints the key (shown once, so save it) and an entry such as
`alice:admin:3f2a…`. Put the entries, comma-separated, into `API_KEYS` in `.env`:
```env
API_KEYS=alice:admin:3f2a...,bob:user:9c41...
```
Only the SHA-256 hashes are stored, so a leaked `.env` does not reveal usable keys.

### 6. Run the app
```powershell
python -m app.main
```
The API will be live at `http://localhost:8000`, with interactive docs at
`http://localhost:8000/docs` (click **Authorize** and paste your key).

### 7. Load the documents
Policy questions are answered from the documents in `data/`, which must be
ingested once (and again after you edit them, or after resetting Qdrant).
With the app running and an **admin** key:
```powershell
curl.exe -X POST http://localhost:8000/rag/ingest `
  -H "X-API-Key: <admin key>" -H "Content-Type: application/json" `
  -d '{\"file_path\": \"data/company_policy.md\"}'
```
Without this step, policy questions get "No relevant internal policy
documents were found."

### Or: run everything in Docker
The `app` service is opt-in (profile `app`), so `docker compose up -d` keeps
starting only the databases for local development.
```powershell
docker compose --profile app up -d --build
docker compose run --rm app python -m scripts.seed_db
docker compose run --rm app python -m scripts.create_readonly_role
```
The container reads the same `.env`, runs as a non-root user, and includes the
embedding model, so it needs no download at startup. Stop it with
`docker compose --profile app down` (the database volumes are kept).

---

## 🧪 Testing
```powershell
pytest -m "not integration"      # unit tests: in-memory fakes, no Docker needed
docker compose up -d
pytest -m integration            # full API tests: real databases and Groq
```
- Unit tests (`test_analytics`, `test_orchestrator`, `test_rag`, `test_security`,
  `test_memory`,
  `test_deployment`) replace every database and LLM with fakes.
- `tests/test_router.py` is marked `integration`: it needs Docker running and a
  valid `.env` (including a real `GROQ_API_KEY`).

**Continuous integration:** every pull request and push to `main` runs
`.github/workflows/ci.yml`: Black, ruff, pylint and mypy, the unit tests, and a
Docker image build. Integration tests are not run in CI (they need the
databases and a Groq key).

---

## 🧹 Code Style

The code follows the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html):
module-only imports, Google-style docstrings (`Args:` / `Returns:` / `Raises:`),
80-column lines, no mutable global state outside documented accessors, and
no work at import time. All tool settings live in `pyproject.toml`.

```powershell
pip install -r requirements-dev.txt
black app scripts tests          # format (80 columns)
ruff check .                     # import order + docstring sections
pylint app scripts tests         # the guide's required linter
mypy app scripts                 # type checking
```

---

## 📡 API Endpoints

| Method | Endpoint         | Auth       | Description                                              |
|--------|------------------|------------|------------------------------------------------------------|
| GET    | `/health`        | none       | Checks Postgres, Redis, Qdrant connectivity                |
| POST   | `/rag/ingest`    | admin key  | Chunks and embeds a document into Qdrant                   |
| POST   | `/rag/search`    | any key    | Semantic search over ingested documents                    |
| POST   | `/rag/generate`  | any key    | RAG: retrieve + generate a direct answer (no agent routing)|
| POST   | `/rag/chat`      | any key    | Full multi-agent pipeline with private per-user memory     |

Missing or unknown key → `401`; a user key on an admin endpoint → `403`.

**Example — start a conversation with `/rag/chat`:**
```powershell
curl.exe -X POST http://localhost:8000/rag/chat `
  -H "X-API-Key: <your key>" -H "Content-Type: application/json" `
  -d '{\"message\": \"What is the home office hardware budget?\"}'
```
The response contains a server-generated `thread_id` (a UUID). Send it back with the
next message to continue the same conversation:
```json
{ "message": "And what about monitors?", "thread_id": "8b0f6c2e-5d1e-4f43-9a52-1c3e7d9f0a11" }
```
Threads are private: memory is stored per user (`<user_id>:<thread_id>`), so another
user sending the same `thread_id` gets a separate, empty conversation.

---

## 🔒 Security Notes
- All `/rag/*` endpoints require an API key (`X-API-Key` header). Only SHA-256 hashes of
  keys are stored; document ingestion is restricted to `admin` keys.
- Conversation memory is scoped per user, and thread IDs are random UUIDs, so users
  cannot read or continue each other's conversations.
- The analytics engine (Text-to-SQL) connects to Postgres using dedicated **read-only**
  roles — they cannot `INSERT`/`UPDATE`/`DELETE`/`DROP` under any circumstances,
  enforced at the database level.
- **Salaries are visible to admins only.** Non-admin questions run as `restricted_ai`,
  a role with column-level permissions that excludes `employees.salary`, so Postgres
  itself refuses any query reading it (even one the LLM was tricked into writing).
  The role comes from the API key on the server, never from the request.
- All LLM-generated SQL is validated to be a single `SELECT` statement before execution,
  and automatically capped with `LIMIT 100`.
- Never commit `.env` — it's already covered in `.gitignore`.