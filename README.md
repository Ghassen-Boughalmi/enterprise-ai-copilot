# Enterprise Financial & Operations AI Co-Pilot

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
- **LLM Provider:** Groq (`llama-3.3-70b-versatile`, free tier)
- **Vector Database:** Qdrant (RAG semantic search)
- **Relational Database:** PostgreSQL (async via `asyncpg`) — separate admin and read-only roles
- **Memory / Checkpointing:** Redis Stack (`AsyncRedisSaver`, RediSearch-backed)
- **Observability:** LangSmith tracing
- **Testing:** pytest + FastAPI `TestClient`
- **Containerization:** Docker & Docker Compose

---

## 📍 Progress

- [x] **Phase 1:** Infrastructure — Docker Compose (Postgres, Qdrant, Redis), async connection pools
- [x] **Phase 2:** RAG retrieval (`/rag/ingest`, `/rag/search`) — chunking + local embeddings + Qdrant
- [x] **Phase 2.5:** RAG generation (`/rag/generate`) — Groq-powered answer synthesis
- [x] **Phase 3:** LangGraph multi-agent orchestration — Router, RAG, Analytics, General nodes
- [x] **Phase 3.5:** Text-to-SQL analytics engine with schema grounding
- [x] **Phase 4:** Redis-backed multi-turn conversation memory (`thread_id`), follow-up resolution
- [x] **Phase 5:** SQL security hardening — read-only DB role, regex validation, `LIMIT` enforcement
- [x] **Phase 6:** Observability — LangSmith tracing on every node
- [ ] **Phase 7:** Deployment / CI pipeline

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

### 5. Run the app
```powershell
python -m app.main
```
The API will be live at `http://localhost:8000`, with interactive docs at
`http://localhost:8000/docs`.

---

## 🧪 Testing
```powershell
docker compose up -d
pytest tests/ -v
```
- `tests/test_analytics.py` and `tests/test_orchestrator.py` — pure-function tests, no Docker needed
- `tests/test_router.py` — full API integration tests, requires Docker running and a valid `.env`

---

## 📡 API Endpoints

| Method | Endpoint         | Description                                              |
|--------|------------------|------------------------------------------------------------|
| GET    | `/health`        | Checks Postgres, Redis, Qdrant connectivity                |
| POST   | `/rag/ingest`    | Chunks and embeds a document into Qdrant                   |
| POST   | `/rag/search`    | Semantic search over ingested documents                    |
| POST   | `/rag/generate`  | RAG: retrieve + generate a direct answer (no agent routing)|
| POST   | `/rag/chat`      | Full multi-agent pipeline with memory (`thread_id`)         |

**Example — `/rag/chat`:**
```json
POST /rag/chat
{
  "message": "What is the home office hardware budget?",
  "thread_id": "user-123"
}
```

---

## 🔒 Security Notes
- The analytics engine (Text-to-SQL) connects to Postgres using a dedicated **read-only**
  role (`readonly_ai`) — it cannot `INSERT`/`UPDATE`/`DELETE`/`DROP` under any circumstances,
  enforced at the database level.
- All LLM-generated SQL is validated to be a single `SELECT` statement before execution,
  and automatically capped with `LIMIT 100`.
- Never commit `.env` — it's already covered in `.gitignore`.