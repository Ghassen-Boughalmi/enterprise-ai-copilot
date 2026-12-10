# Container image for the Enterprise AI Co-Pilot API.
#
#   docker compose --profile app up -d --build    # app + databases
#
# Configuration comes from environment variables (see .env.example); the .env
# file itself is never copied into the image (.dockerignore).

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed

WORKDIR /srv

# Dependencies first: this layer is rebuilt only when requirements change.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Run as an unprivileged user, never as root.
RUN useradd --create-home --uid 10001 copilot \
    && mkdir -p "$FASTEMBED_CACHE_PATH" \
    && chown copilot "$FASTEMBED_CACHE_PATH"
USER copilot

# Download the embedding model at build time, so the container starts without
# internet access to Hugging Face. Must match llm_clients.EMBEDDING_MODEL
# (checked by tests/test_deployment.py).
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN python -c "import fastembed; fastembed.TextEmbedding('${EMBEDDING_MODEL}')"

COPY --chown=copilot app/ app/
COPY --chown=copilot scripts/ scripts/
COPY --chown=copilot data/ data/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
