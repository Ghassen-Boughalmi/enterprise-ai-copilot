"""Consistency checks between the code and the deployment files."""

import pathlib
import re

from app.services import llm_clients

_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_dockerfile_bakes_the_embedding_model_the_app_uses():
    """The image pre-downloads one model; the app must load that same one.

    Otherwise the container would download a different model at startup (or
    fail without internet access).
    """
    dockerfile = (_ROOT / "Dockerfile").read_text(encoding="utf-8")
    match = re.search(r"^ARG EMBEDDING_MODEL=(\S+)$", dockerfile, re.MULTILINE)
    assert match is not None
    assert match.group(1) == llm_clients.EMBEDDING_MODEL


def test_dockerignore_keeps_secrets_out_of_the_image():
    ignored = (_ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert ".env" in ignored


def test_qdrant_server_matches_client_minor_version():
    """The client warns and may misbehave across distant server versions."""
    compose = (_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    requirements = (_ROOT / "requirements.txt").read_text(encoding="utf-8")
    server = re.search(r"qdrant/qdrant:v(\d+)\.(\d+)\.\d+", compose)
    client = re.search(r"^qdrant-client==(\d+)\.(\d+)\.\d+", requirements, re.M)
    assert server is not None
    assert client is not None
    assert server.groups() == client.groups()
