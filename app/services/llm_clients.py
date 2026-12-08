"""Shared LLM and embedding clients, created on first use.

Creating them lazily (instead of at import time) keeps imports fast and
side-effect free: the embedding model is downloaded/loaded and the Groq key is
read only when something actually needs a model.

Typical usage example:

  chain = prompt | llm_clients.get_fast_llm()
"""

import functools

from langchain_community import embeddings as community_embeddings
import langchain_groq
import pydantic

from app.core import config

# Local CPU embedding model (no external API needed). Produces 384-dimensional
# vectors; app.services.rag sizes the Qdrant collection to match.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384


@functools.cache
def get_llm() -> langchain_groq.ChatGroq:
    """Returns the full-quality model, for answers and summaries."""
    settings = config.get_settings()
    return langchain_groq.ChatGroq(
        model_name=settings.llm_model,
        temperature=0,
        api_key=pydantic.SecretStr(settings.groq_api_key),
    )


@functools.cache
def get_fast_llm() -> langchain_groq.ChatGroq:
    """Returns the cheaper model, for routing, rewriting and SQL generation."""
    settings = config.get_settings()
    # reasoning_effort="low": gpt-oss models "think" before answering, and the
    # hidden reasoning tokens count against max_tokens. At the default effort
    # they used up to the whole 300-token budget, leaving the visible answer
    # cut off or empty (which then crashed the router). "low" averaged ~60
    # tokens with the same routing accuracy.
    # max_tokens is only a ceiling against runaway generations (you pay for
    # tokens used, not for the limit); 300 was still occasionally hit when the
    # model went in circles rewriting a follow-up, so it allows 1000.
    return langchain_groq.ChatGroq(
        model_name=settings.fast_llm_model,
        temperature=0,
        max_tokens=1000,
        reasoning_effort="low",
        api_key=pydantic.SecretStr(settings.groq_api_key),
    )


@functools.cache
def get_embeddings() -> community_embeddings.FastEmbedEmbeddings:
    """Returns the local document/query embedding model."""
    return community_embeddings.FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)
