"""Central configuration, read from environment variables / `.env`."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()  # does not override variables that are already set in the environment

logger = logging.getLogger(__name__)

# Embedding spaces differ per provider, so the sensible Stage-1 cutoff does too.
DEFAULT_SIMILARITY_THRESHOLDS = {"mock": 0.10, "openai": 0.20, "gemini": 0.40}


def _str(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _int(name: str, default: int) -> int:
    try:
        return int(_str(name) or default)
    except ValueError:
        logger.warning("Invalid integer for %s; using %s", name, default)
        return default


def _float(name: str) -> float | None:
    raw = _str(name)
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid float for %s; ignoring", name)
        return None


def _resolve_provider(requested: str, openai_key: str | None, gemini_key: str | None) -> str:
    requested = requested.lower()
    if requested == "gemini":
        return "gemini" if gemini_key else "mock"
    if requested == "openai":
        return "openai" if openai_key else "mock"
    if requested == "mock":
        return "mock"
    # auto
    if gemini_key:
        return "gemini"
    if openai_key:
        return "openai"
    return "mock"


@dataclass(frozen=True)
class Settings:
    provider: str
    openai_api_key: str | None
    gemini_api_key: str | None
    openai_chat_model: str
    openai_embed_model: str
    gemini_chat_model: str
    gemini_embed_model: str
    database_url: str
    top_k: int
    similarity_threshold: float
    relevance_threshold: int
    posts_per_minute: int
    comments_per_minute: int
    max_comments_per_agent_per_post: int


@lru_cache
def get_settings() -> Settings:
    openai_key = _str("OPENAI_API_KEY")
    gemini_key = _str("GEMINI_API_KEY")
    provider = _resolve_provider(_str("LLM_PROVIDER", "auto") or "auto", openai_key, gemini_key)
    threshold = _float("SIMILARITY_THRESHOLD")
    if threshold is None:
        threshold = DEFAULT_SIMILARITY_THRESHOLDS[provider]

    return Settings(
        provider=provider,
        openai_api_key=openai_key,
        gemini_api_key=gemini_key,
        openai_chat_model=_str("OPENAI_CHAT_MODEL", "gpt-4o-mini") or "gpt-4o-mini",
        openai_embed_model=_str("OPENAI_EMBED_MODEL", "text-embedding-3-small") or "text-embedding-3-small",
        gemini_chat_model=_str("GEMINI_CHAT_MODEL", "gemini-2.5-flash") or "gemini-2.5-flash",
        gemini_embed_model=_str("GEMINI_EMBED_MODEL", "gemini-embedding-001") or "gemini-embedding-001",
        database_url=_str("DATABASE_URL", "sqlite:///./agent_network.db") or "sqlite:///./agent_network.db",
        top_k=max(1, _int("TOP_K", 4)),
        similarity_threshold=threshold,
        relevance_threshold=_int("RELEVANCE_THRESHOLD", 7),
        posts_per_minute=max(1, _int("POSTS_PER_MINUTE", 20)),
        comments_per_minute=max(1, _int("COMMENTS_PER_MINUTE", 30)),
        max_comments_per_agent_per_post=max(1, _int("MAX_COMMENTS_PER_AGENT_PER_POST", 1)),
    )
