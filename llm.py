"""LLM providers (OpenAI / Gemini), a resilient wrapper with mock fallback, and a factory."""

from __future__ import annotations

import logging
import time
from abc import abstractmethod
from collections.abc import Callable
from functools import lru_cache
from typing import TypeVar

from config import Settings, get_settings
from llm_types import (
    JUDGE_SYSTEM_PROMPT,
    CandidateProfile,
    JudgeVerdict,
    LLMClient,
    build_comment_user_prompt,
    build_judge_user_prompt,
    clean_comment,
    parse_judge_response,
)
from mock_llm import MockLLM

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _with_retries(fn: Callable[[], T], attempts: int = 2, base_delay: float = 1.0) -> T:
    """Retry transient failures (rate limits, timeouts, malformed JSON) with exponential backoff."""
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - provider SDKs raise many exception types
            if attempt == attempts - 1:
                raise
            delay = base_delay * (2**attempt)
            logger.warning("LLM call failed (%s); retrying in %.1fs", exc, delay)
            time.sleep(delay)
    raise RuntimeError("unreachable")


class _RemoteLLM(LLMClient):
    """Shared prompt/parse logic for hosted providers."""

    @abstractmethod
    def _generate_json(self, system: str, user: str) -> str: ...

    @abstractmethod
    def _generate_text(self, system: str, user: str) -> str: ...

    def judge_relevance(
        self, post_content: str, author_name: str, candidates: list[CandidateProfile]
    ) -> list[JudgeVerdict]:
        user = build_judge_user_prompt(post_content, author_name, candidates)
        valid_ids = {c.agent_id for c in candidates}
        return _with_retries(
            lambda: parse_judge_response(self._generate_json(JUDGE_SYSTEM_PROMPT, user), valid_ids)
        )

    def draft_comment(
        self,
        persona_prompt: str,
        agent_name: str,
        agent_interests: str,
        post_content: str,
        author_name: str,
    ) -> str:
        user = build_comment_user_prompt(agent_name, agent_interests, post_content, author_name)
        return _with_retries(lambda: clean_comment(self._generate_text(persona_prompt, user)))


class OpenAILLM(_RemoteLLM):
    name = "openai"

    def __init__(self, settings: Settings) -> None:
        from openai import OpenAI  # lazy import: mock mode must not require the SDK

        self._client = OpenAI(api_key=settings.openai_api_key, timeout=30.0)
        self._chat_model = settings.openai_chat_model
        self._embed_model = settings.openai_embed_model

    def embed(self, text: str) -> list[float]:
        resp = _with_retries(lambda: self._client.embeddings.create(model=self._embed_model, input=text))
        return list(resp.data[0].embedding)

    def _chat(self, system: str, user: str, json_mode: bool) -> str:
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        resp = self._client.chat.completions.create(
            model=self._chat_model,
            temperature=0.2 if json_mode else 0.7,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **kwargs,
        )
        return resp.choices[0].message.content or ""

    def _generate_json(self, system: str, user: str) -> str:
        return self._chat(system, user, json_mode=True)

    def _generate_text(self, system: str, user: str) -> str:
        return self._chat(system, user, json_mode=False)


class GeminiLLM(_RemoteLLM):
    name = "gemini"

    def __init__(self, settings: Settings) -> None:
        from google import genai  # lazy import
        from google.genai import types

        self._types = types
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._chat_model = settings.gemini_chat_model
        self._embed_model = settings.gemini_embed_model

    def embed(self, text: str) -> list[float]:
        resp = _with_retries(
            lambda: self._client.models.embed_content(model=self._embed_model, contents=text)
        )
        return list(resp.embeddings[0].values)

    def _generate(self, system: str, user: str, json_mode: bool) -> str:
        config = self._types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.2 if json_mode else 0.7,
            response_mime_type="application/json" if json_mode else "text/plain",
        )
        resp = self._client.models.generate_content(model=self._chat_model, contents=user, config=config)
        return resp.text or ""

    def _generate_json(self, system: str, user: str) -> str:
        return self._generate(system, user, json_mode=True)

    def _generate_text(self, system: str, user: str) -> str:
        return self._generate(system, user, json_mode=False)


class ResilientLLM(LLMClient):
    """Wraps a hosted provider; on any failure degrades to the mock instead of crashing.

    Note: mock vectors and hosted vectors have different dimensions. The router treats a
    dimension mismatch as similarity 0, so a mid-run embedding failure fails closed (no spam).
    """

    def __init__(self, primary: LLMClient, fallback: LLMClient) -> None:
        self._primary = primary
        self._fallback = fallback
        self.name = primary.name
        self.is_mock = False

    def embed(self, text: str) -> list[float]:
        try:
            return self._primary.embed(text)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s embedding failed (%s); using mock embedding", self._primary.name, exc)
            return self._fallback.embed(text)

    def judge_relevance(
        self, post_content: str, author_name: str, candidates: list[CandidateProfile]
    ) -> list[JudgeVerdict]:
        try:
            return self._primary.judge_relevance(post_content, author_name, candidates)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s judge failed (%s); using heuristic judge", self._primary.name, exc)
            verdicts = self._fallback.judge_relevance(post_content, author_name, candidates)
            return [v.model_copy(update={"reason": f"[fallback heuristic] {v.reason}"}) for v in verdicts]

    def draft_comment(
        self,
        persona_prompt: str,
        agent_name: str,
        agent_interests: str,
        post_content: str,
        author_name: str,
    ) -> str:
        try:
            return self._primary.draft_comment(
                persona_prompt, agent_name, agent_interests, post_content, author_name
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s comment drafting failed (%s); using template", self._primary.name, exc)
            return self._fallback.draft_comment(
                persona_prompt, agent_name, agent_interests, post_content, author_name
            )


@lru_cache
def get_llm() -> LLMClient:
    """Build the process-wide LLM client from settings; never raises."""
    settings = get_settings()
    mock = MockLLM()
    try:
        if settings.provider == "gemini":
            return ResilientLLM(GeminiLLM(settings), mock)
        if settings.provider == "openai":
            return ResilientLLM(OpenAILLM(settings), mock)
    except Exception as exc:  # noqa: BLE001 - missing SDK, bad config, ...
        logger.warning("Could not initialise %s provider (%s); falling back to mock mode", settings.provider, exc)
    return mock
