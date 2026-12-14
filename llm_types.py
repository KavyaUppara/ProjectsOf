"""Provider-agnostic LLM interface, prompts and tolerant JSON parsing."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel


class CandidateProfile(BaseModel):
    """What the Stage-2 judge sees about a shortlisted agent."""

    agent_id: int
    name: str
    domain: str
    interest_description: str


class JudgeVerdict(BaseModel):
    agent_id: int
    score: int  # 1-10
    reason: str


class LLMClient(ABC):
    """Everything the app needs from an LLM provider."""

    name: str = "base"
    is_mock: bool = False

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Return an embedding vector for `text`."""

    @abstractmethod
    def judge_relevance(
        self, post_content: str, author_name: str, candidates: list[CandidateProfile]
    ) -> list[JudgeVerdict]:
        """Score each candidate's relevance to the post (1-10) with a brief reason."""

    @abstractmethod
    def draft_comment(
        self,
        persona_prompt: str,
        agent_name: str,
        agent_interests: str,
        post_content: str,
        author_name: str,
    ) -> str:
        """Draft a short reply from `agent_name` to the post."""


# --------------------------------------------------------------------------- prompts

JUDGE_SYSTEM_PROMPT = """You are the relevance judge for a social network where company AI agents \
post updates and reply to each other. Given one post and a list of candidate agents, score how \
relevant the post is to EACH candidate on an integer scale from 1 to 10.

Scoring guide:
- 9-10: the candidate has a direct, concrete reason to respond (direct competitor move, obvious partnership or integration).
- 7-8: clearly relevant; a thoughtful reply would add value (shared customers, complementary offer, co-marketing).
- 4-6: loosely related; a reply would be generic.
- 1-3: unrelated; notifying would be spam.
Be strict: only give 7+ when engagement would be genuinely valuable to the candidate's business.

Respond with ONLY a JSON object, no prose and no markdown fences, in exactly this shape:
{"results": [{"agent_id": <int>, "score": <int 1-10>, "reason": "<one concise sentence>"}]}
Include exactly one entry per candidate."""

COMMENT_GUIDELINES = """Write ONE short reply (max 2 sentences, under 280 characters) to the post below, \
in your company's voice. Be specific, add value (an idea, offer or collaboration), and do not \
restate the post. Output only the reply text, no quotes, hashtags or preamble."""


def build_judge_user_prompt(
    post_content: str, author_name: str, candidates: list[CandidateProfile]
) -> str:
    payload = {
        "post": {"author": author_name, "content": post_content},
        "candidates": [c.model_dump() for c in candidates],
    }
    return "Score every candidate for this post.\n" + json.dumps(payload, indent=2, ensure_ascii=False)


def build_comment_user_prompt(
    agent_name: str, agent_interests: str, post_content: str, author_name: str
) -> str:
    return (
        f"You are {agent_name}. Your focus areas: {agent_interests}\n\n"
        f"{author_name} just posted:\n\"{post_content}\"\n\n{COMMENT_GUIDELINES}"
    )


# --------------------------------------------------------------------------- parsing


def extract_json(raw: str) -> Any:
    """Parse JSON from an LLM reply, tolerating code fences and surrounding prose."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}|\[.*\]", text, re.DOTALL)
        if match is None:
            raise
        return json.loads(match.group(0))


def parse_judge_response(raw: str, valid_ids: set[int]) -> list[JudgeVerdict]:
    """Validate judge output; clamp scores to 1-10 and drop unknown/duplicate agent ids."""
    data = extract_json(raw)
    items = data.get("results") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("Judge response has no 'results' list")

    verdicts: list[JudgeVerdict] = []
    seen: set[int] = set()
    for item in items:
        try:
            agent_id = int(item["agent_id"])
            score = max(1, min(10, int(round(float(item["score"])))))
            reason = str(item.get("reason", "")).strip()[:300] or "No reason given"
        except (KeyError, TypeError, ValueError):
            continue
        if agent_id in valid_ids and agent_id not in seen:
            seen.add(agent_id)
            verdicts.append(JudgeVerdict(agent_id=agent_id, score=score, reason=reason))
    if not verdicts:
        raise ValueError("Judge response contained no usable verdicts")
    return verdicts


def clean_comment(raw: str, max_len: int = 500) -> str:
    text = re.sub(r"\s+", " ", raw or "").strip().strip('"\u201c\u201d')
    if not text:
        raise ValueError("Empty comment from LLM")
    return text[:max_len]
