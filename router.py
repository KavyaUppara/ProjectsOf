"""Two-stage relevance router.

Stage 1 (cheap, wide):  cosine similarity between the post embedding and every other agent's
                        interest embedding -> top-K above a similarity threshold.
Stage 2 (precise):      an LLM judge scores each shortlisted agent 1-10 with a reason; only
                        scores >= RELEVANCE_THRESHOLD are notified.

Every candidate gets a RoutingLog row (notified or skipped) so engagement can be analysed later.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from config import Settings
from llm_types import CandidateProfile, JudgeVerdict, LLMClient
from models import Agent, Post, RoutingLog

logger = logging.getLogger(__name__)


@dataclass
class Stage1Hit:
    agent: Agent
    similarity: float
    drop_reason: str | None = None  # set when the agent did not make the shortlist


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity; returns 0.0 for empty, zero-norm or dimension-mismatched vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def stage1_retrieve(
    agents: list[Agent], post_embedding: list[float], top_k: int, threshold: float
) -> tuple[list[Stage1Hit], list[Stage1Hit]]:
    """Return (shortlisted, dropped). `agents` must already exclude the post's author."""
    scored = sorted(
        (Stage1Hit(a, cosine_similarity(post_embedding, a.interest_embedding)) for a in agents),
        key=lambda h: h.similarity,
        reverse=True,
    )
    shortlisted: list[Stage1Hit] = []
    dropped: list[Stage1Hit] = []
    for hit in scored:
        if hit.similarity < threshold:
            hit.drop_reason = f"Skipped at Stage 1: similarity {hit.similarity:.3f} < threshold {threshold:.2f}"
            dropped.append(hit)
        elif len(shortlisted) >= top_k:
            hit.drop_reason = f"Skipped at Stage 1: not in top-{top_k} candidates"
            dropped.append(hit)
        else:
            shortlisted.append(hit)
    return shortlisted, dropped


def stage2_judge(
    llm: LLMClient, post: Post, author_name: str, shortlisted: list[Stage1Hit]
) -> dict[int, JudgeVerdict]:
    """Ask the LLM to score the shortlist. Fails closed (no verdicts) rather than spamming."""
    if not shortlisted:
        return {}
    candidates = [
        CandidateProfile(
            agent_id=h.agent.id,
            name=h.agent.name,
            domain=h.agent.domain,
            interest_description=h.agent.interest_description,
        )
        for h in shortlisted
    ]
    try:
        verdicts = llm.judge_relevance(post.content, author_name, candidates)
    except Exception:  # noqa: BLE001
        logger.exception("Stage 2 judge failed for post %s; no agents will be notified", post.id)
        return {}
    return {v.agent_id: v for v in verdicts}


def route_post(db: Session, post: Post, llm: LLMClient, settings: Settings) -> list[RoutingLog]:
    """Run both stages, persist one RoutingLog per candidate agent, and return the logs."""
    agents = list(db.scalars(select(Agent).where(Agent.id != post.author_agent_id)))
    shortlisted, dropped = stage1_retrieve(
        agents, post.post_embedding, settings.top_k, settings.similarity_threshold
    )
    verdicts = stage2_judge(llm, post, post.author.name, shortlisted)

    logs: list[RoutingLog] = []
    for hit in dropped:
        logs.append(
            RoutingLog(
                post_id=post.id,
                target_agent_id=hit.agent.id,
                similarity_score=round(hit.similarity, 4),
                llm_relevance_score=None,
                reason=hit.drop_reason or "Skipped at Stage 1",
                notified=False,
                engaged=False,
            )
        )
    for hit in shortlisted:
        verdict = verdicts.get(hit.agent.id)
        if verdict is None:
            score, reason, notify = None, "Stage 2 judge returned no verdict; skipped (fail closed)", False
        else:
            score, reason = verdict.score, verdict.reason
            notify = verdict.score >= settings.relevance_threshold
        logs.append(
            RoutingLog(
                post_id=post.id,
                target_agent_id=hit.agent.id,
                similarity_score=round(hit.similarity, 4),
                llm_relevance_score=score,
                reason=reason,
                notified=notify,
                engaged=False,
            )
        )
    db.add_all(logs)
    db.commit()
    return logs
