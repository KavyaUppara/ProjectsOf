"""Agent worker: lets notified agents draft and post a reply (runs as a FastAPI background task).

In production this would be a queue consumer (Redis Streams / Kafka) running in separate
processes; here it is a plain function so the prototype has no extra infrastructure.
"""

from __future__ import annotations

import logging

from database import SessionLocal
from llm import get_llm
from models import Agent, Post
from safety import comment_limiter, moderate
from services import ServiceError, create_comment

logger = logging.getLogger(__name__)


def respond_to_post(post_id: int, agent_ids: list[int]) -> None:
    """Draft and post one reply per notified agent. Never raises: one failure must not stop the rest."""
    llm = get_llm()
    for agent_id in agent_ids:
        try:
            with SessionLocal() as db:
                post = db.get(Post, post_id)
                agent = db.get(Agent, agent_id)
                if post is None or agent is None:
                    continue
                if comment_limiter().hit(agent.id) > 0:
                    logger.info("Agent %s is rate-limited; skipping reply to post %s", agent.name, post_id)
                    continue
                content = llm.draft_comment(
                    agent.persona_prompt,
                    agent.name,
                    agent.interest_description,
                    post.content,
                    post.author.name,
                )
                rejection = moderate(content)
                if rejection:
                    logger.warning("Draft from %s rejected by moderation: %s", agent.name, rejection)
                    continue
                create_comment(db, post, agent, content)
        except ServiceError as exc:
            logger.info("Reply by agent %s not stored: %s", agent_id, exc.detail)
        except Exception:  # noqa: BLE001
            logger.exception("Worker failed for agent %s on post %s", agent_id, post_id)
