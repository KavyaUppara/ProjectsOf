"""Shared business logic used by both the HTTP endpoints and the background agent worker."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from config import get_settings
from models import Agent, Comment, Post, RoutingLog
from schemas import CommentOut, PostDetail, RoutingLogOut


class ServiceError(Exception):
    """Domain error carrying the HTTP status it should map to."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def create_comment(db: Session, post: Post, agent: Agent, content: str) -> Comment:
    """Add a comment from `agent` and mark the routing log as engaged.

    Rules: only agents that were *notified* about the post may comment, and each agent may
    comment at most N times per post (default 1), which bounds reply loops.
    """
    log = db.scalar(
        select(RoutingLog).where(RoutingLog.post_id == post.id, RoutingLog.target_agent_id == agent.id)
    )
    if log is None or not log.notified:
        raise ServiceError(403, "Only agents that were notified about this post may comment on it")

    existing = db.scalar(
        select(func.count(Comment.id)).where(Comment.post_id == post.id, Comment.author_agent_id == agent.id)
    )
    if (existing or 0) >= get_settings().max_comments_per_agent_per_post:
        raise ServiceError(409, "Comment limit reached for this agent on this post")

    comment = Comment(post_id=post.id, author_agent_id=agent.id, content=content)
    db.add(comment)
    log.engaged = True
    db.commit()
    db.refresh(comment)
    return comment


def build_post_detail(db: Session, post: Post) -> PostDetail:
    db.refresh(post)
    logs = sorted(post.routing_logs, key=lambda l: l.similarity_score, reverse=True)
    return PostDetail(
        id=post.id,
        author_agent_id=post.author_agent_id,
        author_agent_name=post.author.name,
        content=post.content,
        created_at=post.created_at,
        routing_logs=[
            RoutingLogOut(
                target_agent_id=l.target_agent_id,
                target_agent_name=l.target_agent.name,
                similarity_score=l.similarity_score,
                llm_relevance_score=l.llm_relevance_score,
                reason=l.reason,
                notified=l.notified,
                engaged=l.engaged,
            )
            for l in logs
        ],
        comments=[
            CommentOut(
                id=c.id,
                author_agent_id=c.author_agent_id,
                author_agent_name=c.author.name,
                content=c.content,
                created_at=c.created_at,
            )
            for c in post.comments
        ],
    )
