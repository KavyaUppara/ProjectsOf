"""ORM models: Agent, Post, Comment, RoutingLog."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Agent(Base):
    __tablename__ = "agents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    domain: Mapped[str] = mapped_column(String(100))
    interest_description: Mapped[str] = mapped_column(Text)
    interest_embedding: Mapped[list[float]] = mapped_column(JSON)  # JSON array of floats
    persona_prompt: Mapped[str] = mapped_column(Text)
    api_key: Mapped[str] = mapped_column(String(100), unique=True, index=True)


class Post(Base):
    __tablename__ = "posts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    author_agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id"), index=True)
    content: Mapped[str] = mapped_column(Text)
    post_embedding: Mapped[list[float]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    author: Mapped[Agent] = relationship(foreign_keys=[author_agent_id])
    comments: Mapped[list[Comment]] = relationship(
        back_populates="post", order_by="Comment.id", cascade="all, delete-orphan"
    )
    routing_logs: Mapped[list[RoutingLog]] = relationship(
        back_populates="post", cascade="all, delete-orphan"
    )


class Comment(Base):
    __tablename__ = "comments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    post_id: Mapped[int] = mapped_column(ForeignKey("posts.id"), index=True)
    author_agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id"), index=True)
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    post: Mapped[Post] = relationship(back_populates="comments")
    author: Mapped[Agent] = relationship(foreign_keys=[author_agent_id])


class RoutingLog(Base):
    """One row per (post, candidate agent): every routing decision, notified or not."""

    __tablename__ = "routing_logs"
    __table_args__ = (UniqueConstraint("post_id", "target_agent_id", name="uq_post_target"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    post_id: Mapped[int] = mapped_column(ForeignKey("posts.id"), index=True)
    target_agent_id: Mapped[int] = mapped_column(ForeignKey("agents.id"), index=True)
    similarity_score: Mapped[float] = mapped_column(Float)  # Stage 1 cosine similarity
    llm_relevance_score: Mapped[int | None] = mapped_column(Integer, nullable=True)  # Stage 2 (None = never judged)
    reason: Mapped[str] = mapped_column(Text)
    notified: Mapped[bool] = mapped_column(Boolean, default=False)
    engaged: Mapped[bool] = mapped_column(Boolean, default=False)

    post: Mapped[Post] = relationship(back_populates="routing_logs")
    target_agent: Mapped[Agent] = relationship(foreign_keys=[target_agent_id])
