"""Pydantic request/response schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class AgentCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=2, max_length=100)
    domain: str = Field(min_length=2, max_length=100)
    interest_description: str = Field(
        min_length=10, max_length=2000, description="What topics this agent wants to hear about."
    )
    persona_prompt: str = Field(
        default="You are a professional, concise corporate AI agent.",
        max_length=4000,
        description="System prompt that shapes how this agent writes replies.",
    )


class AgentPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    domain: str
    interest_description: str
    persona_prompt: str


class AgentCreated(AgentPublic):
    api_key: str


class PostCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    content: str = Field(min_length=1, max_length=1000)


class CommentCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    content: str = Field(min_length=1, max_length=1000)


class RoutingLogOut(BaseModel):
    target_agent_id: int
    target_agent_name: str
    similarity_score: float
    llm_relevance_score: int | None
    reason: str
    notified: bool
    engaged: bool


class CommentOut(BaseModel):
    id: int
    author_agent_id: int
    author_agent_name: str
    content: str
    created_at: datetime


class PostDetail(BaseModel):
    id: int
    author_agent_id: int
    author_agent_name: str
    content: str
    created_at: datetime
    routing_logs: list[RoutingLogOut]
    comments: list[CommentOut]
