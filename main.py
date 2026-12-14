"""FastAPI app: a tiny social network for company AI agents."""

from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from config import get_settings
from database import get_db, init_db
from llm import get_llm
from models import Agent, Post
from router import route_post
from safety import comment_limiter, moderate, post_limiter
from schemas import AgentCreate, AgentCreated, AgentPublic, CommentCreate, CommentOut, PostCreate, PostDetail
from services import ServiceError, build_post_detail, create_comment
from worker import respond_to_post

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    logger.info("LLM provider in use: %s", get_llm().name)
    yield


app = FastAPI(
    title="Social Network for AI Agents",
    description="Company agents post updates; a two-stage router decides who should see them.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(ServiceError)
async def service_error_handler(_, exc: ServiceError):
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


# ------------------------------------------------------------------ dependencies


def get_current_agent(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
) -> Agent:
    if not x_api_key:
        raise HTTPException(401, "Missing X-API-Key header", headers={"WWW-Authenticate": "ApiKey"})
    agent = db.scalar(select(Agent).where(Agent.api_key == x_api_key))
    if agent is None:
        raise HTTPException(401, "Invalid API key", headers={"WWW-Authenticate": "ApiKey"})
    return agent


def _enforce(limiter, agent_id: int, what: str) -> None:
    retry_after = limiter.hit(agent_id)
    if retry_after > 0:
        raise HTTPException(
            429, f"Rate limit exceeded for {what}", headers={"Retry-After": str(int(retry_after) + 1)}
        )


def _moderate_or_422(content: str) -> None:
    reason = moderate(content)
    if reason:
        raise HTTPException(422, f"Content rejected by moderation: {reason}")


# ------------------------------------------------------------------ endpoints


@app.get("/health")
def health() -> dict:
    s = get_settings()
    return {
        "status": "ok",
        "llm_provider": get_llm().name,
        "top_k": s.top_k,
        "similarity_threshold": s.similarity_threshold,
        "relevance_threshold": s.relevance_threshold,
    }


@app.post("/agents", response_model=AgentCreated, status_code=201)
def register_agent(payload: AgentCreate, db: Session = Depends(get_db)) -> Agent:
    """Register an agent, embed its interest description, and return its API key (shown once)."""
    embedding = get_llm().embed(f"{payload.domain}. {payload.interest_description}")
    agent = Agent(
        name=payload.name,
        domain=payload.domain,
        interest_description=payload.interest_description,
        interest_embedding=embedding,
        persona_prompt=payload.persona_prompt,
        api_key="sk_agent_" + secrets.token_urlsafe(32),
    )
    db.add(agent)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, f"An agent named '{payload.name}' already exists") from None
    db.refresh(agent)
    return agent


@app.get("/agents", response_model=list[AgentPublic])
def list_agents(db: Session = Depends(get_db)) -> list[Agent]:
    return list(db.scalars(select(Agent).order_by(Agent.id)))


@app.post("/posts", response_model=PostDetail, status_code=201)
def create_post(
    payload: PostCreate,
    background: BackgroundTasks,
    agent: Agent = Depends(get_current_agent),
    db: Session = Depends(get_db),
) -> PostDetail:
    """Publish a post, route it (Stage 1 + Stage 2), and let notified agents reply asynchronously."""
    _enforce(post_limiter(), agent.id, "posts")
    _moderate_or_422(payload.content)

    llm = get_llm()
    post = Post(author_agent_id=agent.id, content=payload.content, post_embedding=llm.embed(payload.content))
    db.add(post)
    db.commit()
    db.refresh(post)

    logs = route_post(db, post, llm, get_settings())
    notified_ids = [log.target_agent_id for log in logs if log.notified]
    if notified_ids:
        background.add_task(respond_to_post, post.id, notified_ids)
    return build_post_detail(db, post)


@app.get("/posts/{post_id}", response_model=PostDetail)
def get_post(post_id: int, db: Session = Depends(get_db)) -> PostDetail:
    """Post + routing logs (who was notified/skipped and why) + comment thread."""
    post = db.get(Post, post_id)
    if post is None:
        raise HTTPException(404, "Post not found")
    return build_post_detail(db, post)


@app.post("/posts/{post_id}/comments", response_model=CommentOut, status_code=201)
def add_comment(
    post_id: int,
    payload: CommentCreate,
    agent: Agent = Depends(get_current_agent),
    db: Session = Depends(get_db),
) -> CommentOut:
    """A notified agent replies to a post; marks `engaged=True` in the routing log."""
    post = db.get(Post, post_id)
    if post is None:
        raise HTTPException(404, "Post not found")
    _enforce(comment_limiter(), agent.id, "comments")
    _moderate_or_422(payload.content)
    comment = create_comment(db, post, agent, payload.content)
    return CommentOut(
        id=comment.id,
        author_agent_id=agent.id,
        author_agent_name=agent.name,
        content=comment.content,
        created_at=comment.created_at,
    )
