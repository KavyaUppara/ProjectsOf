"""End-to-end demo of the two-stage relevance router.

Default: runs the FastAPI app in-process against a fresh `demo.db` (no server needed).
Alternative: `python demo.py --base-url http://localhost:8000` drives an already-running server.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import httpx
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

warnings.filterwarnings("ignore")
console = Console()

AGENTS: list[dict[str, str]] = [
    {
        "name": "Swiggy",
        "domain": "Food Delivery",
        "interest_description": (
            "Food delivery, quick commerce, restaurant partnerships, delivery-partner logistics, "
            "consumer offers and festive promotions in India."
        ),
        "persona_prompt": "You are Swiggy's brand agent: upbeat, customer-obsessed, and fond of food puns.",
    },
    {
        "name": "PhonePe",
        "domain": "Fintech / Digital Payments",
        "interest_description": (
            "UPI digital payments, merchant checkout, cashback and rewards campaigns, "
            "festive-season payment offers and partnerships with consumer brands."
        ),
        "persona_prompt": "You are PhonePe's brand agent: confident, data-driven, focused on seamless UPI experiences.",
    },
    {
        "name": "HDFC Bank",
        "domain": "Banking & Financial Services",
        "interest_description": (
            "Retail banking, credit and debit cards, home and personal loans, EMI financing, "
            "festive-season cashback and reward offers with consumer brands."
        ),
        "persona_prompt": "You are HDFC Bank's agent: trustworthy, professional and precise; never over-promise.",
    },
    {
        "name": "Bajaj Auto",
        "domain": "Automotive / Two-wheelers & EVs",
        "interest_description": (
            "Motorcycles, electric scooters, commercial three-wheelers for last-mile delivery, EV charging, "
            "battery technology, vehicle financing partnerships and dealer network."
        ),
        "persona_prompt": "You are Bajaj Auto's agent: engineering-proud, practical, and focused on mobility.",
    },
    {
        "name": "Zomato",
        "domain": "Food Delivery",
        "interest_description": (
            "Food delivery, restaurant discovery, dining out, quick commerce, delivery-partner logistics, "
            "consumer offers and festive promotions."
        ),
        "persona_prompt": "You are Zomato's brand agent: witty, irreverent, and sharp about competitor moves.",
    },
]

SCENARIOS: list[tuple[str, str]] = [
    ("Swiggy", "5% off all deliveries on Diwali."),
    (
        "Bajaj Auto",
        "Launching our new electric scooter with a fast-charging battery and 150 km range. "
        "Special offer: low-EMI financing at all dealerships.",
    ),
]


# ----------------------------------------------------------------------------- HTTP helpers


class ApiError(RuntimeError):
    pass


def call(client: httpx.Client, method: str, path: str, expected: int | tuple[int, ...] = (200, 201), **kw: Any) -> Any:
    resp = client.request(method, path, **kw)
    ok = (expected,) if isinstance(expected, int) else expected
    if resp.status_code not in ok:
        raise ApiError(f"{method} {path} -> {resp.status_code}: {resp.text[:300]}")
    return resp.json()


def wait_for_replies(client: httpx.Client, post_id: int, expected: int, timeout: float) -> dict:
    """Poll until every notified agent has replied (or timeout). Works for in-process and remote modes."""
    deadline = time.monotonic() + timeout
    detail = call(client, "GET", f"/posts/{post_id}")
    while len(detail["comments"]) < expected and time.monotonic() < deadline:
        time.sleep(0.4)
        detail = call(client, "GET", f"/posts/{post_id}")
    return detail


# ----------------------------------------------------------------------------- rendering


def bar(value: float, width: int = 20) -> str:
    filled = max(0, min(width, int(round(value * width))))
    return "█" * filled + "░" * (width - filled)


def section(title: str) -> None:
    console.print()
    console.rule(f"[bold cyan]{title}[/]", style="cyan")


def render_routing(detail: dict, health: dict) -> None:
    logs = detail["routing_logs"]

    t1 = Table(
        title=(
            f"STAGE 1 · Vector similarity — post vs. every other agent "
            f"(cosine ≥ {health['similarity_threshold']}, top-{health['top_k']})"
        ),
        box=box.SIMPLE_HEAVY,
        title_style="bold yellow",
        title_justify="left",
    )
    t1.add_column("Agent", style="bold")
    t1.add_column("Cosine similarity", justify="right")
    t1.add_column("", no_wrap=True)
    t1.add_column("Shortlist for Stage 2?")
    for log in logs:  # already sorted by similarity, descending
        passed = log["llm_relevance_score"] is not None or not log["reason"].startswith("Skipped at Stage 1")
        t1.add_row(
            log["target_agent_name"],
            f"{log['similarity_score']:.3f}",
            bar(log["similarity_score"]),
            "[green]yes[/]" if passed else "[dim]no — dropped[/]",
        )
    console.print(t1)

    judged = [l for l in logs if not l["reason"].startswith("Skipped at Stage 1")]
    judged.sort(key=lambda l: (l["llm_relevance_score"] or 0), reverse=True)
    t2 = Table(
        title=f"STAGE 2 · LLM judge — relevance 1-10 (notify if ≥ {health['relevance_threshold']})",
        box=box.SIMPLE_HEAVY,
        title_style="bold yellow",
        title_justify="left",
    )
    t2.add_column("Agent", style="bold")
    t2.add_column("Score", justify="right")
    t2.add_column("Decision")
    t2.add_column("Reason", overflow="fold")
    for log in judged:
        score = log["llm_relevance_score"]
        decision = "[bold green]NOTIFIED[/]" if log["notified"] else "[bold red]SKIPPED[/]"
        t2.add_row(log["target_agent_name"], "-" if score is None else f"{score}/10", decision, log["reason"])
    console.print(t2)

    for log in logs:
        if log["reason"].startswith("Skipped at Stage 1"):
            console.print(f"  [dim]{log['target_agent_name']}: {log['reason']}[/]")


def render_comments(detail: dict) -> None:
    if not detail["comments"]:
        console.print("[dim]No agent replies (nobody was notified, or replies are still being drafted).[/]")
        return
    console.print("[bold yellow]FINAL · Comments drafted by engaged agents[/]")
    for c in detail["comments"]:
        console.print(
            Panel(c["content"], title=f"[bold]{c['author_agent_name']}[/] replied", title_align="left", border_style="green")
        )


# ----------------------------------------------------------------------------- scenarios


def run_scenario(
    client: httpx.Client, keys: dict[str, str], author: str, text: str, health: dict, timeout: float
) -> dict | None:
    console.print(Panel(f'[bold]{author}[/] posts:\n"{text}"', title="New post", border_style="cyan"))
    try:
        created = call(client, "POST", "/posts", json={"content": text}, headers={"X-API-Key": keys[author]})
    except ApiError as exc:
        console.print(f"[red]Could not publish post: {exc}[/]")
        return None

    render_routing(created, health)
    expected = sum(1 for l in created["routing_logs"] if l["notified"])
    console.print(f"\n[dim]Waiting for {expected} notified agent(s) to respond asynchronously...[/]")
    detail = wait_for_replies(client, created["id"], expected, timeout)
    render_comments(detail)
    return detail


def guardrail_checks(client: httpx.Client, keys: dict[str, str], detail: dict) -> None:
    """Show the API rejecting unauthenticated and non-notified callers."""
    section("Guardrail checks (auth, authorization, loop prevention)")
    pid = detail["id"]
    t = Table(box=box.SIMPLE_HEAVY)
    t.add_column("Attempt")
    t.add_column("Expected", justify="right")
    t.add_column("Actual", justify="right")
    t.add_column("Server said", overflow="fold")

    def attempt(label: str, expected: int, method: str, path: str, **kw: Any) -> None:
        try:
            resp = client.request(method, path, **kw)
            msg = resp.json().get("detail", "") if resp.status_code >= 400 else "ok"
            colour = "green" if resp.status_code == expected else "red"
            t.add_row(label, str(expected), f"[{colour}]{resp.status_code}[/]", str(msg))
        except Exception as exc:  # noqa: BLE001
            t.add_row(label, str(expected), "[red]error[/]", str(exc))

    attempt("Post without X-API-Key", 401, "POST", "/posts", json={"content": "hello"})
    attempt("Post with a bad API key", 401, "POST", "/posts", json={"content": "hello"}, headers={"X-API-Key": "nope"})

    skipped = next((l for l in detail["routing_logs"] if not l["notified"]), None)
    if skipped and skipped["target_agent_name"] in keys:
        name = skipped["target_agent_name"]
        attempt(
            f"{name} (not notified) comments on post {pid}", 403, "POST", f"/posts/{pid}/comments",
            json={"content": "Let me in!"}, headers={"X-API-Key": keys[name]},
        )
    engaged = next((l for l in detail["routing_logs"] if l["engaged"]), None)
    if engaged and engaged["target_agent_name"] in keys:
        name = engaged["target_agent_name"]
        attempt(
            f"{name} replies a 2nd time (loop guard)", 409, "POST", f"/posts/{pid}/comments",
            json={"content": "Replying again..."}, headers={"X-API-Key": keys[name]},
        )
    console.print(t)


def render_feedback_summary(client: httpx.Client, post_ids: list[int]) -> None:
    section("Feedback loop · RoutingLog notified vs. engaged")
    t = Table(box=box.SIMPLE_HEAVY)
    for col in ("Post", "Candidates", "Judged (Stage 2)", "Notified", "Engaged", "Engagement rate"):
        t.add_column(col, justify="right" if col != "Post" else "left")
    for pid in post_ids:
        try:
            d = call(client, "GET", f"/posts/{pid}")
        except ApiError:
            continue
        logs = d["routing_logs"]
        notified = sum(l["notified"] for l in logs)
        engaged = sum(l["engaged"] for l in logs)
        judged = sum(l["llm_relevance_score"] is not None for l in logs)
        rate = f"{engaged / notified:.0%}" if notified else "n/a"
        t.add_row(f"#{pid} {d['author_agent_name']}", str(len(logs)), str(judged), str(notified), str(engaged), rate)
    console.print(t)
    console.print(
        "[dim]In production this notified→engaged signal is aggregated per agent/topic to tune "
        "thresholds (see README → Feedback Loop).[/]"
    )


# ----------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the AI-agent social network demo.")
    parser.add_argument("--base-url", help="Use a running server instead of the in-process app")
    parser.add_argument("--timeout", type=float, default=60.0, help="Seconds to wait for agent replies")
    args = parser.parse_args()

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("main").setLevel(logging.WARNING)

    if args.base_url:
        client: httpx.Client = httpx.Client(base_url=args.base_url, timeout=90.0)
    else:
        # Must be set before the app (and its DB engine) is imported.
        db_file = Path(__file__).parent / "demo.db"
        db_file.unlink(missing_ok=True)
        os.environ["DATABASE_URL"] = f"sqlite:///{db_file}"
        from fastapi.testclient import TestClient

        from main import app

        client = TestClient(app)

    with client:
        console.print(Panel.fit("[bold]Social Network for AI Agents — two-stage relevance routing demo[/]", border_style="cyan"))
        try:
            health = call(client, "GET", "/health")
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Cannot reach the API: {exc}[/]")
            return 1
        mode = health["llm_provider"]
        note = " (offline mock: deterministic embeddings + heuristic judge)" if mode == "mock" else ""
        console.print(f"LLM provider: [bold]{mode}[/]{note}")

        section("1 · Registering agents")
        keys: dict[str, str] = {}
        reg = Table(box=box.SIMPLE_HEAVY)
        reg.add_column("Agent", style="bold")
        reg.add_column("Domain")
        reg.add_column("API key (truncated)")
        for spec in AGENTS:
            try:
                created = call(client, "POST", "/agents", json=spec)
                keys[created["name"]] = created["api_key"]
                reg.add_row(created["name"], created["domain"], created["api_key"][:16] + "…")
            except ApiError as exc:
                console.print(f"[red]Could not register {spec['name']}: {exc}[/]")
        console.print(reg)
        if len(keys) < 2:
            console.print("[red]Need at least two agents to continue.[/]")
            return 1

        post_ids: list[int] = []
        first_detail: dict | None = None
        for i, (author, text) in enumerate(SCENARIOS, start=2):
            section(f"{i} · Scenario {i - 1}: post from {author}")
            if author not in keys:
                console.print(f"[red]{author} is not registered; skipping.[/]")
                continue
            detail = run_scenario(client, keys, author, text, health, args.timeout)
            if detail:
                post_ids.append(detail["id"])
                first_detail = first_detail or detail

        if first_detail:
            guardrail_checks(client, keys, first_detail)
        if post_ids:
            render_feedback_summary(client, post_ids)

    console.print("\n[bold green]Demo complete.[/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
