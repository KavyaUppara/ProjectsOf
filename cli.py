#!/usr/bin/env python3
"""Interactive CLI for the Linux Hardware Q&A Assistant.

Usage:
    python cli.py                      # provider from .env / LLM_PROVIDER (default: ollama, fully local)
    python cli.py --provider gemini
    python cli.py --provider openai --model gpt-4o-mini
    python cli.py --once "How much RAM do I have?"
    python cli.py --show-tool-output   # print the JSON each tool returned (great for demos)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from agent import (
    PROVIDERS,
    Backend,
    ConfigError,
    HardwareAgent,
    LLMConfig,
    LLMError,
    create_backend,
    load_dotenv_file,
)
from tools import TOOL_SPECS

try:  # optional niceties
    import readline  # noqa: F401  (enables arrow-key editing/history in input())
except ImportError:
    pass

try:
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.text import Text

    RICH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without rich
    RICH_AVAILABLE = False

HELP_TEXT = """Commands:
  /help      show this help
  /tools     list the read-only tools the assistant may call
  /privacy   show where your hardware data is sent
  /reset     clear conversation memory
  /exit      quit (also Ctrl-D)

Try: "How much RAM do I have?" -> "Can I add more?" -> "And what about the GPU?\""""


class Ui:
    """Tiny presentation layer: rich if installed, plain text otherwise."""

    def __init__(self, show_tool_output: bool = False) -> None:
        self.show_tool_output = show_tool_output
        self.console = Console() if RICH_AVAILABLE else None
        self._ansi = (not RICH_AVAILABLE) and sys.stdout.isatty() and "NO_COLOR" not in os.environ

    # -- output ------------------------------------------------------------
    def info(self, message: str) -> None:
        if self.console:
            self.console.print(Text(message, style="dim"))
        else:
            print(message)

    def error(self, message: str) -> None:
        if self.console:
            self.console.print(Text(f"Error: {message}", style="bold red"))
        else:
            print(f"Error: {message}", file=sys.stderr)

    def banner(self, backend: Backend) -> None:
        title = "Linux Hardware Q&A Assistant"
        privacy = privacy_summary(backend)
        body = f"{title}\nProvider: {backend.provider} | Model: {backend.model}\n{privacy}\nType /help for commands."
        if self.console:
            self.console.print(Panel(Text(body), border_style="cyan"))
        else:
            line = "=" * 64
            print(f"{line}\n{body}\n{line}")

    def tool_called(self, name: str) -> None:
        label = f"  [Tool: {name}]"
        if self.console:
            self.console.print(Text(label, style="dim cyan"))
        elif self._ansi:
            print(f"\033[2m{label}\033[0m")
        else:
            print(label)

    def tool_result(self, name: str, result: dict[str, Any]) -> None:
        if not self.show_tool_output:
            return
        dump = json.dumps(result, indent=2, ensure_ascii=False)
        if self.console:
            self.console.print(Text(dump, style="dim"))
        else:
            print(dump)

    def answer(self, text: str) -> None:
        if self.console:
            self.console.print(Markdown(text))
            self.console.print()
        else:
            print(f"\n{text}\n")

    def prompt(self) -> str:
        if self.console:
            return self.console.input("[bold green]you>[/] ")
        return input("you> ")

    def thinking(self):
        if self.console:
            return self.console.status("[dim]Thinking...[/]", spinner="dots")
        return contextlib.nullcontext()


def privacy_summary(backend: Backend) -> str:
    if backend.is_local:
        return "Privacy: LOCAL model - hardware data never leaves this machine."
    if backend.provider == "ollama":
        return "Privacy: Ollama host is NOT localhost - hardware data is sent to that remote host."
    return (f"Privacy: CLOUD model ({backend.provider}) - questions and tool output (hardware details) "
            "are sent to the provider.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask natural-language questions about this Linux machine's hardware.")
    parser.add_argument("--provider", choices=PROVIDERS, help="LLM provider (default: $LLM_PROVIDER or ollama)")
    parser.add_argument("--model", help="model name (default: provider-specific, or $<PROVIDER>_MODEL)")
    parser.add_argument("--ollama-host", help="Ollama base URL (default: http://localhost:11434)")
    parser.add_argument("--once", metavar="QUESTION", help="answer one question and exit")
    parser.add_argument("--show-tool-output", action="store_true", help="print the JSON returned by each tool")
    return parser.parse_args(argv)


def handle_command(command: str, ui: Ui, agent: HardwareAgent) -> bool:
    """Handle a slash command. Returns True if the loop should exit."""
    cmd = command.strip().lower()
    if cmd in {"/exit", "/quit", "/q"}:
        return True
    if cmd == "/help":
        ui.info(HELP_TEXT)
    elif cmd == "/tools":
        for spec in TOOL_SPECS:
            ui.info(f"  {spec['name']:<24} {spec['description']}")
    elif cmd == "/privacy":
        ui.info(privacy_summary(agent.backend))
    elif cmd == "/reset":
        agent.reset()
        ui.info("Conversation memory cleared.")
    else:
        ui.info(f"Unknown command {command!r}. Type /help.")
    return False


def ask_once(agent: HardwareAgent, ui: Ui, question: str) -> bool:
    """Ask one question; return False if it failed."""
    try:
        with ui.thinking():
            answer = agent.ask(question)
    except LLMError as exc:
        ui.error(str(exc))
        return False
    ui.answer(answer)
    return True


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ui = Ui(show_tool_output=args.show_tool_output)

    for env_file in (Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"):
        load_dotenv_file(env_file)

    try:
        config = LLMConfig.from_env(args.provider, args.model, args.ollama_host)
        backend = create_backend(config)
    except ConfigError as exc:
        ui.error(str(exc))
        return 2

    agent = HardwareAgent(backend, on_tool_call=ui.tool_called, on_tool_result=ui.tool_result)

    if args.once:
        return 0 if ask_once(agent, ui, args.once) else 1

    ui.banner(backend)
    while True:
        try:
            line = ui.prompt().strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print()
            ui.info("Use /exit or Ctrl-D to quit.")
            continue
        if not line:
            continue
        if line.startswith("/"):
            if handle_command(line, ui, agent):
                return 0
            continue
        try:
            ask_once(agent, ui, line)
        except KeyboardInterrupt:
            print()
            ui.info("(interrupted - that question was discarded from memory)")


if __name__ == "__main__":
    sys.exit(main())
