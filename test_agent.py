"""Tests for the agent loop using a scripted fake LLM backend (no network, no real tools)."""

from __future__ import annotations

import pytest

from agent import Backend, HardwareAgent, LLMConfig, LLMError, ConfigError, Message, ModelTurn, ToolCall, OllamaBackend


class ScriptedBackend(Backend):
    provider = "fake"
    model = "fake-1"

    def __init__(self, turns):
        self._turns = list(turns)
        self.seen: list[tuple[str, int, int]] = []  # (system_prefix, n_messages, n_tools)

    @property
    def is_local(self) -> bool:
        return True

    def generate(self, system, messages, tools):
        self.seen.append((system[:20], len(messages), len(tools)))
        turn = self._turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


def call(name, id="c1", **args):
    return ModelTurn("", [ToolCall(id, name, args)])


def fake_executor(name, args):
    return {"tool": name, "args_seen": args, "total_bytes": 1}


def test_tool_loop_runs_tool_then_answers_and_reports_calls():
    events = []
    backend = ScriptedBackend([call("get_memory_info"), ModelTurn("You have 16 GiB.", [])])
    agent = HardwareAgent(backend, executor=fake_executor, on_tool_call=events.append)
    assert agent.ask("How much RAM?") == "You have 16 GiB."
    assert events == ["get_memory_info"]
    roles = [m.role for m in agent.history]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert agent.history[2].tool_call_id == "c1" and agent.history[2].name == "get_memory_info"


def test_multi_turn_history_is_sent_on_follow_up_questions():
    backend = ScriptedBackend([
        call("get_memory_info"), ModelTurn("16 GiB, 1 free slot.", []),
        call("get_gpu_and_pci_info", id="c2"), ModelTurn("Intel UHD + NVIDIA MX150.", []),
    ])
    agent = HardwareAgent(backend, executor=fake_executor)
    agent.ask("Can I add more RAM?")
    agent.ask("And what about the GPU?")
    # Second user turn starts with the full first exchange (4 messages) + the new user message.
    assert backend.seen[2][1] == 5
    assert [m.content for m in agent.history if m.role == "user"] == ["Can I add more RAM?", "And what about the GPU?"]


def test_failed_turn_is_rolled_back_so_history_stays_consistent():
    backend = ScriptedBackend([call("get_cpu_info"), LLMError("network down"), ModelTurn("ok", [])])
    agent = HardwareAgent(backend, executor=fake_executor)
    with pytest.raises(LLMError):
        agent.ask("CPU?")
    assert agent.history == []
    assert agent.ask("CPU again?") == "ok"
    assert [m.role for m in agent.history] == ["user", "assistant"]


def test_unknown_tool_error_is_fed_back_to_the_model():
    from tools import execute_tool

    backend = ScriptedBackend([call("run_shell", cmd="rm -rf /"), ModelTurn("I can't do that.", [])])
    agent = HardwareAgent(backend, executor=execute_tool)
    assert agent.ask("delete everything") == "I can't do that."
    assert '"error":"unknown_tool"' in agent.history[2].content


def test_tool_budget_exhaustion_forces_a_final_answer_without_tools():
    turns = [call("get_cpu_info", id=f"c{i}") for i in range(3)] + [ModelTurn("Best effort answer.", [])]
    backend = ScriptedBackend(turns)
    agent = HardwareAgent(backend, executor=fake_executor, max_tool_rounds=3)
    assert agent.ask("loop forever") == "Best effort answer."
    assert backend.seen[-1][2] == 0  # last request offered no tools


def test_history_trim_drops_whole_turns_only():
    turns = []
    for i in range(6):
        turns += [call("get_cpu_info", id=f"c{i}"), ModelTurn(f"a{i}", [])]
    agent = HardwareAgent(ScriptedBackend(turns), executor=fake_executor, max_history_messages=8)
    for i in range(6):
        agent.ask(f"q{i}")
    history = agent.history
    assert len(history) <= 8
    assert history[0].role == "user"  # never starts mid tool-call
    for idx, msg in enumerate(history):
        if msg.role == "tool":
            assert history[idx - 1].role in {"assistant", "tool"}


def test_reset_clears_memory():
    agent = HardwareAgent(ScriptedBackend([ModelTurn("hi", [])]), executor=fake_executor)
    agent.ask("hello")
    agent.reset()
    assert agent.history == []


def test_config_rejects_unknown_provider_and_defaults_to_local_ollama(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert LLMConfig.from_env().provider == "ollama"
    with pytest.raises(ConfigError):
        LLMConfig.from_env("skynet")


def test_ollama_locality_detection():
    assert OllamaBackend("m", "http://localhost:11434").is_local
    assert OllamaBackend("m", "http://127.0.0.1:11434").is_local
    assert not OllamaBackend("m", "http://gpu-box.example.com:11434").is_local


def test_ollama_message_conversion_uses_native_tool_format():
    msgs = [
        Message("user", "RAM?"),
        Message("assistant", "", [ToolCall("x", "get_memory_info", {})]),
        Message("tool", '{"ok":true}', tool_call_id="x", name="get_memory_info"),
    ]
    out = OllamaBackend._convert("SYS", msgs)
    assert out[0] == {"role": "system", "content": "SYS"}
    assert out[2]["tool_calls"][0]["function"] == {"name": "get_memory_info", "arguments": {}}
    assert out[3] == {"role": "tool", "tool_name": "get_memory_info", "content": '{"ok":true}'}
