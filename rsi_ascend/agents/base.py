"""Agent backends: how the harness talks to a coding agent.

Two roles use the same interface:

* the **planner** (``run_turn``) is stateless and read-only. It receives one
  prompt built from the session state and must answer with a JSON intent
  envelope. Free text in its reply is ignored.
* a **specialist** (``run_task``) works inside one workspace with tools and
  returns what it changed. Its report is evidence for the coordinator to
  verify, never a result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AgentReply:
    text: str
    ok: bool
    error: str | None = None
    duration_s: float = 0.0


@dataclass(frozen=True)
class TaskResult:
    ok: bool
    text: str = ""
    error: str | None = None
    files: list[str] = field(default_factory=list)  # paths changed inside the workspace (relative)
    done: dict[str, Any] | None = None  # contents of specialist_done.json when the specialist wrote one
    stdout: str = ""
    duration_s: float = 0.0


class AgentBackend:
    """Base class for every backend."""

    name = "base"

    def check(self) -> list[str]:
        """Problems that would stop this backend from running; empty when it is ready."""
        return []

    def run_turn(self, system_prompt: str, user_prompt: str) -> AgentReply:
        raise NotImplementedError

    def run_task(self, *, workspace: str, instructions: str, task_prompt: str, timeout_s: float) -> TaskResult:
        raise NotImplementedError


def make_backend(cfg: Any) -> AgentBackend:
    """Build the agent backend a target file asks for (``agent.backend``)."""
    name = cfg.get("agent.backend", "dsh")
    if name == "mock":
        from .mock import MockBackend

        return MockBackend(cfg.get("agent.mock_script"))
    from .cli_backends import ClaudeCodeBackend, CodexBackend, DshBackend

    command = cfg.get("agent.command")
    timeout = float(cfg.get("agent.turn_timeout_s", 900))
    model = cfg.get("agent.model")
    if name == "dsh":
        return DshBackend(command=command, model=model, turn_timeout_s=timeout, extra_patch=cfg.get("agent.patch"))
    if name == "claude-code":
        return ClaudeCodeBackend(command=command, model=model, turn_timeout_s=timeout)
    if name == "codex":
        return CodexBackend(command=command, model=model, turn_timeout_s=timeout)
    raise ValueError(f"unknown agent backend `{name}`")
