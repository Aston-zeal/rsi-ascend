"""Command-line coding agents as backends: DeepSeek Harness, Claude Code, Codex.

Each backend launches the agent's non-interactive mode as a subprocess. The
planner runs read-only and answers in its stdout; a specialist works inside a
workspace and reports through ``specialist_done.json`` plus the files it
changed.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from .base import AgentBackend, AgentReply, TaskResult

_DONE_FILE = "specialist_done.json"


def _tail(text: str, limit: int = 2000) -> str:
    return text[-limit:]


class CliAgentBackend(AgentBackend):
    """Shared subprocess plumbing."""

    def __init__(self, command: str | None, model: str | None, turn_timeout_s: float) -> None:
        self.command = command
        self.model = model
        self.turn_timeout_s = float(turn_timeout_s)

    # ----- to be provided by each backend ------------------------------------------------
    def executable(self) -> list[str]:
        raise NotImplementedError

    def planner_argv(self, system_prompt: str, user_prompt: str, workspace: Path) -> list[str]:
        raise NotImplementedError

    def task_argv(self, task_prompt: str, workspace: Path) -> list[str]:
        raise NotImplementedError

    def planner_env(self, workspace: Path) -> dict[str, str]:
        return {}

    def task_env(self, workspace: Path) -> dict[str, str]:
        return {}

    def extract_reply(self, stdout: str) -> str:
        return stdout

    # ----- shared ----------------------------------------------------------------------------
    def check(self) -> list[str]:
        argv = self.executable()
        if not argv:
            return [f"{self.name}: no command configured"]
        from shutil import which

        if os.sep in argv[0]:
            return [] if Path(argv[0]).exists() else [f"{self.name}: executable not found: {argv[0]}"]
        return [] if which(argv[0]) else [f"{self.name}: executable `{argv[0]}` not found on PATH"]

    def _run(self, argv: list[str], *, cwd: Path, env_extra: dict[str, str], timeout_s: float) -> tuple[int, str, str, float]:
        started = time.time()
        env = dict(os.environ)
        env.update(env_extra)
        try:
            completed = subprocess.run(
                argv,
                cwd=str(cwd),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return 124, "", f"agent timed out after {timeout_s:.0f} s", time.time() - started
        except OSError as exc:
            return 127, "", f"could not start agent: {exc}", time.time() - started
        return completed.returncode, completed.stdout or "", completed.stderr or "", time.time() - started

    def run_turn(self, system_prompt: str, user_prompt: str) -> AgentReply:
        workspace = Path(os.environ.get("RSI_AGENT_HOME", str(Path.home() / ".rsi-ascend" / "planner")))
        workspace.mkdir(parents=True, exist_ok=True)
        rc, stdout, stderr, duration = self._run(
            self.planner_argv(system_prompt, user_prompt, workspace),
            cwd=workspace,
            env_extra=self.planner_env(workspace),
            timeout_s=self.turn_timeout_s,
        )
        text = self.extract_reply(stdout)
        # A planner may also write its envelope to a file; the file wins when stdout has none.
        written = workspace / "reply.json"
        if "intents" not in text and written.is_file():
            try:
                text = text + "\n" + written.read_text(encoding="utf-8")
            except OSError:
                pass
        ok = rc == 0 and bool(text.strip())
        return AgentReply(text=text, ok=ok, error=None if ok else f"exit {rc}: {_tail(stderr)}", duration_s=duration)

    def run_task(self, *, workspace: str, instructions: str, task_prompt: str, timeout_s: float) -> TaskResult:
        root = Path(workspace)
        root.mkdir(parents=True, exist_ok=True)
        (root / "AGENTS.md").write_text(instructions, encoding="utf-8")
        done_path = root / _DONE_FILE
        if done_path.exists():
            done_path.unlink()
        rc, stdout, stderr, duration = self._run(
            self.task_argv(task_prompt, root), cwd=root, env_extra=self.task_env(root), timeout_s=timeout_s
        )
        done: dict[str, Any] | None = None
        if done_path.is_file():
            try:
                loaded = json.loads(done_path.read_text(encoding="utf-8"))
                done = loaded if isinstance(loaded, dict) else None
            except ValueError:
                done = None
        files = _changed_files(root)
        ok = rc == 0 and (done is not None or bool(files))
        error = None if ok else f"exit {rc}: {_tail(stderr)}"
        return TaskResult(ok=ok, text=stdout.strip(), error=error, files=files, done=done, stdout=stdout, duration_s=duration)


def _changed_files(root: Path) -> list[str]:
    """Files the specialist changed: from git when the workspace is a repository, else nothing tracked."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if completed.returncode != 0:
        return []
    ignored = {"AGENTS.md", _DONE_FILE}
    files: list[str] = []
    for line in completed.stdout.splitlines():
        if len(line) < 4:
            continue
        path = line[3:].strip().strip('"')
        if path and path not in ignored:
            files.append(path)
    return files


class DshBackend(CliAgentBackend):
    """DeepSeek Harness in headless mode: ``dsh --profile headless --patch <file> -- -- <task>``.

    The system prompt is written as ``AGENTS.md`` into a private ``DSH_HOME``;
    the patch disables the session-title plugin (which breaks headless boots)
    and optionally selects a model. Planner turns run read-only; specialist
    tasks run with write access limited to their workspace.
    """

    name = "dsh"

    def __init__(self, command: str | None, model: str | None, turn_timeout_s: float, extra_patch: str | None = None) -> None:
        super().__init__(command, model, turn_timeout_s)
        self.extra_patch = extra_patch

    def _extra_patch_argv(self) -> list[str]:
        return ["--patch", self.extra_patch] if self.extra_patch else []

    def executable(self) -> list[str]:
        import shlex

        return shlex.split(self.command) if self.command else ["dsh"]

    def _prepare_home(self, workspace: Path, system_prompt: str) -> tuple[Path, Path]:
        home = workspace / ".dsh-home"
        home.mkdir(parents=True, exist_ok=True)
        (home / "AGENTS.md").write_text(system_prompt, encoding="utf-8")
        lines = ["- id: session-title-llm", "  disabled: true", "- id: agent-instructions", "  config:", f"    maxBytes: {max(65536, len(system_prompt.encode('utf-8')) + 65536)}"]
        if self.model:
            lines += ["- id: agent-default-model", "  config:", f"    model: {json.dumps(self.model)}"]
        patch = home / "planner_patch.yml"
        patch.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return home, patch

    def planner_argv(self, system_prompt: str, user_prompt: str, workspace: Path) -> list[str]:
        _, patch = self._prepare_home(workspace, system_prompt)
        return self.executable() + ["--profile", "headless", "--patch", str(patch)] + self._extra_patch_argv() + ["--", "--", user_prompt]

    def planner_env(self, workspace: Path) -> dict[str, str]:
        return {
            "DSH_HOME": str(workspace / ".dsh-home"),
            "DSH_PERMISSION_MODE": "read-only",
            "DSH_TELEMETRY_MODE": "DISABLED",
        }

    def task_argv(self, task_prompt: str, workspace: Path) -> list[str]:
        return self.executable() + ["--profile", "headless"] + self._extra_patch_argv() + ["--", "--", task_prompt]

    def task_env(self, workspace: Path) -> dict[str, str]:
        return {"DSH_PERMISSION_MODE": "workspace-write", "DSH_TELEMETRY_MODE": "DISABLED"}

    def extract_reply(self, stdout: str) -> str:
        return stdout


class ClaudeCodeBackend(CliAgentBackend):
    """Claude Code in print mode: ``claude -p <prompt> --output-format json``."""

    name = "claude-code"

    def executable(self) -> list[str]:
        import shlex

        return shlex.split(self.command) if self.command else ["claude"]

    def _model(self) -> list[str]:
        return ["--model", str(self.model)] if self.model else []

    def planner_argv(self, system_prompt: str, user_prompt: str, workspace: Path) -> list[str]:
        return self.executable() + ["-p", f"{system_prompt}\n\n---\n\n{user_prompt}", "--output-format", "json", "--permission-mode", "plan"] + self._model()

    def task_argv(self, task_prompt: str, workspace: Path) -> list[str]:
        return self.executable() + [
            "-p",
            task_prompt,
            "--output-format", "json",
            "--permission-mode", "acceptEdits",
            "--allowedTools", "Read", "Edit", "Write", "Bash(git *)", "Bash(python *)",
        ] + self._model()

    def extract_reply(self, stdout: str) -> str:
        try:
            document = json.loads(stdout.strip() or "null")
        except ValueError:
            return stdout
        if isinstance(document, dict):
            return str(document.get("result", ""))
        return stdout


class CodexBackend(CliAgentBackend):
    """Codex CLI in non-interactive mode: ``codex exec --json <task>``."""

    name = "codex"

    def executable(self) -> list[str]:
        import shlex

        return shlex.split(self.command) if self.command else ["codex"]

    def _model(self) -> list[str]:
        return ["--model", str(self.model)] if self.model else []

    def planner_argv(self, system_prompt: str, user_prompt: str, workspace: Path) -> list[str]:
        return self.executable() + ["exec", "--json", "--skip-git-repo-check", "--sandbox", "read-only"] + self._model() + [f"{system_prompt}\n\n---\n\n{user_prompt}"]

    def task_argv(self, task_prompt: str, workspace: Path) -> list[str]:
        return self.executable() + ["exec", "--json", "--skip-git-repo-check", "--sandbox", "workspace-write"] + self._model() + [task_prompt]

    def extract_reply(self, stdout: str) -> str:
        last = ""
        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            item = event.get("item") if isinstance(event, dict) else None
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                last = item["text"]
        return last or stdout
