"""Executors: run commands on the local host or over SSH, and manage background servers.

Everything the harness does on a machine goes through an ``Executor``, so the
same coordinator works unchanged when the Ascend host is remote.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import time
import base64
import json
import uuid
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any


class ExecError(Exception):
    """A command could not be run at all (as opposed to running and failing)."""


@dataclass(frozen=True)
class CommandResult:
    command: str
    returncode: int
    stdout: str
    stderr: str
    duration_s: float

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def render_env_prefix(env: dict[str, str] | None) -> str:
    """``KEY='value' ...`` for a POSIX shell; values are single-quoted."""
    if not env:
        return ""
    return " ".join(f"{key}={shlex.quote(str(value))}" for key, value in sorted(env.items())) + " "


def join_command(command: list[str] | str) -> str:
    if isinstance(command, str):
        return command
    return " ".join(shlex.quote(str(part)) for part in command)


def _result(command: str, started: float, returncode: int, stdout: str, stderr: str) -> CommandResult:
    return CommandResult(command, returncode, stdout, stderr, time.time() - started)


class Executor:
    """Base class: runs commands, starts and stops background processes, probes HTTP endpoints."""

    kind = "base"

    # ----- commands -------------------------------------------------------------------
    def run(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, timeout_s: float | None = None) -> CommandResult:
        raise NotImplementedError

    # ----- background processes ---------------------------------------------------------
    def start_background(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, log_path: str) -> dict[str, Any]:
        """Start a detached process whose output goes to ``log_path``; return an opaque handle."""
        raise NotImplementedError

    def stop_background(self, handle: dict[str, Any], *, grace_s: float = 15.0) -> None:
        raise NotImplementedError

    # ----- HTTP -------------------------------------------------------------------------
    def background_running(self, handle: dict[str, Any]) -> bool | None:
        """Whether the launcher is alive, when the execution method can check."""
        return None

    def http_get(self, url: str, *, timeout_s: float = 5.0) -> tuple[int, str]:
        """Return ``(status, body)``; status 0 means the endpoint could not be reached."""
        raise NotImplementedError

    # ----- paths and artifacts ----------------------------------------------------------
    def execution_dir(self, path: str) -> str:
        """Where an execution adapter should write artifacts on the execution host."""
        return str(path)

    def read_text(self, path: str, *, timeout_s: float = 60.0) -> str:
        """Read a text artifact from the execution host, locally or over SSH."""
        return Path(path).read_text(encoding="utf-8", errors="replace")

    def write_text(self, path: str, text: str, *, timeout_s: float = 60.0) -> None:
        """Write a text artifact on the execution host without logging its contents."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def http_post_json(self, url: str, payload: dict[str, Any], *, timeout_s: float = 30.0) -> tuple[int, str]:
        """POST a JSON object locally; SSH executors override this with a remote temporary file + curl."""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310 - configured endpoint
                return int(response.status), response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            return int(exc.code), exc.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, OSError, ValueError):
            return 0, ""


class LocalExecutor(Executor):
    kind = "local"

    def _spawn_env(self, env: dict[str, str] | None) -> dict[str, str] | None:
        if env is None:
            return None
        merged = dict(os.environ)
        merged.update({str(k): str(v) for k, v in env.items()})
        return merged

    def _argv(self, command: list[str] | str) -> list[str]:
        if isinstance(command, list):
            return [str(part) for part in command]
        if sys.platform == "win32":
            return ["cmd", "/d", "/c", command]
        return ["bash", "-lc", command]

    def run(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, timeout_s: float | None = None) -> CommandResult:
        started = time.time()
        rendered = join_command(command)
        try:
            completed = subprocess.run(
                self._argv(command),
                cwd=cwd,
                env=self._spawn_env(env),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ExecError(f"could not run `{rendered}`: {exc}") from exc
        return _result(rendered, started, completed.returncode, completed.stdout or "", completed.stderr or "")

    def start_background(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, log_path: str) -> dict[str, Any]:
        log = Path(log_path)
        log.parent.mkdir(parents=True, exist_ok=True)
        stream = open(log, "ab")  # opened for the child; closed here after spawning
        try:
            kwargs: dict[str, Any] = {}
            if sys.platform == "win32":
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
            else:
                kwargs["start_new_session"] = True
            process = subprocess.Popen(
                self._argv(command),
                cwd=cwd,
                env=self._spawn_env(env),
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                **kwargs,
            )
        finally:
            stream.close()
        return {"pid": process.pid, "log_path": str(log), "command": join_command(command), "started": time.time()}

    def _alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True

    def stop_background(self, handle: dict[str, Any], *, grace_s: float = 15.0) -> None:
        pid = int(handle.get("pid", 0))
        if pid <= 0:
            return
        if sys.platform != "win32":
            try:
                os.killpg(pid, signal.SIGTERM)
            except OSError:
                pass
            deadline = time.time() + grace_s
            while time.time() < deadline and self._alive(pid):
                time.sleep(0.5)
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
            return
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        deadline = time.time() + grace_s
        while time.time() < deadline and self._alive(pid):
            time.sleep(0.5)

    def http_get(self, url: str, *, timeout_s: float = 5.0) -> tuple[int, str]:
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as response:  # noqa: S310 - fixed local URL
                body = response.read().decode("utf-8", errors="replace")
                return int(response.status), body
        except urllib.error.HTTPError as exc:
            return int(exc.code), exc.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, OSError, ValueError):
            return 0, ""


class SshExecutor(Executor):
    """Runs everything through one SSH connection string per command.

    ``env`` and ``cwd`` are folded into a ``bash -lc`` string on the remote side.
    Requires ``ssh`` locally and ``bash`` plus ``curl`` on the remote host.
    """

    kind = "ssh"

    def __init__(
        self,
        host: str,
        *,
        user: str | None = None,
        port: int = 22,
        key: str | None = None,
        connect_timeout_s: float = 15.0,
        local_root: str | Path | None = None,
        remote_root: str | None = None,
    ) -> None:
        self.host = host
        self.user = user
        self.port = port
        self.key = key
        self.connect_timeout_s = connect_timeout_s
        self.local_root = Path(local_root).resolve() if local_root else None
        self.remote_root = remote_root.rstrip("/") if remote_root else None

    # ----- SSH plumbing ------------------------------------------------------------------
    def _ssh_prefix(self) -> list[str]:
        target = f"{self.user}@{self.host}" if self.user else self.host
        argv = ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={int(self.connect_timeout_s)}", "-p", str(self.port)]
        if self.key:
            argv += ["-i", self.key]
        return argv + [target, "--"]

    def shell_script(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None) -> str:
        body = join_command(command)
        parts: list[str] = []
        if cwd:
            parts.append(f"cd {shlex.quote(cwd)}")
        parts.append(render_env_prefix(env) + body)
        return " && ".join(parts)

    def run(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, timeout_s: float | None = None) -> CommandResult:
        started = time.time()
        script = self.shell_script(command, cwd=cwd, env=env)
        rendered = join_command(command)
        try:
            completed = subprocess.run(
                self._ssh_prefix() + ["bash -lc " + shlex.quote(script)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ExecError(f"ssh command failed to run `{rendered}`: {exc}") from exc
        return _result(rendered, started, completed.returncode, completed.stdout or "", completed.stderr or "")

    def start_background(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, log_path: str) -> dict[str, Any]:
        body = join_command(command)
        remote_log = shlex.quote(log_path)
        script_parts: list[str] = []
        if cwd:
            script_parts.append(f"cd {shlex.quote(cwd)}")
        script_parts.append(f"mkdir -p {shlex.quote(str(PurePosixPath(log_path).parent))}")
        script_parts.append(f"{{ {render_env_prefix(env)}setsid nohup {body} > {remote_log} 2>&1 < /dev/null & echo $!; }}")
        script = " && ".join(script_parts)
        result = self.run("bash -lc " + shlex.quote(script))
        if not result.ok:
            raise ExecError(f"could not start background process over ssh: {result.stderr.strip()}")
        pid_text = result.stdout.strip().splitlines()[-1].strip() if result.stdout.strip() else "0"
        if not pid_text.isdigit() or int(pid_text) <= 0:
            raise ExecError("SSH background launch did not return a valid process ID")
        return {"pid": int(pid_text), "log_path": log_path, "command": body, "started": time.time()}

    def background_running(self, handle: dict[str, Any]) -> bool | None:
        pid = int(handle.get("pid", 0))
        if pid <= 0:
            return None
        result = self.run(f"kill -0 {pid} 2>/dev/null", timeout_s=12)
        return result.ok

    def stop_background(self, handle: dict[str, Any], *, grace_s: float = 15.0) -> None:
        pid = int(handle.get("pid", 0))
        if pid <= 0:
            return
        # setsid made the pid a process-group leader, so the negative pid signals the whole group.
        self.run(f"kill -TERM -- -{pid} 2>/dev/null || kill -TERM {pid} 2>/dev/null; sleep {int(grace_s)}; kill -KILL -- -{pid} 2>/dev/null; true")

    def http_get(self, url: str, *, timeout_s: float = 5.0) -> tuple[int, str]:
        result = self.run(f"curl -sS -m {int(timeout_s)} -w '\\n%{{http_code}}' {shlex.quote(url)} 2>/dev/null")
        lines = result.stdout.rstrip("\n").split("\n")
        if not lines or not lines[-1].strip().isdigit():
            return 0, ""
        return int(lines[-1].strip()), "\n".join(lines[:-1])
    def execution_dir(self, path: str) -> str:
        """Map a local session artifact directory to the remote execution root.

        ``session.work_dir`` is local analysis state. It is not a valid path on
        the Ascend host, so SSH sessions must set ``executor.ssh.remote_work_dir``.
        Absolute paths outside that local session directory are treated as paths
        already belonging to the remote host.
        """
        if not self.remote_root:
            raise ExecError("executor.ssh.remote_work_dir is required for SSH execution artifacts")
        candidate = Path(path)
        # A leading slash is already a POSIX absolute path on the remote host,
        # even though WindowsPath treats it as drive-relative.
        if str(path).startswith("/"):
            return candidate.as_posix()
        if candidate.is_absolute():
            try:
                relative = candidate.resolve().relative_to(self.local_root) if self.local_root else None
            except (ValueError, OSError):
                relative = None
            if relative is not None:
                return f"{self.remote_root}/{relative.as_posix()}"
            if len(candidate.parts) > 1 and candidate.parts[1] == ":":
                raise ExecError(f"local Windows path cannot be used on the remote host: {candidate}")
            return candidate.as_posix()
        return f"{self.remote_root}/{candidate.as_posix()}"

    def read_text(self, path: str, *, timeout_s: float = 60.0) -> str:
        """Read a remote text artifact through ``cat`` instead of the local filesystem."""
        result = self.run(["cat", path], timeout_s=timeout_s)
        if not result.ok:
            raise ExecError(f"could not read remote file {path}: {result.stderr[-1000:]}")
        return result.stdout

    def write_text(self, path: str, text: str, *, timeout_s: float = 60.0) -> None:
        """Write a remote text file via base64 on stdin; no secret or payload appears in argv."""
        encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
        parent = str(PurePosixPath(path).parent)
        script = f"mkdir -p {shlex.quote(parent)} && base64 -d > {shlex.quote(path)}"
        try:
            completed = subprocess.run(
                self._ssh_prefix() + ["bash -lc " + shlex.quote(script)],
                input=encoded,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ExecError(f"could not write remote file {path}: {exc}") from exc
        if completed.returncode != 0:
            raise ExecError(f"could not write remote file {path}: {completed.stderr[-1000:]}")

    def http_post_json(self, url: str, payload: dict[str, Any], *, timeout_s: float = 30.0) -> tuple[int, str]:
        """POST JSON on the remote host, using a temporary file so large multimodal payloads fit."""
        root = self.remote_root or "/tmp"
        path = f"{root}/.rsi-http-{uuid.uuid4().hex}.json"
        try:
            self.write_text(path, json.dumps(payload, ensure_ascii=False), timeout_s=timeout_s)
            result = self.run(
                ["curl", "-sS", "-X", "POST", "-H", "Content-Type: application/json", "--data-binary", f"@{path}", "-w", "\n%{http_code}", url],
                timeout_s=timeout_s,
            )
        finally:
            try:
                self.run(["rm", "-f", "--", path], timeout_s=min(timeout_s, 30.0))
            except ExecError:
                pass
        if not result.ok:
            return 0, result.stderr
        lines = result.stdout.rstrip("\n").split("\n")
        if not lines or not lines[-1].strip().isdigit():
            return 0, result.stdout
        return int(lines[-1].strip()), "\n".join(lines[:-1])


def make_executor(cfg: Any) -> Executor:
    """Build the executor a target file asks for (``executor.kind``)."""
    kind = cfg.get("executor.kind", "local")
    if kind == "ssh":
        ssh = cfg.section("executor").get("ssh", {}) if hasattr(cfg, "section") else {}
        common = dict(
            host=cfg.require("executor.ssh.host"),
            user=ssh.get("user"),
            port=int(ssh.get("port", 22)),
            key=ssh.get("key"),
            local_root=cfg.work_dir(),
            remote_root=ssh.get("remote_work_dir"),
        )
        if ssh.get("password_env"):
            from .paramiko_executor import ParamikoExecutor

            return ParamikoExecutor(
                **common,
                password_env=str(ssh["password_env"]),
                host_key_check=bool(ssh.get("host_key_check", True)),
            )
        return SshExecutor(**common)
    return LocalExecutor()
