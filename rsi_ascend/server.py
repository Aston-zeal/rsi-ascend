"""Server adapters: render the ``vllm serve`` command of a stack configuration and manage the process."""

from __future__ import annotations

import os
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Config
from .executor import ExecError, Executor
from .measurement import ServerLaunchError
from .util import canonical_json, deep_merge, env_value, fingerprint

#: Seconds between two health checks while a server starts.
POLL_INTERVAL_S = 5.0
#: Characters of the server log kept in a ``ServerLaunchError``.
LOG_TAIL_CHARS = 2000


def _cli_key(name: str) -> str:
    """Serve-argument name in vLLM CLI style: ``profiler_config`` -> ``profiler-config``."""
    return str(name).strip().replace("_", "-")


def _env_lists(name: str, needle: str) -> bool:
    """Whether ``needle`` is one of the comma-separated values of environment variable ``name``."""
    return needle in [part.strip() for part in os.environ.get(name, "").split(",") if part.strip()]


def log_tail(path: str, limit: int = LOG_TAIL_CHARS, executor: Executor | None = None) -> str:
    """The last ``limit`` characters of a log file on the execution host; ``""`` when unreadable."""
    try:
        if executor is not None:
            return executor.read_text(path)[-limit:]
        return Path(path).read_text(encoding="utf-8", errors="replace")[-limit:]
    except (OSError, ExecError):
        return ""


# ----- command rendering ----------------------------------------------------------------


def render_serve_command(cfg: Config, stack_config: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    """Argv and environment of the server for ``stack_config``.

    Every serve argument of the stack follows the model as ``--name value``
    (names are rendered in CLI style, dashes not underscores): a list becomes
    several values, ``True`` a bare flag, ``False`` (and ``None``) nothing,
    numbers their decimal text. ``--host``, ``--port`` and
    ``--additional-config`` are always appended, then ``--profiler-config``
    (when profiling is enabled and the stack does not set it) and
    ``--tensor-parallel-size`` (when ``model.tensor_parallel`` is above one and
    the stack does not set it). ``hardware.visible_devices`` becomes
    ``ASCEND_RT_VISIBLE_DEVICES`` in the environment.
    """
    serve_args: dict[str, Any] = dict(stack_config.get("serve_args") or {})
    keys = {_cli_key(name) for name in serve_args}
    argv = [*shlex.split(str(cfg.get("server.command") or "vllm serve")), str(cfg.require("model.path"))]
    for name, value in serve_args.items():
        flag = "--" + _cli_key(name).lstrip("-")
        if value is None or value is False:
            continue
        if value is True:
            argv.append(flag)
            continue
        values = value if isinstance(value, (list, tuple)) else [value]
        if values:
            argv += [flag, *(env_value(item) for item in values)]
    argv += [
        "--host", str(cfg.get("server.host", "127.0.0.1")),
        "--port", str(cfg.get("server.port", 8000)),
        "--additional-config", canonical_json(deep_merge(stack_config.get("additional_config") or {}, {})),
    ]
    if cfg.get("profile.enabled", True) and "profiler-config" not in keys:
        argv += ["--profiler-config", str(cfg.get("server.profiler_config") or "{}")]
    tensor_parallel = int(cfg.get("model.tensor_parallel") or 1)
    if tensor_parallel > 1 and "tensor-parallel-size" not in keys:
        argv += ["--tensor-parallel-size", str(tensor_parallel)]
    env = {str(name): env_value(value) for name, value in (stack_config.get("env") or {}).items()}
    if cfg.get("hardware.visible_devices") is not None:
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(cfg.get("hardware.visible_devices"))
    return argv, env


# ----- launchers ------------------------------------------------------------------------


@dataclass
class ServerHandle:
    """A server started for one stack configuration, or the mock stand-in for one."""

    fingerprint: str
    url_base: str
    port: int
    log_path: str
    handle: dict[str, Any]
    launcher: "ServerLauncher"
    details: dict[str, Any] = field(default_factory=dict)  # readiness and warm-up evidence

    def stop(self) -> None:
        """Stop the server; a handle that is not running is left alone, so this is safe to repeat."""
        self.launcher.stop(self)


class ServerLauncher:
    """Base class: starts servers and remembers the ones that are still running."""

    def __init__(self) -> None:
        self._running: list[ServerHandle] = []

    def start(self, stack_config: dict[str, Any], *, log_dir: str) -> ServerHandle:
        """Start a server for ``stack_config`` that logs into ``log_dir``; raise ``ServerLaunchError`` on failure."""
        raise NotImplementedError

    def _register(self, handle: ServerHandle) -> ServerHandle:
        self._running.append(handle)
        return handle

    def _shutdown(self, handle: ServerHandle) -> None:
        """End whatever runs behind ``handle``; overridden by launchers that start a process."""

    def stop(self, handle: ServerHandle) -> None:
        """Stop a running server and forget it."""
        if not any(running is handle for running in self._running):
            return
        self._running = [running for running in self._running if running is not handle]
        self._shutdown(handle)

    def stop_all(self) -> None:
        """Stop every server this launcher started and that is still running."""
        for handle in list(self._running):
            self.stop(handle)


class VllmServerLauncher(ServerLauncher):
    """Starts ``vllm serve`` in the background and waits until its health endpoint answers 200."""

    def __init__(self, cfg: Config, executor: Executor, *, poll_interval_s: float = POLL_INTERVAL_S) -> None:
        super().__init__()
        self.cfg = cfg
        self.executor = executor
        self.poll_interval_s = poll_interval_s
        from .readiness import ReadinessRunner

        self.readiness = ReadinessRunner(cfg, executor, poll_interval_s=poll_interval_s)

    def start(self, stack_config: dict[str, Any], *, log_dir: str) -> ServerHandle:
        stack_fp = fingerprint(stack_config)
        host = str(self.cfg.get("server.host", "127.0.0.1"))
        port = int(self.cfg.get("server.port", 8000))
        health_path = "/" + str(self.cfg.get("server.health_path", "/health")).lstrip("/")
        health_url = f"http://{host}:{port}{health_path}"
        command, env = render_serve_command(self.cfg, stack_config)
        if self.cfg.get("hot_reload.enabled", False):
            token_env = str(self.cfg.get("hot_reload.token_env", "RSI_HOTSWAP_TOKEN"))
            token = os.environ.get(token_env)
            if token:
                env[token_env] = token
            endpoint_file = self.cfg.get("hot_reload.endpoint_file")
            if endpoint_file:
                env["RSI_HOTSWAP_ENDPOINT_FILE"] = str(endpoint_file)
            modules = self.cfg.get("hot_reload.modules") or []
            if modules:
                env["RSI_HOTSWAP_MODULES"] = ",".join(str(name) for name in modules)
        log_path = f"{log_dir}/server-{stack_fp}.log"
        marker = self.cfg.get("server.ready_log_marker")
        try:
            if marker and self.executor.http_get(health_url)[0] != 0:
                raise ServerLaunchError("the health endpoint already answers before the new launcher starts")
            raw = self.executor.start_background(command, env=env, log_path=log_path)
        except (ExecError, OSError) as exc:
            raise ServerLaunchError(f"could not start the server: {exc}") from exc
        handle = ServerHandle(stack_fp, f"http://{host}:{port}", port, log_path, raw, self)
        timeout_s = float(self.cfg.get("server.launch_timeout_s", 900))
        try:
            healthy = self._wait_until_healthy(health_url, timeout_s, handle=handle, marker=marker)
        except (ExecError, OSError) as exc:
            self._shutdown(handle)  # a server nobody can reach is of no use
            raise ServerLaunchError(f"could not check the server health: {exc}", log_tail(log_path, executor=self.executor)) from exc
        if not healthy:
            self._shutdown(handle)
            raise ServerLaunchError(f"server did not become healthy within {timeout_s:g} s", log_tail(log_path, executor=self.executor))
        try:
            ready = self.readiness.wait_ready(url_base=handle.url_base, log_tail=log_tail(log_path, executor=self.executor))
            warmup = self.readiness.warmup(url_base=handle.url_base)
            handle.details = {"readiness": ready, "warmup": warmup}
        except (TimeoutError, RuntimeError, ExecError) as exc:
            self._shutdown(handle)
            raise ServerLaunchError(str(exc), log_tail(log_path, executor=self.executor)) from exc
        return self._register(handle)

    def _wait_until_healthy(self, url: str, timeout_s: float, *, handle: ServerHandle | None = None, marker: str | None = None) -> bool:
        """Poll the health endpoint every ``poll_interval_s`` seconds; ``True`` on HTTP 200 before the deadline."""
        deadline = time.monotonic() + timeout_s
        while True:
            status, _ = self.executor.http_get(url)
            if marker and handle is not None:
                if self.executor.background_running(handle.handle) is False:
                    raise ExecError("new launcher exited before readiness")
                if status == 200 and marker in log_tail(handle.log_path, executor=self.executor):
                    return True
            elif status == 200:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(self.poll_interval_s, remaining))

    def _shutdown(self, handle: ServerHandle) -> None:
        self.executor.stop_background(handle.handle)


class MockServerLauncher(ServerLauncher):
    """Offline stand-in: hands out handles without launching anything."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg

    def start(self, stack_config: dict[str, Any], *, log_dir: str) -> ServerHandle:
        stack_fp = fingerprint(stack_config)
        if _env_lists("RSI_MOCK_SERVER_CRASH_FPS", stack_fp):
            raise ServerLaunchError("mock server crash")
        host = str(self.cfg.get("server.host", "127.0.0.1"))
        port = int(self.cfg.get("server.port", 8000))
        handle = ServerHandle(stack_fp, f"http://{host}:{port}", port, "", {}, self)
        return self._register(handle)


def make_server_launcher(cfg: Config, executor: Executor) -> ServerLauncher:
    """The server launcher named by ``server.kind``."""
    kind = cfg.get("server.kind", "vllm")
    if kind == "vllm":
        return VllmServerLauncher(cfg, executor)
    if kind == "mock":
        return MockServerLauncher(cfg)
    raise ValueError(f"server.kind must be one of vllm, mock; got {kind!r}")
