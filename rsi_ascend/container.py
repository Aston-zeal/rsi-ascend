"""User-configured container lifecycle and SSH execution handoff.

The manager deliberately knows no container runtime commands. Creation,
readiness, existence checks, and cleanup all come from the target file.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable

from .config import Config, ConfigError
from .executor import CommandResult, ExecError, Executor, make_executor

_Command = str | list[str]
_ERROR_TAIL_CHARS = 2000


@dataclass(frozen=True)
class ContainerInfo:
    """Connection and execution details for a started or reused container."""

    name: str | None
    host: str
    port: int
    user: str
    work_dir: str


class ContainerManager:
    """Create or reuse a container, then prove password-SSH connectivity."""

    def __init__(
        self,
        cfg: Config,
        host_executor: Executor,
        *,
        executor_factory: Callable[[Config], Executor] | None = None,
    ) -> None:
        self.cfg = cfg
        self.host_executor = host_executor
        self._executor_factory = executor_factory
        self._info: ContainerInfo | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("container.enabled", False))

    @property
    def info(self) -> ContainerInfo:
        """Return started container details; disabled/unstarted managers have none."""
        if self._info is None:
            raise ExecError("container info requires an enabled, successfully started container")
        return self._info

    def _command(self, path: str, *, required: bool = False) -> _Command | None:
        value: Any = self.cfg.get(path)
        if value is None or value == "":
            if required:
                raise ConfigError(f"target file is missing required value `{path}`")
            return None
        if isinstance(value, str):
            if value.strip():
                return value
        elif isinstance(value, list) and value and all(isinstance(part, str) and part for part in value):
            return list(value)
        if required:
            raise ConfigError(f"{path} must be a non-empty command string or string list")
        raise ConfigError(f"{path} must be null or a non-empty command string or string list")

    def _port(self) -> int:
        value: Any = self.cfg.get("container.ssh.port")
        if value is None or value == "":
            raise ConfigError("target file is missing required value `container.ssh.port`")
        if isinstance(value, bool):
            raise ConfigError("container.ssh.port must be an integer from 1 to 65535")
        try:
            port = int(value)
        except (TypeError, ValueError) as exc:
            raise ConfigError("container.ssh.port must be an integer from 1 to 65535") from exc
        if not 1 <= port <= 65535:
            raise ConfigError("container.ssh.port must be an integer from 1 to 65535")
        return port

    def _password_env(self) -> str:
        value: Any = self.cfg.get("container.ssh.password_env")
        if not isinstance(value, str) or not value.isidentifier() or value.upper() != value:
            raise ConfigError("container.ssh.password_env must be an uppercase environment-variable name")
        # Only the variable's name is copied. Its value is exclusively consumed
        # by the password-capable executor created by executor_factory.
        return value

    def _timeout(self) -> float:
        value: Any = self.cfg.get("container.start_timeout_s", 300)
        try:
            timeout = float(value)
        except (TypeError, ValueError) as exc:
            raise ConfigError("container.start_timeout_s must be a positive number") from exc
        if timeout <= 0:
            raise ConfigError("container.start_timeout_s must be a positive number")
        return timeout

    @staticmethod
    def _checked_run(executor: Executor, command: _Command, action: str, timeout_s: float) -> CommandResult:
        result = executor.run(command, timeout_s=timeout_s)
        if result.ok:
            return result
        detail = result.stderr.strip()[-_ERROR_TAIL_CHARS:]
        message = f"{action} exited with status {result.returncode}"
        if detail:
            message += f": {detail}"
        raise ExecError(message)

    def _container_config(self, info: ContainerInfo, password_env: str) -> Config:
        data: dict[str, Any] = copy.deepcopy(self.cfg.data)
        executor = data.setdefault("executor", {})
        executor["kind"] = "ssh"
        # Replace rather than extend the host SSH mapping so its key or other
        # authentication settings cannot leak into the password-only session.
        executor["ssh"] = {
            "host": info.host,
            "port": info.port,
            "user": info.user,
            "password_env": password_env,
            "host_key_check": bool(self.cfg.get("container.ssh.host_key_check", False)),
            "key": None,  # the container is password-only; never inherit the host key
            "remote_work_dir": info.work_dir,
        }
        return Config(data, source=self.cfg.source)

    def start(self) -> tuple[Executor, ContainerInfo | None]:
        """Return the execution target and optional container details.

        Disabled mode is a strict passthrough: ``(host_executor, None)`` and no
        commands or executor construction. Enabled mode returns a new executor
        only after its container-side ``true`` connectivity check succeeds.
        """
        if not self.enabled:
            return self.host_executor, None

        # Validate every startup prerequisite before the first host-side call.
        create_command = self._command("container.create_command", required=True)
        exists_command = self._command("container.exists_command")
        ready_command = self._command("container.ready_command")
        port = self._port()
        password_env = self._password_env()
        timeout_s = self._timeout()
        host_value = self.cfg.get("container.ssh.host") or self.cfg.get("executor.ssh.host")
        if not host_value:
            raise ConfigError("container.ssh.host or executor.ssh.host must identify the container SSH host")
        name_value = self.cfg.get("container.name")
        info = ContainerInfo(
            name=str(name_value) if name_value is not None else None,
            host=str(host_value),
            port=port,
            user=str(self.cfg.get("container.ssh.user", "root") or "root"),
            work_dir=str(self.cfg.get("container.work_dir", "/tmp/rsi-ascend") or "/tmp/rsi-ascend"),
        )

        exists = False
        if exists_command is not None and bool(self.cfg.get("container.reuse", True)):
            exists = self.host_executor.run(exists_command, timeout_s=timeout_s).ok

        if not exists:
            assert create_command is not None  # narrowed by required=True
            self._checked_run(self.host_executor, create_command, "container create command", timeout_s)
        if ready_command is not None:
            self._checked_run(self.host_executor, ready_command, "container ready command", timeout_s)

        container_cfg = self._container_config(info, password_env)
        factory = self._executor_factory or make_executor
        container_executor = factory(container_cfg)
        self._checked_run(container_executor, "true", "container SSH connectivity check", timeout_s)
        self._info = info
        return container_executor, info

    def stop(self) -> None:
        """Run configured cleanup only for explicit auto-removal."""
        if not self.enabled or not bool(self.cfg.get("container.auto_remove", False)):
            return
        cleanup_command = self._command("container.cleanup_command")
        if cleanup_command is None:
            return
        self._checked_run(self.host_executor, cleanup_command, "container cleanup command", self._timeout())


__all__ = ["ContainerInfo", "ContainerManager"]
