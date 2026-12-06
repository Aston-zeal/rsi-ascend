"""Password-only SSH execution through Paramiko."""

from __future__ import annotations

import importlib
import os
import shlex
import socket
import time
from pathlib import Path, PurePosixPath
from typing import Any

from .executor import CommandResult, ExecError, SshExecutor, join_command

_STDERR_TAIL_BYTES = 64 * 1024
_READ_SIZE = 32 * 1024


def _load_paramiko() -> Any:
    """Import the optional dependency only when a connection is requested."""
    try:
        return importlib.import_module("paramiko")
    except ImportError as exc:
        raise ExecError(
            "ParamikoExecutor requires the optional 'paramiko' package; "
            "install it with `pip install paramiko`"
        ) from exc


def _close_quietly(resource: Any) -> None:
    """Close a Paramiko resource without hiding the command outcome."""
    try:
        resource.close()
    except Exception:
        pass


class ParamikoExecutor(SshExecutor):
    """Run remote commands with password authentication and no OpenSSH binary."""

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
        password_env: str,
        host_key_check: bool = True,
    ) -> None:
        """Configure password-only SSH; the password itself is never retained."""
        super().__init__(
            host,
            user=user,
            port=port,
            key=key,
            connect_timeout_s=connect_timeout_s,
            local_root=local_root,
            remote_root=remote_root,
        )
        self.password_env = password_env
        self.host_key_check = host_key_check

    def _connect(self) -> Any:
        """Create and authenticate a client using the current environment."""
        password = os.environ.get(self.password_env)
        if password is None:
            raise ExecError(
                f"SSH password environment variable {self.password_env!r} is not set"
            )

        paramiko = _load_paramiko()
        client = paramiko.SSHClient()
        if self.host_key_check:
            client.load_system_host_keys()
            client.set_missing_host_key_policy(paramiko.RejectPolicy())
        else:
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(
                hostname=self.host,
                port=self.port,
                username=self.user,
                password=password,
                timeout=self.connect_timeout_s,
                allow_agent=False,
                look_for_keys=False,
            )
        except Exception as exc:
            _close_quietly(client)
            raise ExecError(
                f"could not connect to SSH host {self.host}:{self.port}: {exc}"
            ) from exc
        return client

    def _execute(
        self,
        command: list[str] | str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float | None = None,
        input_text: str | None = None,
    ) -> tuple[int, bytes, bytes, float]:
        """Execute one command and return raw output plus a bounded stderr tail."""
        started = time.monotonic()
        rendered = join_command(command)
        script = self.shell_script(command, cwd=cwd, env=env)
        remote_command = "bash -lc " + shlex.quote(script)
        deadline = None if timeout_s is None else started + timeout_s
        client: Any = None
        channel: Any = None
        stdout = bytearray()
        stderr = bytearray()
        try:
            client = self._connect()
            stdin, stdout_stream, _ = client.exec_command(
                remote_command, timeout=timeout_s
            )
            channel = stdout_stream.channel
            if input_text is not None:
                stdin.write(input_text)
                stdin.flush()
            channel.shutdown_write()

            while True:
                if deadline is not None and time.monotonic() >= deadline:
                    raise ExecError(
                        f"ssh command timed out after {timeout_s}s: {rendered}"
                    )
                received = False
                if channel.recv_ready():
                    chunk = channel.recv(_READ_SIZE)
                    if chunk:
                        stdout.extend(chunk)
                        received = True
                if channel.recv_stderr_ready():
                    chunk = channel.recv_stderr(_READ_SIZE)
                    if chunk:
                        stderr.extend(chunk)
                        if len(stderr) > _STDERR_TAIL_BYTES:
                            del stderr[:-_STDERR_TAIL_BYTES]
                        received = True
                if (
                    channel.exit_status_ready()
                    and not channel.recv_ready()
                    and not channel.recv_stderr_ready()
                ):
                    break
                if not received:
                    time.sleep(0.01)

            returncode = int(channel.recv_exit_status())
            duration_s = time.monotonic() - started
            return returncode, bytes(stdout), bytes(stderr), duration_s
        except ExecError:
            raise
        except (socket.timeout, TimeoutError) as exc:
            raise ExecError(
                f"ssh command timed out after {timeout_s}s: {rendered}"
            ) from exc
        except Exception as exc:
            raise ExecError(f"ssh command failed to run `{rendered}`: {exc}") from exc
        finally:
            if channel is not None:
                _close_quietly(channel)
            if client is not None:
                _close_quietly(client)

    def run(
        self,
        command: list[str] | str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> CommandResult:
        """Run a remote command, returning non-zero exits as normal results."""
        returncode, stdout, stderr, duration_s = self._execute(
            command, cwd=cwd, env=env, timeout_s=timeout_s
        )
        return CommandResult(
            command=join_command(command),
            returncode=returncode,
            stdout=stdout.decode("utf-8", errors="replace"),
            stderr=stderr.decode("utf-8", errors="replace"),
            duration_s=duration_s,
        )

    def run_stdin(
        self,
        command: list[str] | str,
        input_text: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> CommandResult:
        """Run a remote command with text forwarded to its standard input."""
        returncode, stdout, stderr, duration_s = self._execute(
            command,
            cwd=cwd,
            env=env,
            timeout_s=timeout_s,
            input_text=input_text,
        )
        rendered = join_command(command)
        return CommandResult(
            rendered,
            returncode,
            stdout.decode("utf-8", errors="replace"),
            stderr.decode("utf-8", errors="replace"),
            duration_s,
        )

    def run_raw(
        self,
        command: list[str] | str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> tuple[int, bytes, bytes, float]:
        """Run a command without decoding its possibly binary standard output."""
        return self._execute(command, cwd=cwd, env=env, timeout_s=timeout_s)

    def start_background(
        self,
        command: list[str] | str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        log_path: str,
    ) -> dict[str, Any]:
        """Start a detached remote process using the inherited SSH protocol."""
        return super().start_background(
            command, cwd=cwd, env=env, log_path=log_path
        )

    def stop_background(
        self, handle: dict[str, Any], *, grace_s: float = 15.0
    ) -> None:
        """Terminate the detached process group using the inherited protocol."""
        super().stop_background(handle, grace_s=grace_s)

    def http_get(self, url: str, *, timeout_s: float = 5.0) -> tuple[int, str]:
        """Fetch a URL through remote curl using the inherited parser."""
        return super().http_get(url, timeout_s=timeout_s)

    def read_text(self, path: str, *, timeout_s: float = 60.0) -> str:
        """Read a remote UTF-8 text file through the inherited cat command."""
        return super().read_text(path, timeout_s=timeout_s)

    def write_text(self, path: str, text: str, *, timeout_s: float = 60.0) -> None:
        """Write a remote text file through SFTP, keeping passwords and payloads out of logs."""
        client: Any = None
        sftp: Any = None
        try:
            client = self._connect()
            sftp = client.open_sftp()
            parts = PurePosixPath(path).parent.parts
            current = "/" if PurePosixPath(path).is_absolute() else "."
            for part in parts:
                if part in ("/", "."):
                    continue
                current = str(PurePosixPath(current) / part)
                try:
                    sftp.mkdir(current)
                except OSError:
                    pass
            with sftp.open(path, "w") as stream:
                stream.write(text)
        except ExecError:
            raise
        except Exception as exc:
            raise ExecError(f"could not write remote file {path}: {exc}") from exc
        finally:
            _close_quietly(sftp)
            _close_quietly(client)
