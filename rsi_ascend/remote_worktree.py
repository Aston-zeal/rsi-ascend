"""Mirror a remote checkout locally and apply agent diffs in remote worktrees."""

from __future__ import annotations

import copy
import io
import os
import posixpath
import re
import shlex
import shutil
import stat
import subprocess
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any

from .config import Config
from .executor import CommandResult, ExecError, SshExecutor
from .worktree import WorktreeError, create_worktree, remove_worktree

_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*\Z")
_COMMIT = re.compile(r"[0-9a-fA-F]{1,64}\Z")


def _extraction_path(path: Path) -> Path:
    """Use the extended-length Windows path for deeply nested AscendC sources."""
    if os.name != "nt":
        return path
    absolute = str(path.resolve())
    if absolute.startswith("\\\\?\\"):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


@dataclass(frozen=True)
class RemoteWorktree:
    """Paired local editing and remote validation worktrees."""

    local_path: Path
    remote_path: str
    branch: str
    base_commit: str


class RemoteWorktreeManager:
    """Keep coding-agent edits local; use SSH only for remote git operations."""

    def __init__(self, cfg: Config, executor: SshExecutor, work_dir: Path) -> None:
        self.cfg = cfg
        self.executor = executor
        self.work_dir = Path(work_dir).expanduser().resolve()
        self.mirror_path = self.work_dir / "remote-mirror" / "framework"
        self.local_worktrees = self.work_dir / "local-worktrees"
        self.checkout = self._remote_checkout(str(cfg.get("framework.checkout", "") or ""))
        self.remote_root = self._remote_root(executor.remote_root)

    @staticmethod
    def _remote_checkout(value: str) -> str:
        """Validate the configured remote checkout before interpolating commands."""
        path = PurePosixPath(value)
        if not value or not path.is_absolute() or "\\" in value or ".." in path.parts:
            raise WorktreeError("framework.checkout must be an absolute POSIX path on the remote host")
        return path.as_posix()

    @staticmethod
    def _remote_root(value: str | None) -> str:
        """Validate the remote directory that may contain validation worktrees."""
        if not value:
            raise WorktreeError("executor.remote_root is required for remote worktrees")
        path = PurePosixPath(value)
        if not path.is_absolute() or "\\" in value or ".." in path.parts:
            raise WorktreeError("executor.remote_root must be an absolute POSIX path without `..`")
        return path.as_posix()

    @staticmethod
    def _component(value: str, name: str) -> str:
        """Accept one conservative git-ref component and safe path segment."""
        if not _COMPONENT.fullmatch(value) or value in {".", ".."}:
            raise WorktreeError(f"{name} must be a non-empty identifier containing only letters, digits, `._@-`")
        return value

    def local_config(self) -> Config:
        """Return a deep-copied config targeting the local mirror."""
        data: dict[str, Any] = copy.deepcopy(self.cfg.data)
        data.setdefault("framework", {})["checkout"] = str(self.mirror_path)
        return Config(data, source=self.cfg.source)

    def _ssh_url(self) -> str:
        """Build the SSH URL used only by local git clone/fetch operations."""
        host = str(self.executor.host)
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        user = f"{self.executor.user}@" if self.executor.user else ""
        return f"ssh://{user}{host}{self.checkout}"

    def _git_ssh_command(self) -> str:
        """Mirror the executor's SSH authentication settings for local git."""
        argv = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={int(getattr(self.executor, 'connect_timeout_s', 15.0))}",
            "-p",
            str(int(self.executor.port)),
        ]
        if self.executor.key:
            argv.extend(["-i", str(self.executor.key)])
        return shlex.join(argv)

    def _run_local(self, args: list[str]) -> str:
        """Run git locally with SSH settings, confined by its explicit arguments."""
        env = os.environ.copy()
        env["GIT_SSH_COMMAND"] = self._git_ssh_command()
        try:
            completed = subprocess.run(
                ["git", *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
                env=env,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise WorktreeError(f"local git {' '.join(args[:2])} failed to run: {exc}") from exc
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()[-1500:]
            raise WorktreeError(f"local git {' '.join(args[:2])} failed: {detail}")
        return completed.stdout

    def _remove_local_mirror_tree(self, path: Path) -> None:
        resolved = path.resolve()
        if resolved != path.absolute() or not resolved.is_relative_to(self.work_dir) or resolved == self.work_dir:
            raise WorktreeError(f"local mirror escapes the session work dir: {resolved}")

        def remove_readonly(operation: Any, filename: str, info: Any) -> None:
            if os.name != "nt" or not isinstance(info[1], PermissionError):
                raise info[1]
            os.chmod(filename, stat.S_IWRITE)
            operation(filename)

        shutil.rmtree(_extraction_path(resolved), onerror=remove_readonly)

    def _sync_mirror_from_archive(self, commit: str) -> None:
        """Mirror a password-only SSH host through `git archive`, without local git prompting."""
        if (self.mirror_path / ".git").is_dir():
            try:
                archived_commit = self._run_local(
                    ["-C", str(self.mirror_path), "config", "--local", "--get", "rsi.remoteSourceCommit"]
                ).strip()
            except WorktreeError:
                archived_commit = ""
            if archived_commit == commit:
                return
        run_raw = getattr(self.executor, "run_raw", None)
        if not callable(run_raw):
            raise WorktreeError("password SSH mirroring requires executor.run_raw for git archive")
        code, payload, stderr, _ = run_raw(["git", "-C", self.checkout, "archive", "--format=tar", commit])
        if code != 0:
            raise WorktreeError(f"remote git archive failed: {stderr.decode('utf-8', errors='replace')[-1500:]}")
        self.mirror_path.parent.mkdir(parents=True, exist_ok=True)
        staging = self.mirror_path.parent / ".archive-staging"
        extraction_path = _extraction_path(staging)
        if staging.exists():
            self._remove_local_mirror_tree(staging)
        staging.mkdir(parents=True)
        try:
            with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as archive:
                members = archive.getmembers()
                for member in members:
                    member_path = PurePosixPath(member.name)
                    if (
                        member_path.is_absolute() or ".." in member_path.parts
                        or not (member.isdir() or member.isfile())
                        or (os.name == "nt" and any("\\" in part or ":" in part for part in member_path.parts))
                    ):
                        raise WorktreeError(f"unsafe path or link in remote git archive: {member.name}")
                if os.name == "nt":
                    for member in members:
                        target = extraction_path.joinpath(*PurePosixPath(member.name).parts)
                        if member.isdir():
                            target.mkdir(parents=True, exist_ok=True)
                        else:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            reader = archive.extractfile(member)
                            if reader is None:
                                raise WorktreeError(f"remote archive omitted file contents: {member.name}")
                            with reader, target.open("wb") as writer:
                                shutil.copyfileobj(reader, writer)
                else:
                    try:
                        archive.extractall(extraction_path, filter="data")
                    except TypeError:  # Python versions before tarfile extraction filters
                        archive.extractall(extraction_path)
            self._run_local(["-C", str(staging), "init", "-q"])
            if os.name == "nt":
                self._run_local(["-C", str(staging), "config", "core.longpaths", "true"])
            self._run_local(["-C", str(staging), "add", "-A"])
            self._run_local([
                "-C", str(staging), "-c", "user.name=rsi-ascend", "-c", "user.email=rsi@localhost",
                "commit", "-q", "--allow-empty", "-m", "remote snapshot",
            ])
            self._run_local(["-C", str(staging), "config", "--local", "rsi.remoteSourceCommit", commit])
            if self.mirror_path.exists():
                self._remove_local_mirror_tree(self.mirror_path)
            staging.replace(self.mirror_path)
        finally:
            if staging.exists():
                self._remove_local_mirror_tree(staging)

    def _sync_mirror(self, commit: str) -> None:
        """Clone if needed, then always fetch and detach at the requested commit."""
        if getattr(self.executor, "password_env", None):
            self._sync_mirror_from_archive(commit)
            return
        self.mirror_path.parent.mkdir(parents=True, exist_ok=True)
        if self.mirror_path.exists() and not (self.mirror_path / ".git").exists():
            raise WorktreeError(f"local mirror exists but is not a git checkout: {self.mirror_path}")
        if not (self.mirror_path / ".git").exists():
            self._run_local(["clone", "--no-checkout", self._ssh_url(), str(self.mirror_path)])
        self._run_local(["-C", str(self.mirror_path), "fetch", "--force", "origin"])
        self._run_local(["-C", str(self.mirror_path), "checkout", "--detach", commit])

    def _remote(self, command: list[str], action: str) -> CommandResult:
        """Run one quoted remote command and turn all failures into WorktreeError."""
        rendered = shlex.join(command)
        try:
            result = self.executor.run(rendered)
        except (ExecError, OSError, subprocess.TimeoutExpired) as exc:
            raise WorktreeError(f"{action} failed to run: {exc}") from exc
        if not result.ok:
            detail = (result.stderr or result.stdout).strip()[-1500:]
            raise WorktreeError(f"{action} failed: {detail}")
        return result

    def _remote_worktree_path(self, attempt_id: str) -> str:
        """Construct a direct child of the configured remote worktree directory."""
        self._component(attempt_id, "attempt_id")
        return posixpath.join(self.remote_root, "worktrees", attempt_id)

    def _check_remote_path(self, path: str) -> None:
        """Reject forged paths outside the manager's remote worktree directory."""
        candidate = PurePosixPath(path)
        expected_parent = PurePosixPath(self.remote_root) / "worktrees"
        if (
            not candidate.is_absolute()
            or "\\" in path
            or ".." in candidate.parts
            or candidate.parent != expected_parent
            or not candidate.name
        ):
            raise WorktreeError(f"remote worktree path is outside {expected_parent}: {path}")

    def create(self, *, session_id: str, attempt_id: str) -> RemoteWorktree:
        """Synchronize the mirror, then create matching local and remote worktrees."""
        self._component(session_id, "session_id")
        remote_path = self._remote_worktree_path(attempt_id)
        branch = f"rsi/{session_id}/{attempt_id}"
        head = self._remote(["git", "-C", self.checkout, "rev-parse", "HEAD"], "remote HEAD lookup")
        commit = head.stdout.strip()
        if not _COMMIT.fullmatch(commit):
            raise WorktreeError(f"remote HEAD lookup returned an invalid commit: {commit!r}")

        self._sync_mirror(commit)
        staging = self.local_worktrees / ".staging"
        staging.mkdir(parents=True, exist_ok=True)
        destination = self.local_worktrees / attempt_id
        if destination.exists():
            raise WorktreeError(f"local worktree path already exists: {destination}")
        try:
            created_path = create_worktree(
                self.local_config(),
                SimpleNamespace(session_id=session_id),
                attempt_id=attempt_id,
                work_dir=staging,
            )
            if created_path != destination:
                self._run_local(
                    ["-C", str(self.mirror_path), "worktree", "move", str(created_path), str(destination)]
                )
        except (WorktreeError, OSError, subprocess.SubprocessError) as exc:
            raise WorktreeError(f"local worktree creation failed: {exc}") from exc

        local_path = destination

        try:
            self._remote(
                ["git", "-C", self.checkout, "worktree", "add", "-b", branch, remote_path, commit],
                "remote worktree creation",
            )
        except WorktreeError as exc:
            try:
                remove_worktree(self.local_config(), local_path)
            except Exception as cleanup_exc:
                raise WorktreeError(f"{exc}; local rollback also failed: {cleanup_exc}") from exc
            raise

        return RemoteWorktree(Path(local_path), remote_path, branch, commit)

    def _run_stdin(self, command: str, diff: str) -> CommandResult:
        """Forward patch text through a fake hook or the real executor's SSH prefix."""
        fake_hook = getattr(self.executor, "run_stdin", None)
        if callable(fake_hook):
            return fake_hook(command, diff)  # type: ignore[no-any-return]
        prefix_factory = getattr(self.executor, "_ssh_prefix", None)
        if not callable(prefix_factory):
            raise WorktreeError("SSH executor supports neither run_stdin nor _ssh_prefix")
        argv = [str(part) for part in prefix_factory()]
        started = time.monotonic()
        try:
            completed = subprocess.run(
                [*argv, "bash -lc " + shlex.quote(command)],
                input=diff,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise WorktreeError(f"remote patch command failed to run: {exc}") from exc
        return CommandResult(
            command,
            completed.returncode,
            completed.stdout or "",
            completed.stderr or "",
            time.monotonic() - started,
        )

    def apply(self, worktree: RemoteWorktree, diff: str) -> None:
        """Check and apply a diff through SSH stdin in the remote worktree."""
        self._check_remote_path(worktree.remote_path)
        try:
            check = self._run_stdin(shlex.join(["git", "-C", worktree.remote_path, "apply", "--check", "-"]), diff)
            if not check.ok:
                detail = (check.stderr or check.stdout).strip()[-1500:]
                raise WorktreeError(f"remote patch check failed: {detail}")
            applied = self._run_stdin(shlex.join(["git", "-C", worktree.remote_path, "apply", "-"]), diff)
            if not applied.ok:
                detail = (applied.stderr or applied.stdout).strip()[-1500:]
                raise WorktreeError(f"remote patch apply failed: {detail}")
        except WorktreeError:
            raise
        except (ExecError, OSError, subprocess.SubprocessError) as exc:
            raise WorktreeError(f"remote patch operation failed: {exc}") from exc

    def remove(self, worktree: RemoteWorktree) -> None:
        """Attempt both remote and local cleanup, reporting all failures together."""
        failures: list[str] = []
        try:
            self._check_remote_path(worktree.remote_path)
            self._remote(
                ["git", "-C", self.checkout, "worktree", "remove", "--force", worktree.remote_path],
                "remote worktree removal",
            )
        except Exception as exc:
            failures.append(f"remote cleanup failed: {exc}")
        try:
            local_path = Path(worktree.local_path).expanduser().resolve()
            local_path.relative_to(self.work_dir)
            remove_worktree(self.local_config(), local_path)
            if local_path.exists():
                raise WorktreeError(f"local worktree still exists after removal: {local_path}")
        except Exception as exc:
            failures.append(f"local cleanup failed: {exc}")
        if failures:
            raise WorktreeError("; ".join(failures))


__all__ = ["RemoteWorktree", "RemoteWorktreeManager"]
