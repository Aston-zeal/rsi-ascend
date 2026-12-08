"""Tests for paired local mirrors and remote validation worktrees."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from rsi_ascend import remote_worktree as remote_module
from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult, ExecError, SshExecutor
from rsi_ascend.remote_worktree import RemoteWorktree, RemoteWorktreeManager
from rsi_ascend.worktree import WorktreeError


def command_result(
    command: str = "git",
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
) -> CommandResult:
    """Build a deterministic executor result."""
    return CommandResult(command, returncode, stdout, stderr, 0.01)


class FakeExecutor:
    """Record remote commands without opening network connections."""

    def __init__(self, *, remote_root: str | None = "/srv/rsi", head: str = "a" * 40) -> None:
        self.host = "ascend.example"
        self.user = "alice"
        self.port = 22
        self.key: str | None = None
        self.connect_timeout_s = 15.0
        self.remote_root = remote_root
        self.head = head
        self.commands: list[str] = []
        self.stdin_calls: list[tuple[str, str]] = []
        self.run_results: list[CommandResult | Exception] = []
        self.stdin_results: list[CommandResult | Exception] = []

    def run(self, command: list[str] | str, **kwargs: Any) -> CommandResult:
        """Return queued results or successful defaults for remote git."""
        del kwargs
        rendered = command if isinstance(command, str) else " ".join(command)
        self.commands.append(rendered)
        if self.run_results:
            item = self.run_results.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return command_result(rendered, stdout=self.head + "\n" if "rev-parse HEAD" in rendered else "")

    def run_stdin(self, command: str, diff: str) -> CommandResult:
        """Return queued results for the two patch commands."""
        self.stdin_calls.append((command, diff))
        if self.stdin_results:
            item = self.stdin_results.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return command_result(command)


def make_manager(
    tmp_path: Path,
    executor: Any | None = None,
    *,
    checkout: str = "/srv/framework",
) -> RemoteWorktreeManager:
    """Construct a manager rooted entirely below a temporary directory."""
    cfg = Config({"framework": {"checkout": checkout}, "session": {"work_dir": str(tmp_path)}})
    return RemoteWorktreeManager(cfg, executor or FakeExecutor(), tmp_path)


def make_worktree(manager: RemoteWorktreeManager, attempt_id: str = "attempt-1") -> RemoteWorktree:
    """Build a valid value object without running create()."""
    return RemoteWorktree(
        manager.local_worktrees / attempt_id,
        f"{manager.remote_root}/worktrees/{attempt_id}",
        f"rsi/session-1/{attempt_id}",
        "a" * 40,
    )


def local_git(repo: Path, *args: str) -> str:
    """Run a local-only git command against a temporary fixture."""
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return completed.stdout.strip()


def make_mirror(manager: RemoteWorktreeManager) -> str:
    """Create the local mirror fixture and return its commit."""
    repo = manager.mirror_path
    repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    local_git(repo, "config", "user.name", "RSI Test")
    local_git(repo, "config", "user.email", "rsi@example.invalid")
    (repo / "source.txt").write_text("base\n", encoding="utf-8")
    local_git(repo, "add", "source.txt")
    local_git(repo, "commit", "-q", "-m", "base")
    return local_git(repo, "rev-parse", "HEAD")


def test_local_config_is_independent_and_targets_mirror(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)
    local = manager.local_config()
    assert local.get("framework.checkout") == str(manager.mirror_path)
    assert local.source == manager.cfg.source
    assert manager.cfg.get("framework.checkout") == "/srv/framework"
    local.data["framework"]["name"] = "changed"
    assert manager.cfg.get("framework.name") == "vllm-ascend"


def test_ssh_url_and_git_ssh_command_honor_user_port_and_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = FakeExecutor()
    executor.port = 2222
    executor.key = "/keys/id rsa"
    manager = make_manager(tmp_path, executor)
    seen: dict[str, Any] = {}

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen["argv"] = argv
        seen.update(kwargs)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(remote_module.subprocess, "run", fake_run)
    manager._run_local(["fetch", "origin"])
    assert manager._ssh_url() == "ssh://alice@ascend.example/srv/framework"
    assert seen["argv"] == ["git", "fetch", "origin"]
    ssh_command = seen["env"]["GIT_SSH_COMMAND"]
    assert "-p 2222" in ssh_command
    assert "-i '/keys/id rsa'" in ssh_command
    assert "BatchMode=yes" in ssh_command


def test_create_uses_exact_head_and_expected_remote_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = FakeExecutor()
    manager = make_manager(tmp_path, executor)
    commit = make_mirror(manager)
    executor.head = commit
    local_calls: list[list[str]] = []
    run_local = manager._run_local

    def fake_local(args: list[str]) -> str:
        local_calls.append(args)
        return run_local(args) if "move" in args else ""

    monkeypatch.setattr(manager, "_run_local", fake_local)
    created = manager.create(session_id="session-1", attempt_id="attempt-1")

    expected_path = manager.local_worktrees / "attempt-1"
    assert created == RemoteWorktree(expected_path, "/srv/rsi/worktrees/attempt-1", "rsi/session-1/attempt-1", commit)
    assert (expected_path / "source.txt").read_text(encoding="utf-8") == "base\n"
    assert local_git(expected_path, "rev-parse", "HEAD") == commit
    assert local_git(expected_path, "branch", "--show-current") == "rsi/session-1/attempt-1"
    assert executor.commands == [
        "git -C /srv/framework rev-parse HEAD",
        f"git -C /srv/framework worktree add -b rsi/session-1/attempt-1 /srv/rsi/worktrees/attempt-1 {commit}",
    ]
    assert local_calls == [
        ["-C", str(manager.mirror_path), "fetch", "--force", "origin"],
        ["-C", str(manager.mirror_path), "checkout", "--detach", commit],
        [
            "-C",
            str(manager.mirror_path),
            "worktree",
            "move",
            str(manager.local_worktrees / ".staging" / "worktrees" / "attempt-1"),
            str(expected_path),
        ],
    ]
    manager.remove(created)
    assert not expected_path.exists()
    assert executor.commands[-1] == (
        "git -C /srv/framework worktree remove --force /srv/rsi/worktrees/attempt-1"
    )


def test_first_create_clones_before_fetch_and_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = make_manager(tmp_path)
    local_calls: list[list[str]] = []
    monkeypatch.setattr(manager, "_run_local", lambda args: local_calls.append(args) or "")
    local_path = manager.local_worktrees / "attempt-1"

    def fake_create(cfg: Config, state: Any, *, attempt_id: str, work_dir: Path) -> Path:
        assert cfg.get("framework.checkout") == str(manager.mirror_path)
        assert state.session_id == "session-1"
        return work_dir / "worktrees" / attempt_id

    monkeypatch.setattr(remote_module, "create_worktree", fake_create)
    created = manager.create(session_id="session-1", attempt_id="attempt-1")
    assert created.local_path == local_path
    assert local_calls == [
        ["clone", "--no-checkout", "ssh://alice@ascend.example/srv/framework", str(manager.mirror_path)],
        ["-C", str(manager.mirror_path), "fetch", "--force", "origin"],
        ["-C", str(manager.mirror_path), "checkout", "--detach", "a" * 40],
        [
            "-C",
            str(manager.mirror_path),
            "worktree",
            "move",
            str(manager.local_worktrees / ".staging" / "worktrees" / "attempt-1"),
            str(local_path),
        ],
    ]


def test_remote_creation_failure_rolls_back_local_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = FakeExecutor()
    executor.run_results = [
        command_result(stdout="a" * 40),
        command_result(returncode=1, stderr="remote denied"),
    ]
    manager = make_manager(tmp_path, executor)
    monkeypatch.setattr(manager, "_sync_mirror", lambda commit: None)
    local_path = manager.local_worktrees / "attempt-1"
    monkeypatch.setattr(remote_module, "create_worktree", lambda *args, **kwargs: local_path)
    removed: list[Path] = []
    monkeypatch.setattr(remote_module, "remove_worktree", lambda cfg, path: removed.append(path))
    with pytest.raises(WorktreeError, match="remote denied"):
        manager.create(session_id="session-1", attempt_id="attempt-1")
    assert removed == [local_path]


@pytest.mark.parametrize("attempt_id", ["../escape", "nested/escape", "-option"])
def test_remote_worktree_path_rejects_unsafe_attempt_ids(tmp_path: Path, attempt_id: str) -> None:
    executor = FakeExecutor()
    manager = make_manager(tmp_path, executor)
    with pytest.raises(WorktreeError, match="attempt_id"):
        manager.create(session_id="session-1", attempt_id=attempt_id)
    assert executor.commands == []


def test_remote_root_and_checkout_must_be_safe_absolute_posix_paths(tmp_path: Path) -> None:
    with pytest.raises(WorktreeError, match="remote_root"):
        make_manager(tmp_path, FakeExecutor(remote_root=None))
    with pytest.raises(WorktreeError, match="remote_root"):
        make_manager(tmp_path, FakeExecutor(remote_root="relative/root"))
    with pytest.raises(WorktreeError, match="framework.checkout"):
        make_manager(tmp_path, checkout="relative/checkout")


def test_apply_forwards_check_then_apply_over_stdin(tmp_path: Path) -> None:
    executor = FakeExecutor()
    manager = make_manager(tmp_path, executor)
    worktree = make_worktree(manager)
    diff = "diff --git a/source.txt b/source.txt\n"
    manager.apply(worktree, diff)
    assert executor.stdin_calls == [
        (f"git -C {worktree.remote_path} apply --check -", diff),
        (f"git -C {worktree.remote_path} apply -", diff),
    ]


def test_apply_check_failure_does_not_run_mutating_apply(tmp_path: Path) -> None:
    executor = FakeExecutor()
    executor.stdin_results = [command_result(returncode=1, stderr="patch does not apply")]
    manager = make_manager(tmp_path, executor)
    with pytest.raises(WorktreeError, match="remote patch check failed.*patch does not apply"):
        manager.apply(make_worktree(manager), "diff")
    assert len(executor.stdin_calls) == 1


def test_apply_failure_and_executor_exception_are_wrapped(tmp_path: Path) -> None:
    executor = FakeExecutor()
    executor.stdin_results = [command_result(), command_result(returncode=1, stderr="write failed")]
    manager = make_manager(tmp_path, executor)
    with pytest.raises(WorktreeError, match="remote patch apply failed.*write failed"):
        manager.apply(make_worktree(manager), "diff")

    executor.stdin_results = [ExecError("ssh unavailable")]
    with pytest.raises(WorktreeError, match="ssh unavailable"):
        manager.apply(make_worktree(manager), "diff")


def test_apply_rejects_remote_path_outside_owned_directory(tmp_path: Path) -> None:
    executor = FakeExecutor()
    manager = make_manager(tmp_path, executor)
    worktree = make_worktree(manager)
    unsafe = RemoteWorktree(worktree.local_path, "/srv/other/worktree", worktree.branch, worktree.base_commit)
    with pytest.raises(WorktreeError, match="outside"):
        manager.apply(unsafe, "diff")
    assert executor.stdin_calls == []


def test_real_ssh_prefix_is_used_for_stdin_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = SshExecutor(
        "ascend.example",
        user="alice",
        port=2222,
        key="/keys/id",
        remote_root="/srv/rsi",
    )
    manager = make_manager(tmp_path, executor)
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(remote_module.subprocess, "run", fake_run)
    manager.apply(make_worktree(manager), "patch text")
    assert len(calls) == 2
    for argv, kwargs in calls:
        assert argv[:-1] == executor._ssh_prefix()
        assert argv[-1].startswith("bash -lc ")
        assert kwargs["input"] == "patch text"
        assert kwargs["text"] is True


def test_remove_cleans_remote_then_local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = FakeExecutor()
    manager = make_manager(tmp_path, executor)
    worktree = make_worktree(manager)
    removed: list[tuple[Config, Path]] = []
    monkeypatch.setattr(remote_module, "remove_worktree", lambda cfg, path: removed.append((cfg, path)))
    manager.remove(worktree)
    assert executor.commands == [
        f"git -C /srv/framework worktree remove --force {worktree.remote_path}"
    ]
    assert len(removed) == 1
    assert removed[0][0].get("framework.checkout") == str(manager.mirror_path)
    assert removed[0][1] == worktree.local_path.resolve()


def test_remove_attempts_both_sides_and_aggregates_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = FakeExecutor()
    executor.run_results = [command_result(returncode=1, stderr="remote busy")]
    manager = make_manager(tmp_path, executor)
    local_called: list[Path] = []

    def fail_local(cfg: Config, path: Path) -> None:
        local_called.append(path)
        raise WorktreeError("local busy")

    monkeypatch.setattr(remote_module, "remove_worktree", fail_local)
    with pytest.raises(WorktreeError) as caught:
        manager.remove(make_worktree(manager))
    message = str(caught.value)
    assert "remote cleanup failed" in message and "remote busy" in message
    assert "local cleanup failed" in message and "local busy" in message
    assert len(executor.commands) == 1 and len(local_called) == 1


def test_remove_rejects_local_path_outside_work_dir_but_still_cleans_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = FakeExecutor()
    manager = make_manager(tmp_path / "session", executor)
    worktree = make_worktree(manager)
    unsafe = RemoteWorktree(tmp_path / "outside", worktree.remote_path, worktree.branch, worktree.base_commit)
    local_called: list[Path] = []
    monkeypatch.setattr(remote_module, "remove_worktree", lambda cfg, path: local_called.append(path))
    with pytest.raises(WorktreeError, match="local cleanup failed"):
        manager.remove(unsafe)
    assert len(executor.commands) == 1
    assert local_called == []


def test_invalid_remote_head_and_local_git_failure_have_clear_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = FakeExecutor(head="not-a-commit\nextra")
    manager = make_manager(tmp_path, executor)
    with pytest.raises(WorktreeError, match="invalid commit"):
        manager.create(session_id="session-1", attempt_id="attempt-1")

    def fail_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, "", "clone failed")

    monkeypatch.setattr(remote_module.subprocess, "run", fail_run)
    with pytest.raises(WorktreeError, match="local git clone.*clone failed"):
        make_manager(tmp_path / "other")._run_local(["clone", "url", "dest"])
