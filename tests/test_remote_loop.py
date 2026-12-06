"""Coordinator-level integration tests for local analysis with remote execution."""

import json
import subprocess
from pathlib import Path

import pytest

import rsi_ascend.remote_operator as operator_module
import rsi_ascend.remote_worktree as worktree_module
from rsi_ascend.agents.mock import MockBackend
from rsi_ascend.config import Config
from rsi_ascend.loop import Coordinator
from rsi_ascend.remote_operator import OperatorRun, OperatorStep
from rsi_ascend.remote_worktree import RemoteWorktree
from rsi_ascend.state import KEEP, REVERT, STACK
from rsi_ascend.worktree import create_worktree, remove_worktree


class FakeExecutor:
    kind = "ssh"
    remote_root = "/work/rsi-exec"
    host = "ascend"
    user = None
    port = 22
    key = None

    def execution_dir(self, path: str) -> str:
        return f"/work/rsi-exec/{Path(path).name}"


class FakeWorktreeManager:
    """Create a real local worktree, but keep remote git operations as observations."""

    applied: list[tuple[str, str]] = []
    removed: list[str] = []

    def __init__(self, cfg: Config, executor, work_dir: Path) -> None:
        self.cfg = cfg
        self.work_dir = work_dir

    def local_config(self) -> Config:
        data = dict(self.cfg.data)
        data["framework"] = {**data.get("framework", {}), "checkout": str(self.work_dir / "source")}
        return Config(data)

    def create(self, *, session_id: str, attempt_id: str) -> RemoteWorktree:
        local = create_worktree(self.local_config(), type("S", (), {"session_id": session_id})(), attempt_id=attempt_id, work_dir=self.work_dir)
        return RemoteWorktree(local, f"/work/rsi-exec/worktrees/{attempt_id}", f"rsi/{session_id}/{attempt_id}", "deadbeef")

    def apply(self, worktree: RemoteWorktree, diff: str) -> None:
        self.applied.append((worktree.remote_path, diff))

    def remove(self, worktree: RemoteWorktree) -> None:
        self.removed.append(worktree.remote_path)
        remove_worktree(self.local_config(), worktree.local_path)


class FakePipeline:
    """Record pipeline calls without running remote commands."""

    ok = True
    ran: list[str] = []
    rolled_back: list[str] = []

    def __init__(self, cfg: Config, executor) -> None:
        pass

    def configured(self) -> bool:
        return True

    def run(self, *, worktree: str, attempt_id: str, local_workspace: Path) -> OperatorRun:
        self.ran.append(worktree)
        step = OperatorStep("install", "bash package.run", 0 if self.ok else 1, 0.1, "", "")
        return OperatorRun(
            ok=self.ok,
            install_root=f"/work/operator-env/{attempt_id}",
            activation_env={"ASCEND_CUSTOM_OPP_PATH": f"/work/operator-env/{attempt_id}"},
            package=f"{worktree}/build_out/custom_opp_test.run",
            steps=[step],
            artifacts=[],
            error=None if self.ok else "install failed",
        )

    def rollback(self, *, worktree: str, attempt_id: str, install_root: str | None):
        self.rolled_back.append(install_root or "")
        return None


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=rsi", "-c", "user.email=rsi@example.invalid", *args], check=True, capture_output=True)


def source_repo(root: Path) -> None:
    (root / "vllm_ascend/ops").mkdir(parents=True)
    (root / "vllm_ascend/ops/layer.py").write_text("def layer(x):\n    return x\n", encoding="utf-8")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")


def make_cfg(tmp_path: Path) -> Config:
    return Config({
        "session": {"name": "remote-loop", "work_dir": str(tmp_path / "run"), "budget_minutes": 60, "max_cycles": 1},
        "model": {"path": "Qwen/Qwen3-8B"},
        "framework": {"checkout": "/remote/vllm-ascend"},
        "hardware": {"type": "mock-910b"},
        "probe": {"kind": "mock"},
        "server": {"kind": "mock"},
        "bench": {"kind": "mock"},
        "profile": {"enabled": False},
        "objective": {"accuracy": {"enabled": True, "kind": "mock"}},
        "agent": {"backend": "mock", "turn_timeout_s": 5},
        "measurement": {"round_cost_estimate_s": 1, "launch_cost_estimate_s": 1},
        "executor": {"kind": "ssh", "ssh": {"host": "ascend", "remote_work_dir": "/work/rsi-exec"}},
        "cannbot": {"kernel_backend": "agent"},
        "kernel": {"apply_to_source_patch": True},  # exercise the remote pipeline in these focused tests
        "levers": {"source_patch": True, "kernel": False},
    })


def script() -> list:
    return [
        {"turn": json.dumps({"intents": [{"intent_type": "patch_source", "payload": {"name": "fuse", "instruction": "Fuse the layer.", "files_hint": ["vllm_ascend/ops/layer.py"]}}]})},
        {"task": {"text": "edited", "files": {"vllm_ascend/ops/layer.py": "def layer(x):\n    return x + 0\n"}, "done": {"status": "done"}}},
        {"turn": json.dumps({"intents": [{"intent_type": "finish", "payload": {"reason": "done"}}]})},
        {"turn": json.dumps({"intents": [{"intent_type": "finish", "payload": {"reason": "done"}}]})},
    ]


def test_local_patch_is_applied_to_remote_worktree_and_installed(tmp_path: Path, monkeypatch):
    source_repo(tmp_path / "run/source")
    FakeWorktreeManager.applied = []
    FakeWorktreeManager.removed = []
    FakePipeline.ran = []
    FakePipeline.rolled_back = []
    FakePipeline.ok = True
    monkeypatch.setattr(worktree_module, "RemoteWorktreeManager", FakeWorktreeManager)
    monkeypatch.setattr(operator_module, "RemoteOperatorPipeline", FakePipeline)
    coordinator = Coordinator(make_cfg(tmp_path), backend=MockBackend(script()), executor=FakeExecutor())
    state = coordinator.run()
    assert FakeWorktreeManager.applied and "return x + 0" in FakeWorktreeManager.applied[0][1]
    assert FakePipeline.ran == ["/work/rsi-exec/worktrees/c1-001"]
    assert all(a.status != "ERROR" for a in state.attempts)
    patch = next(a for a in state.attempts if a.name == "fuse")
    assert patch.status in (KEEP, REVERT, STACK)
    if patch.status in (KEEP, STACK):
        step = state.stack[-1]
        assert step.change["remote_worktree"] == "/work/rsi-exec/worktrees/c1-001"
        assert step.change["remote_env"]["ASCEND_CUSTOM_OPP_PATH"] == "/work/operator-env/c1-001"
    else:
        assert FakePipeline.rolled_back == ["/work/operator-env/c1-001"]
        assert FakeWorktreeManager.removed == ["/work/rsi-exec/worktrees/c1-001"]


def test_operator_pipeline_failure_never_reaches_service_keep(tmp_path: Path, monkeypatch):
    source_repo(tmp_path / "run/source")
    FakeWorktreeManager.applied = []
    FakeWorktreeManager.removed = []
    FakePipeline.ran = []
    FakePipeline.rolled_back = []
    FakePipeline.ok = False
    monkeypatch.setattr(worktree_module, "RemoteWorktreeManager", FakeWorktreeManager)
    monkeypatch.setattr(operator_module, "RemoteOperatorPipeline", FakePipeline)
    coordinator = Coordinator(make_cfg(tmp_path), backend=MockBackend(script()), executor=FakeExecutor())
    state = coordinator.run()
    patch = next(a for a in state.attempts if a.name == "fuse")
    assert patch.status == "ERROR"
    assert "remote operator pipeline failed" in patch.reason
    assert FakePipeline.rolled_back == ["/work/operator-env/c1-001"]
    assert FakeWorktreeManager.removed == ["/work/rsi-exec/worktrees/c1-001"]
    assert not state.stack
