"""Offline tests for the full CANNBot triton-op-generator bridge."""

import hashlib
import json
from pathlib import Path

import pytest

from rsi_ascend.cannbot_triton_bridge import CannbotTritonBridge
from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult, join_command
from rsi_ascend.kernel_bridge import KernelTask


class FakeExecutor:
    def __init__(self, *, opt_iterations: int = 1, init_rc: int = 0, orchestrator_rc: int = 0, poll_rc: int = 0, mutate: bool = False, launch: bool = True) -> None:
        self.opt_iterations = opt_iterations
        self.init_rc = init_rc
        self.orchestrator_rc = orchestrator_rc
        self.poll_rc = poll_rc
        self.mutate = mutate
        self.launch = launch
        self.calls: list[dict] = []

    def run(self, command, *, cwd=None, env=None, timeout_s=None) -> CommandResult:
        rendered = join_command(command)
        self.calls.append({"command": command, "cwd": cwd, "env": env, "timeout_s": timeout_s})
        if "init.sh" in rendered:
            project = Path(command[4])
            config = project / ".cannbot/plugins/triton-op-generator/config.json"
            config.parent.mkdir(parents=True, exist_ok=True)
            config.write_text('{"target_speedup": 5, "single_launch_required": true}', encoding="utf-8")
            return CommandResult(rendered, self.init_rc, "installed" if self.init_rc == 0 else "", "init failed" if self.init_rc else "", 0.1)
        if "orchestrator.py" in rendered and "poll_workflow.py" not in rendered:
            if self.mutate:
                target = Path(cwd).parent.parent / "worktrees" / "unused"
            project = Path(cwd)
            run = project / "triton_ascend_output/op_example_20260101_0000"
            (run / "output").mkdir(parents=True, exist_ok=True)
            generated = "import triton\nimport triton.language as tl\n\n@triton.jit\ndef example_kernel():\n    pass\n"
            (run / "example_generated.py").write_text(generated, encoding="utf-8")
            (run / "report.md").write_text("# report\n", encoding="utf-8")
            summary = {
                "success": True,
                "opt_iterations": self.opt_iterations,
                "target_reached": False,
                "perf_data": {"total_cases": 2, "passed_cases": 2, "failed_cases": 0, "per_shape_results": []},
            }
            (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            if self.launch:
                (run / "output/launch_path.json").write_text(
                    json.dumps({"verdict": "pass_final_shape", "final": {"sha256": hashlib.sha256((run / "example_generated.py").read_bytes()).hexdigest()}}),
                    encoding="utf-8",
                )
            return CommandResult(rendered, self.orchestrator_rc, "workflow output", "orchestrator failed" if self.orchestrator_rc else "", 0.1)
        if "poll_workflow.py" in rendered:
            return CommandResult(rendered, self.poll_rc, "all pass" if self.poll_rc == 0 else "stuck", "", 0.1)
        raise AssertionError(f"unexpected command: {rendered}")


def make_root(tmp_path: Path) -> Path:
    root = tmp_path / "cannbot"
    init = root / "plugins-official/triton-op-generator/init.sh"
    init.parent.mkdir(parents=True, exist_ok=True)
    init.write_text("# installer\n", encoding="utf-8")
    scripts = root / "harness/workflow-orchestrator/scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "orchestrator.py").write_text("# orchestrator\n", encoding="utf-8")
    (scripts / "poll_workflow.py").write_text("# poll\n", encoding="utf-8")
    return root


def test_reconnect_polls_original_workflow_without_resubmitting(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    worktree, relative = make_worktree(tmp_path)
    executor = FakeExecutor()
    bridge = CannbotTritonBridge(make_cfg(tmp_path, root), executor)
    task = make_task(relative)
    workspace = tmp_path / "run/kernel/original"
    with monkeypatch.context() as patch:
        def interrupt(*args):
            raise KeyboardInterrupt
        patch.setattr(bridge, "_collect", interrupt)
        with pytest.raises(KeyboardInterrupt):
            bridge.run(task, workspace=workspace, worktree=worktree, timeout_s=100)
    calls = len(executor.calls)
    result = bridge.resume(task, workspace=workspace, worktree=worktree)
    assert result.ok and len(executor.calls) == calls + 1
    assert "poll_workflow.py" in join_command(executor.calls[-1]["command"])


def make_cfg(tmp_path: Path, root: Path, **override) -> Config:
    data = {
        "session": {"work_dir": str(tmp_path / "run"), "budget_minutes": 300},
        "model": {"path": "Qwen/Qwen3-8B"},
        "cannbot": {"root": str(root), "kernel_backend": "triton-op-generator", "provider": "opencode"},
    }
    data["cannbot"].update(override)
    return Config(data)


def make_worktree(tmp_path: Path) -> tuple[Path, str]:
    worktree = tmp_path / "worktree"
    relative = "vllm_ascend/ops/triton/example.py"
    target = worktree / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("# original NPU kernel\n", encoding="utf-8")
    return worktree, relative


def make_task(relative: str | None) -> KernelTask:
    return KernelTask("example", "triton-op-generator", "45%", "decode", [], "Ascend910B4", relative)


def test_full_plugin_install_run_validate_and_sync(tmp_path: Path):
    root = make_root(tmp_path)
    worktree, relative = make_worktree(tmp_path)
    executor = FakeExecutor()
    bridge = CannbotTritonBridge(make_cfg(tmp_path, root), executor)
    result = bridge.run(make_task(relative), workspace=tmp_path / "run/kernel/c1-001", worktree=worktree, timeout_s=7200)
    assert result.ok, result.error
    assert result.files == [relative]
    assert "import triton" in (worktree / relative).read_text(encoding="utf-8")
    assert result.report["full_workflow"] is True
    assert result.report["summary"]["target_reached"] is False
    assert any(name.endswith("summary.json") for name in result.artifacts)
    assert any(name.endswith("report.md") for name in result.artifacts)
    init_call = executor.calls[0]
    assert init_call["command"][2:4] == ["project", "opencode"]
    workflow = json.loads((tmp_path / "run/kernel/c1-001/workflow.yaml").read_text(encoding="utf-8"))
    prompt = workflow["nodes"][0]["goal"][0]
    assert "Phase 0 through Phase 7" in prompt and "Mode C" in prompt
    assert "single_launch_required=false" in prompt


def test_single_launch_gate_is_validated(tmp_path: Path):
    root = make_root(tmp_path)
    worktree, relative = make_worktree(tmp_path)
    executor = FakeExecutor()
    cfg = make_cfg(tmp_path, root, single_launch_required=True)
    result = CannbotTritonBridge(cfg, executor).run(make_task(relative), workspace=tmp_path / "run/kernel/ok", worktree=worktree, timeout_s=100)
    assert result.ok, result.error

    worktree2, relative2 = make_worktree(tmp_path / "second")
    bad = FakeExecutor(launch=False)
    result = CannbotTritonBridge(make_cfg(tmp_path / "second", root, single_launch_required=True), bad).run(
        make_task(relative2), workspace=tmp_path / "run/kernel/bad", worktree=worktree2, timeout_s=100
    )
    assert not result.ok and "launch" in (result.error or "").lower()
    assert (worktree2 / relative2).read_text(encoding="utf-8") == "# original NPU kernel\n"


def test_phase4_and_orchestrator_failures_do_not_integrate(tmp_path: Path):
    root = make_root(tmp_path)
    worktree, relative = make_worktree(tmp_path)
    result = CannbotTritonBridge(make_cfg(tmp_path, root), FakeExecutor(opt_iterations=0)).run(
        make_task(relative), workspace=tmp_path / "run/kernel/no-phase4", worktree=worktree, timeout_s=100
    )
    assert not result.ok and "opt_iterations" in (result.error or "")
    assert (worktree / relative).read_text(encoding="utf-8") == "# original NPU kernel\n"

    worktree2, relative2 = make_worktree(tmp_path / "failed")
    result = CannbotTritonBridge(make_cfg(tmp_path / "failed", root), FakeExecutor(orchestrator_rc=2)).run(
        make_task(relative2), workspace=tmp_path / "run/kernel/failed", worktree=worktree2, timeout_s=100
    )
    assert not result.ok and "orchestrator exited 2" in (result.error or "")
    assert (worktree2 / relative2).read_text(encoding="utf-8") == "# original NPU kernel\n"


def test_install_failure_and_missing_target_are_safe(tmp_path: Path):
    root = make_root(tmp_path)
    worktree, relative = make_worktree(tmp_path)
    result = CannbotTritonBridge(make_cfg(tmp_path, root), FakeExecutor(init_rc=1)).run(
        make_task(relative), workspace=tmp_path / "run/kernel/init-failed", worktree=worktree, timeout_s=100
    )
    assert not result.ok and "installation exited 1" in (result.error or "")
    result = CannbotTritonBridge(make_cfg(tmp_path, root), FakeExecutor()).run(
        make_task(None), workspace=tmp_path / "run/kernel/no-target", worktree=worktree, timeout_s=100
    )
    assert not result.ok and "target_path" in (result.error or "")


def test_source_mutation_is_rejected(tmp_path: Path):
    root = make_root(tmp_path)
    worktree, relative = make_worktree(tmp_path)

    class MutatingExecutor(FakeExecutor):
        def run(self, command, *, cwd=None, env=None, timeout_s=None):
            if "orchestrator.py" in join_command(command) and "poll_workflow.py" not in join_command(command):
                (worktree / relative).write_text("# mutated during plugin\n", encoding="utf-8")
            return super().run(command, cwd=cwd, env=env, timeout_s=timeout_s)

    result = CannbotTritonBridge(make_cfg(tmp_path, root), MutatingExecutor()).run(
        make_task(relative), workspace=tmp_path / "run/kernel/mutated", worktree=worktree, timeout_s=100
    )
    assert not result.ok and "changed during" in (result.error or "")


def test_full_plugin_config_validation_and_timeout(tmp_path: Path):
    root = make_root(tmp_path)
    cfg = make_cfg(tmp_path, root)
    assert cfg.validate() == []
    assert CannbotTritonBridge(cfg, FakeExecutor()).task_timeout_s(make_task("x"), 10) == 7200
    cfg.data["executor"]["kind"] = "ssh"
    cfg.data["executor"]["ssh"]["host"] = "example"
    assert any("requires executor.kind=local" in problem for problem in cfg.validate())
