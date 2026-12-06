"""Offline tests for the remote operator pipeline using a scripted SSH executor."""

from __future__ import annotations

import json
import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult, ExecError, SshExecutor, join_command
from rsi_ascend.remote_operator import OperatorRun, OperatorStep, RemoteOperatorPipeline

WORKTREE = "/work/rsi/worktrees/attempt one"
ATTEMPT_ID = "c1-001"


class FakeExecutor(SshExecutor):
    """Return queued CommandResults without starting processes or using a network."""

    def __init__(
        self,
        outcomes: Sequence[CommandResult | ExecError] = (),
        *,
        remote_root: str | None = "/work/rsi",
    ) -> None:
        super().__init__("fake-ascend", remote_root=remote_root)
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def run(
        self,
        command: list[str] | str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> CommandResult:
        self.calls.append({"command": command, "cwd": cwd, "env": env, "timeout_s": timeout_s})
        outcome = self.outcomes.pop(0) if self.outcomes else None
        if isinstance(outcome, ExecError):
            raise outcome
        if outcome is not None:
            return outcome
        return CommandResult(join_command(command), 0, "", "", 0.25)


def command_result(
    command: str,
    *,
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
    duration_s: float = 1.5,
) -> CommandResult:
    return CommandResult(command, returncode, stdout, stderr, duration_s)


def make_pipeline(executor: FakeExecutor, **kernel: Any) -> RemoteOperatorPipeline:
    return RemoteOperatorPipeline(Config({"kernel": kernel}), executor)


def run_pipeline(
    executor: FakeExecutor,
    tmp_path: Path,
    **kernel: Any,
) -> OperatorRun:
    return make_pipeline(executor, **kernel).run(
        worktree=WORKTREE,
        attempt_id=ATTEMPT_ID,
        local_workspace=tmp_path,
    )


def test_configured_reflects_only_explicit_pipeline_commands() -> None:
    executor = FakeExecutor()
    assert not make_pipeline(executor, package_glob="*.run").configured()
    for name in (
        "build_command",
        "correctness_command",
        "benchmark_command",
        "package_command",
        "install_command",
    ):
        assert make_pipeline(executor, **{name: "echo configured"}).configured()


def test_full_order_default_run_install_activation_and_report(tmp_path: Path) -> None:
    old_package = f"{WORKTREE}/build_out/old.run"
    new_package = f"{WORKTREE}/build_out/new package.run"
    executor = FakeExecutor(
        [
            command_result("build"),
            command_result("package"),
            command_result(
                "find",
                stdout=f"100.0 {old_package}\n200.5 {new_package}\n",
            ),
            command_result("install"),
            command_result("correctness"),
            command_result("benchmark"),
        ]
    )
    result = run_pipeline(
        executor,
        tmp_path,
        build_command="make build",
        package_command="make package",
        package_glob="build_out/*.run",
        correctness_command="make test",
        benchmark_command="make benchmark",
        step_timeout_s=12,
    )

    assert result.ok and result.error is None
    assert [step.name for step in result.steps] == [
        "build",
        "package",
        "package-discovery",
        "install",
        "correctness",
        "benchmark",
    ]
    assert [call["command"] for call in executor.calls[:2]] == ["make build", "make package"]
    discovery = executor.calls[2]["command"]
    assert discovery.startswith("set -o pipefail; find ")
    assert shlex.quote(WORKTREE) in discovery
    assert shlex.quote("*/build_out/*.run") in discovery
    assert "-printf '%T@ %p\\n' | sort -nr | head -n 1" in discovery
    install_root = f"/work/rsi/operator-env/{ATTEMPT_ID}"
    assert result.package == new_package
    assert result.install_root == install_root
    assert executor.calls[3]["command"] == (
        f"bash {shlex.quote(new_package)} --install-path={shlex.quote(install_root)}"
    )
    assert result.activation_env == {"ASCEND_CUSTOM_OPP_PATH": install_root}
    assert all(call["cwd"] == WORKTREE for call in executor.calls)
    assert all(call["timeout_s"] == 12.0 for call in executor.calls)

    report = tmp_path / "operator-run.json"
    assert result.artifacts == [str(report)]
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["package"] == new_package
    assert payload["install_root"] == install_root
    assert payload["error"] is None
    assert [step["name"] for step in payload["steps"]] == [step.name for step in result.steps]


def test_custom_install_without_package_and_string_activation_env(tmp_path: Path) -> None:
    executor = FakeExecutor()
    result = run_pipeline(
        executor,
        tmp_path,
        install_command="custom-install --source {worktree} --root {install_root}",
        install_root="/work/rsi/envs/custom",
        correctness_command="check-correctness",
        activation_env={"ENABLED": True, "LEVEL": 3},
    )

    assert result.ok
    assert result.package is None
    assert [step.name for step in result.steps] == ["install", "correctness"]
    assert executor.calls[0]["command"] == (
        f"custom-install --source {shlex.quote(WORKTREE)} "
        "--root /work/rsi/envs/custom"
    )
    assert result.activation_env == {"ENABLED": "1", "LEVEL": "3"}


def test_custom_install_with_package_placeholder(tmp_path: Path) -> None:
    package = f"{WORKTREE}/operator.run"
    executor = FakeExecutor([command_result("find", stdout=f"10 {package}\n")])
    result = run_pipeline(
        executor,
        tmp_path,
        package_glob="*.run",
        install_command="installer --package {package} --dest {install_root} --source {worktree}",
    )

    assert result.ok
    assert executor.calls[1]["command"] == (
        f"installer --package {shlex.quote(package)} "
        f"--dest /work/rsi/operator-env/{ATTEMPT_ID} --source {shlex.quote(WORKTREE)}"
    )


def test_build_failure_stops_before_unrun_commands(tmp_path: Path) -> None:
    executor = FakeExecutor([command_result("build", returncode=2, stderr="compile failed")])
    result = run_pipeline(
        executor,
        tmp_path,
        build_command="make build",
        correctness_command="make test",
        benchmark_command="make benchmark",
    )

    assert not result.ok
    assert [step.name for step in result.steps] == ["build"]
    assert result.steps[0].returncode == 2
    assert "compile failed" in (result.error or "")
    assert len(executor.calls) == 1
    assert json.loads((tmp_path / "operator-run.json").read_text(encoding="utf-8"))["ok"] is False


def test_correctness_failure_does_not_run_benchmark(tmp_path: Path) -> None:
    executor = FakeExecutor(
        [command_result("build"), command_result("correctness", returncode=9, stderr="wrong result")]
    )
    result = run_pipeline(
        executor,
        tmp_path,
        build_command="build",
        correctness_command="correctness",
        benchmark_command="benchmark",
    )

    assert not result.ok
    assert [step.name for step in result.steps] == ["build", "correctness"]
    assert len(executor.calls) == 2
    assert "return code 9" in (result.error or "")


def test_install_failure_stops_and_retains_root_for_rollback(tmp_path: Path) -> None:
    package = f"{WORKTREE}/operator.run"
    executor = FakeExecutor(
        [
            command_result("find", stdout=f"10 {package}\n"),
            command_result("install", returncode=4, stderr="installer failed"),
        ]
    )
    result = run_pipeline(
        executor,
        tmp_path,
        package_glob="*.run",
        correctness_command="correctness",
    )

    assert not result.ok
    assert [step.name for step in result.steps] == ["package-discovery", "install"]
    assert result.install_root == f"/work/rsi/operator-env/{ATTEMPT_ID}"
    assert result.activation_env == {}
    assert len(executor.calls) == 2
    assert "installer failed" in (result.error or "")


def test_missing_package_is_an_error_and_skips_install(tmp_path: Path) -> None:
    executor = FakeExecutor([command_result("find", stdout="\n")])
    result = run_pipeline(
        executor,
        tmp_path,
        package_glob="*.run",
        correctness_command="correctness",
    )

    assert not result.ok
    assert result.package is None
    assert result.install_root is None
    assert "no file" in (result.error or "")
    assert [step.name for step in result.steps] == ["package-discovery"]
    assert len(executor.calls) == 1


def test_package_placeholder_without_discovery_is_a_configuration_error(tmp_path: Path) -> None:
    executor = FakeExecutor()
    result = run_pipeline(executor, tmp_path, install_command="install {package}")

    assert not result.ok
    assert "package_glob" in (result.error or "")
    assert executor.calls == []


@pytest.mark.parametrize(
    "install_root",
    ["/", "/usr", "/etc", "/outside/root", "/work/rsi-other/escape", "relative/path"],
)
def test_non_global_install_rejects_unsafe_roots_before_any_command(
    tmp_path: Path,
    install_root: str,
) -> None:
    executor = FakeExecutor()
    result = run_pipeline(
        executor,
        tmp_path,
        build_command="must-not-run",
        install_command="install --root {install_root}",
        install_root=install_root,
    )

    assert not result.ok
    assert "configuration error" in (result.error or "")
    assert executor.calls == []
    assert json.loads((tmp_path / "operator-run.json").read_text(encoding="utf-8"))["error"]


def test_global_install_requires_uninstall_before_running_anything(tmp_path: Path) -> None:
    executor = FakeExecutor()
    result = run_pipeline(
        executor,
        tmp_path,
        build_command="must-not-run",
        allow_global_install=True,
    )

    assert not result.ok
    assert "uninstall_command" in (result.error or "")
    assert executor.calls == []


def test_global_install_uses_explicit_uninstall_for_rollback(tmp_path: Path) -> None:
    executor = FakeExecutor()
    pipeline = make_pipeline(
        executor,
        install_command="install --root {install_root}",
        install_root="/opt/operator",
        allow_global_install=True,
        uninstall_command="uninstall --root {install_root} --source {worktree}",
    )
    result = pipeline.run(worktree=WORKTREE, attempt_id=ATTEMPT_ID, local_workspace=tmp_path)
    assert result.ok and result.install_root == "/opt/operator"

    rollback = pipeline.rollback(worktree=WORKTREE, attempt_id=ATTEMPT_ID, install_root=result.install_root)

    assert rollback is not None and rollback.returncode == 0
    assert rollback.command == f"uninstall --root /opt/operator --source {shlex.quote(WORKTREE)}"
    assert not any("rm -rf" in str(call["command"]) for call in executor.calls)


def test_uninstall_template_reuses_discovered_package(tmp_path: Path) -> None:
    package = f"{WORKTREE}/operator package.run"
    executor = FakeExecutor([command_result("find", stdout=f"10 {package}\n")])
    pipeline = make_pipeline(
        executor,
        package_glob="*.run",
        uninstall_command="uninstall {package} {install_root} {worktree}",
    )
    result = pipeline.run(worktree=WORKTREE, attempt_id=ATTEMPT_ID, local_workspace=tmp_path)
    assert result.ok

    rollback = pipeline.rollback(worktree=WORKTREE, attempt_id=ATTEMPT_ID, install_root=result.install_root)

    assert rollback is not None and rollback.returncode == 0
    assert rollback.command == (
        f"uninstall {shlex.quote(package)} {shlex.quote(result.install_root or '')} "
        f"{shlex.quote(WORKTREE)}"
    )


def test_rollback_without_install_is_a_noop() -> None:
    executor = FakeExecutor()
    pipeline = make_pipeline(executor)
    assert pipeline.rollback(worktree=WORKTREE, attempt_id=ATTEMPT_ID, install_root=None) is None
    assert executor.calls == []


def test_default_rollback_verifies_realpath_before_remove() -> None:
    resolved = f"/work/rsi/operator-env/{ATTEMPT_ID}"
    executor = FakeExecutor(
        [command_result("realpath", stdout=f"{resolved}\n"), command_result("rm")]
    )
    rollback = make_pipeline(executor).rollback(
        worktree=WORKTREE,
        attempt_id=ATTEMPT_ID,
        install_root=f"/work/rsi/operator-env/./{ATTEMPT_ID}",
    )

    assert rollback is not None and rollback.returncode == 0
    assert executor.calls[0]["command"] == f"realpath -m -- {shlex.quote(resolved)}"
    assert executor.calls[1]["command"] == f"rm -rf -- {shlex.quote(resolved)}"
    assert rollback.name == "rollback"


def test_rollback_rejects_unsafe_requested_path_without_remote_commands() -> None:
    executor = FakeExecutor()
    rollback = make_pipeline(executor).rollback(
        worktree=WORKTREE,
        attempt_id=ATTEMPT_ID,
        install_root="/etc",
    )

    assert rollback is not None and rollback.returncode != 0
    assert "refused" in rollback.stderr_tail
    assert executor.calls == []


def test_rollback_rejects_realpath_escape_and_never_removes() -> None:
    executor = FakeExecutor([command_result("realpath", stdout="/etc\n")])
    rollback = make_pipeline(executor).rollback(
        worktree=WORKTREE,
        attempt_id=ATTEMPT_ID,
        install_root=f"/work/rsi/operator-env/{ATTEMPT_ID}",
    )

    assert rollback is not None and rollback.returncode != 0
    assert "resolved path is unsafe" in rollback.stderr_tail
    assert len(executor.calls) == 1
    assert "realpath" in str(executor.calls[0]["command"])


def test_rollback_realpath_failure_is_visible() -> None:
    executor = FakeExecutor([command_result("realpath", returncode=7, stderr="realpath unavailable")])
    rollback = make_pipeline(executor).rollback(
        worktree=WORKTREE,
        attempt_id=ATTEMPT_ID,
        install_root=f"/work/rsi/operator-env/{ATTEMPT_ID}",
    )

    assert rollback is not None
    assert rollback.name == "rollback-verify"
    assert rollback.returncode == 7
    assert "realpath unavailable" in rollback.stderr_tail
    assert len(executor.calls) == 1


def test_executor_error_becomes_failing_step_and_report(tmp_path: Path) -> None:
    executor = FakeExecutor([ExecError("ssh unavailable")])
    result = run_pipeline(executor, tmp_path, build_command="build", correctness_command="test")

    assert not result.ok
    assert len(result.steps) == 1
    step: OperatorStep = result.steps[0]
    assert step.returncode == 127
    assert "ssh unavailable" in step.stderr_tail
    assert len(executor.calls) == 1
    assert "ssh unavailable" in json.loads((tmp_path / "operator-run.json").read_text(encoding="utf-8"))["error"]


def test_unconfigured_run_writes_an_empty_successful_report(tmp_path: Path) -> None:
    executor = FakeExecutor()
    result = run_pipeline(executor, tmp_path)

    assert result.ok
    assert result.steps == []
    assert result.install_root is None and result.package is None
    assert result.activation_env == {}
    assert executor.calls == []
    assert (tmp_path / "operator-run.json").is_file()
