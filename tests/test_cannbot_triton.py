"""Offline tests for CANNBot Triton artifact validation and synchronization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from rsi_ascend.cannbot_triton import TritonArtifacts, harvest_triton_artifacts, sync_triton_generated


def _write_summary(run_dir: Path, summary: dict[str, Any]) -> None:
    """Replace a run summary with deterministic JSON."""
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _make_run(tmp_path: Path, name: str = "op_example") -> tuple[Path, Path, dict[str, Any]]:
    """Create a complete multi-kernel run whose target was not reached."""
    run_dir = tmp_path / "triton_ascend_output" / name
    run_dir.mkdir(parents=True)
    generated = run_dir / "example_generated.py"
    generated.write_bytes(b"# generated\r\nVALUE = 42\r\n")
    (run_dir / "report.md").write_text("# CANNBot report\n", encoding="utf-8")
    summary: dict[str, Any] = {
        "success": True,
        "opt_iterations": 2,
        "target_reached": False,
        "perf_data": {
            "total_cases": 2,
            "passed_cases": 2,
            "failed_cases": 0,
            "per_shape_results": [{"passed": True}, {"passed": True}],
        },
    }
    _write_summary(run_dir, summary)
    return run_dir, generated, summary


def _write_launch(run_dir: Path, generated: Path, **overrides: Any) -> dict[str, Any]:
    """Write a passing single-launch contract with selected overrides."""
    launch: dict[str, Any] = {
        "verdict": "pass_final_shape",
        "delivery_status": "delivered",
        "final": {"sha256": hashlib.sha256(generated.read_bytes()).hexdigest()},
    }
    launch.update(overrides)
    output = run_dir / "output"
    output.mkdir(exist_ok=True)
    (output / "launch_path.json").write_text(json.dumps(launch), encoding="utf-8")
    return launch


def _worktree_with_target(tmp_path: Path) -> tuple[Path, Path]:
    """Create an existing destination kernel in a fake worktree."""
    worktree = tmp_path / "worktree"
    target = worktree / "vllm_ascend" / "ops" / "triton" / "example.py"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"# baseline\n")
    return worktree, target


def test_no_summary_returns_none(tmp_path: Path) -> None:
    assert harvest_triton_artifacts(tmp_path, require_single_launch=False) is None


def test_successful_multi_kernel_run_allows_target_not_reached(tmp_path: Path) -> None:
    _, generated, _ = _make_run(tmp_path)

    artifacts = harvest_triton_artifacts(tmp_path, require_single_launch=False)

    assert artifacts is not None
    assert artifacts.ok
    assert artifacts.problems == []
    assert artifacts.generated_file == generated.resolve()
    assert artifacts.summary["target_reached"] is False
    assert artifacts.launch_path is None


def test_zero_optimization_iterations_fails(tmp_path: Path) -> None:
    run_dir, _, summary = _make_run(tmp_path)
    summary["opt_iterations"] = 0
    _write_summary(run_dir, summary)

    artifacts = harvest_triton_artifacts(tmp_path, require_single_launch=False)

    assert artifacts is not None and not artifacts.ok
    assert any("opt_iterations" in problem for problem in artifacts.problems)


def test_passed_cases_mismatch_fails(tmp_path: Path) -> None:
    run_dir, _, summary = _make_run(tmp_path)
    summary["perf_data"]["passed_cases"] = 1
    summary["perf_data"]["failed_cases"] = 1
    _write_summary(run_dir, summary)

    artifacts = harvest_triton_artifacts(tmp_path, require_single_launch=False)

    assert artifacts is not None and not artifacts.ok
    assert any("passed_cases" in problem and "total_cases" in problem for problem in artifacts.problems)


def test_single_launch_pass_works(tmp_path: Path) -> None:
    run_dir, generated, _ = _make_run(tmp_path)
    _write_launch(run_dir, generated)

    artifacts = harvest_triton_artifacts(tmp_path, require_single_launch=True)

    assert artifacts is not None and artifacts.ok
    assert artifacts.launch_path is not None
    assert artifacts.launch_path["verdict"] == "pass_final_shape"


@pytest.mark.parametrize(
    ("overrides", "expected_problem"),
    [
        ({"verdict": "contract_conflict"}, "verdict"),
        ({"delivery_status": "not_delivered"}, "not_delivered"),
    ],
)
def test_single_launch_contract_failures(
    tmp_path: Path,
    overrides: dict[str, Any],
    expected_problem: str,
) -> None:
    run_dir, generated, _ = _make_run(tmp_path)
    _write_launch(run_dir, generated, **overrides)

    artifacts = harvest_triton_artifacts(tmp_path, require_single_launch=True)

    assert artifacts is not None and not artifacts.ok
    assert any(expected_problem in problem for problem in artifacts.problems)


def test_single_launch_final_sha_mismatch_fails(tmp_path: Path) -> None:
    run_dir, generated, _ = _make_run(tmp_path)
    _write_launch(run_dir, generated, final={"sha256": "0" * 64})

    artifacts = harvest_triton_artifacts(tmp_path, require_single_launch=True)

    assert artifacts is not None and not artifacts.ok
    assert any("SHA256" in problem for problem in artifacts.problems)


def test_sync_copies_exact_bytes_to_existing_target(tmp_path: Path) -> None:
    _, generated, _ = _make_run(tmp_path)
    artifacts = harvest_triton_artifacts(tmp_path, require_single_launch=False)
    assert artifacts is not None
    worktree, destination = _worktree_with_target(tmp_path)

    result = sync_triton_generated(artifacts, worktree, "vllm_ascend/ops/triton/example.py")

    assert result == "vllm_ascend/ops/triton/example.py"
    assert destination.read_bytes() == generated.read_bytes()
    assert destination.read_bytes() == b"# generated\r\nVALUE = 42\r\n"
    assert list(destination.parent.glob(f".{destination.name}.*.tmp")) == []


def test_sync_rejects_invalid_artifacts(tmp_path: Path) -> None:
    artifacts = TritonArtifacts(tmp_path, None, {}, None, ["bad run"], [])
    with pytest.raises(ValueError, match="invalid Triton artifacts"):
        sync_triton_generated(artifacts, tmp_path, "vllm_ascend/ops/triton/example.py")


@pytest.mark.parametrize("target_path", ["", "vllm_ascend/ops/triton/example.txt"])
def test_sync_rejects_missing_or_non_python_target(tmp_path: Path, target_path: str) -> None:
    _make_run(tmp_path)
    artifacts = harvest_triton_artifacts(tmp_path, require_single_launch=False)
    assert artifacts is not None
    worktree, _ = _worktree_with_target(tmp_path)

    with pytest.raises(ValueError):
        sync_triton_generated(artifacts, worktree, target_path)


@pytest.mark.parametrize(
    "target_path",
    [
        "/vllm_ascend/ops/triton/example.py",
        "../vllm_ascend/ops/triton/example.py",
        "vllm_ascend/ops/triton/../../example.py",
        "vllm_ascend/ops/other/example.py",
        "vllm_ascend\\ops\\triton\\example.py",
    ],
)
def test_sync_rejects_absolute_escaping_or_outside_target(tmp_path: Path, target_path: str) -> None:
    _make_run(tmp_path)
    artifacts = harvest_triton_artifacts(tmp_path, require_single_launch=False)
    assert artifacts is not None
    worktree, _ = _worktree_with_target(tmp_path)

    with pytest.raises(ValueError):
        sync_triton_generated(artifacts, worktree, target_path)


def test_sync_rejects_missing_destination(tmp_path: Path) -> None:
    _make_run(tmp_path)
    artifacts = harvest_triton_artifacts(tmp_path, require_single_launch=False)
    assert artifacts is not None
    worktree = tmp_path / "worktree"
    worktree.mkdir()

    with pytest.raises(ValueError, match="must already exist"):
        sync_triton_generated(artifacts, worktree, "vllm_ascend/ops/triton/missing.py")


def test_sync_rejects_invalid_generated_python_without_replacing(tmp_path: Path) -> None:
    _, generated, _ = _make_run(tmp_path)
    generated.write_text("def broken(:\n", encoding="utf-8")
    artifacts = harvest_triton_artifacts(tmp_path, require_single_launch=False)
    assert artifacts is not None and artifacts.ok
    worktree, destination = _worktree_with_target(tmp_path)
    baseline = destination.read_bytes()

    with pytest.raises(ValueError, match="not valid Python"):
        sync_triton_generated(artifacts, worktree, "vllm_ascend/ops/triton/example.py")
    assert destination.read_bytes() == baseline


def test_file_list_is_recursive_sorted_and_posix(tmp_path: Path) -> None:
    run_dir, generated, _ = _make_run(tmp_path)
    _write_launch(run_dir, generated)
    nested = run_dir / "session" / "phase6"
    nested.mkdir(parents=True)
    (nested / "session.jsonl").write_text("{}\n", encoding="utf-8")

    artifacts = harvest_triton_artifacts(tmp_path, require_single_launch=True)

    assert artifacts is not None and artifacts.ok
    assert artifacts.files == sorted(artifacts.files)
    assert "output/launch_path.json" in artifacts.files
    assert "session/phase6/session.jsonl" in artifacts.files
    assert all("\\" not in path for path in artifacts.files)


def test_multiple_generated_files_fail(tmp_path: Path) -> None:
    run_dir, _, _ = _make_run(tmp_path)
    (run_dir / "other_generated.py").write_text("VALUE = 1\n", encoding="utf-8")

    artifacts = harvest_triton_artifacts(tmp_path, require_single_launch=False)

    assert artifacts is not None and not artifacts.ok
    assert artifacts.generated_file is None
    assert any("multiple generated" in problem for problem in artifacts.problems)


def test_unsafe_code_path_fails(tmp_path: Path) -> None:
    run_dir, generated, summary = _make_run(tmp_path)
    outside = run_dir.parent / "outside.py"
    outside.write_bytes(generated.read_bytes())
    summary["code_path"] = "../outside.py"
    _write_summary(run_dir, summary)

    artifacts = harvest_triton_artifacts(tmp_path, require_single_launch=False)

    assert artifacts is not None and not artifacts.ok
    assert artifacts.generated_file is None
    assert any("unsafe generated code_path" in problem for problem in artifacts.problems)
