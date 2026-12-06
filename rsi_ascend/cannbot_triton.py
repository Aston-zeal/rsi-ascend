"""Validate CANNBot Triton artifacts and install a generated NPU kernel."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any


_TARGET_PREFIX = PurePosixPath("vllm_ascend/ops/triton")


@dataclass
class TritonArtifacts:
    """Files and validation results for one CANNBot run."""

    run_dir: Path
    generated_file: Path | None
    summary: dict[str, Any]
    launch_path: dict[str, Any] | None
    problems: list[str]
    files: list[str]

    @property
    def ok(self) -> bool:
        """Whether all required artifacts passed validation."""
        return not self.problems and self.generated_file is not None


def _json_object(path: Path, label: str, problems: list[str]) -> dict[str, Any] | None:
    """Read a JSON object, recording rather than raising artifact errors."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        problems.append(f"{label} cannot be read as JSON: {exc}")
        return None
    if not isinstance(value, dict):
        problems.append(f"{label} must contain a JSON object")
        return None
    return value


def _safe_generated_path(run_dir: Path, value: str, problems: list[str]) -> Path | None:
    """Resolve a generated file without allowing traversal outside its run."""
    try:
        supplied = Path(value)
        candidate = supplied if supplied.is_absolute() else run_dir / supplied
        resolved_run = run_dir.resolve()
        resolved = candidate.resolve()
        resolved.relative_to(resolved_run)
    except (OSError, RuntimeError, ValueError):
        problems.append(f"unsafe generated code_path outside run directory: {value}")
        return None
    if not resolved.is_file():
        problems.append(f"generated source named by code_path is missing or not a file: {value}")
        return None
    return resolved


def _find_generated(run_dir: Path, summary: dict[str, Any], problems: list[str]) -> Path | None:
    """Select the explicit generated source or one unambiguous top-level file."""
    code_path = summary.get("code_path")
    if isinstance(code_path, str) and code_path:
        return _safe_generated_path(run_dir, code_path, problems)
    if code_path is not None and not isinstance(code_path, str):
        problems.append("summary.code_path must be a path string")
        return None

    candidates = sorted(
        path
        for path in run_dir.glob("*_generated.py")
        if not path.name.endswith("_fallback.py") and path.is_file()
    )
    if not candidates:
        problems.append("missing generated source: expected exactly one top-level *_generated.py file")
        return None
    if len(candidates) != 1:
        names = ", ".join(path.name for path in candidates)
        problems.append(f"multiple generated source files found: {names}")
        return None
    return _safe_generated_path(run_dir, candidates[0].name, problems)


def _is_count(value: Any) -> bool:
    """Return whether a JSON value is a nonnegative integer case count."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_summary(summary: dict[str, Any], problems: list[str]) -> None:
    """Validate the machine-readable success and correctness counters."""
    if summary.get("success") is not True:
        problems.append("summary.success is not true")

    iterations = summary.get("opt_iterations")
    if (
        not isinstance(iterations, (int, float))
        or isinstance(iterations, bool)
        or not iterations >= 1
    ):
        problems.append("summary.opt_iterations must be a number greater than or equal to 1")

    perf = summary.get("perf_data")
    if not isinstance(perf, dict):
        problems.append("summary.perf_data is missing or is not an object")
        return
    total = perf.get("total_cases")
    passed = perf.get("passed_cases")
    failed = perf.get("failed_cases")
    if not _is_count(total) or total <= 0:
        problems.append("perf_data.total_cases must be a positive integer")
    if not _is_count(passed):
        problems.append("perf_data.passed_cases must be a nonnegative integer")
    if not _is_count(failed):
        problems.append("perf_data.failed_cases must be a nonnegative integer")
    if _is_count(total) and _is_count(passed) and passed != total:
        problems.append(f"passed_cases ({passed}) does not equal total_cases ({total})")
    if _is_count(total) and _is_count(passed) and _is_count(failed) and passed + failed != total:
        problems.append("case counts are inconsistent: passed_cases + failed_cases must equal total_cases")
    if "per_shape_results" not in perf:
        problems.append("perf_data.per_shape_results is missing")


def _validate_launch_path(
    run_dir: Path,
    generated_file: Path | None,
    problems: list[str],
) -> dict[str, Any] | None:
    """Validate the additional delivery contract for single-launch runs."""
    path = run_dir / "output" / "launch_path.json"
    if not path.is_file():
        problems.append("missing single-launch artifact output/launch_path.json")
        return None
    launch_path = _json_object(path, "output/launch_path.json", problems)
    if launch_path is None:
        return None
    if launch_path.get("verdict") != "pass_final_shape":
        problems.append(f"single-launch verdict is not pass_final_shape: {launch_path.get('verdict')!r}")
    if launch_path.get("delivery_status") == "not_delivered":
        problems.append("single-launch delivery_status is not_delivered")

    final = launch_path.get("final")
    if isinstance(final, dict) and "sha256" in final and generated_file is not None:
        expected = final.get("sha256")
        try:
            actual = hashlib.sha256(generated_file.read_bytes()).hexdigest()
        except OSError as exc:
            problems.append(f"generated source cannot be read for SHA256 validation: {exc}")
        else:
            if not isinstance(expected, str) or expected.lower() != actual:
                problems.append("launch_path.final.sha256 does not match the generated file SHA256")
    return launch_path


def harvest_triton_artifacts(workspace: Path, *, require_single_launch: bool) -> TritonArtifacts | None:
    """Harvest the newest CANNBot summary and validate its on-disk artifacts."""
    output_root = workspace / "triton_ascend_output"
    summaries = [path for path in output_root.rglob("summary.json") if path.is_file()]
    if not summaries:
        return None
    summary_path = max(summaries, key=lambda path: (path.stat().st_mtime_ns, path.as_posix()))
    run_dir = summary_path.parent

    problems: list[str] = []
    summary = _json_object(summary_path, "summary.json", problems) or {}
    files = sorted(
        path.relative_to(run_dir).as_posix()
        for path in run_dir.rglob("*")
        if path.is_file()
    )
    generated_file = _find_generated(run_dir, summary, problems)
    if not (run_dir / "report.md").is_file():
        problems.append("missing report.md")
    _validate_summary(summary, problems)
    launch_path = None
    if require_single_launch:
        launch_path = _validate_launch_path(run_dir, generated_file, problems)
    return TritonArtifacts(run_dir, generated_file, summary, launch_path, problems, files)


def _normalized_target(target_path: str) -> str:
    """Validate and normalize a relative POSIX destination path."""
    if not isinstance(target_path, str) or not target_path:
        raise ValueError("target_path must be a nonempty relative POSIX path")
    if "\\" in target_path:
        raise ValueError("target_path must use POSIX separators")
    pure = PurePosixPath(target_path)
    if pure.is_absolute():
        raise ValueError("target_path must be relative")
    if ".." in target_path.split("/"):
        raise ValueError("target_path must not contain '..'")
    prefix_parts = _TARGET_PREFIX.parts
    if len(pure.parts) <= len(prefix_parts) or pure.parts[: len(prefix_parts)] != prefix_parts:
        raise ValueError("target_path must be below vllm_ascend/ops/triton/")
    if not target_path.endswith(".py"):
        raise ValueError("target_path must end in .py")
    return pure.as_posix()


def sync_triton_generated(artifacts: TritonArtifacts, worktree: Path, target_path: str) -> str:
    """Atomically replace an existing worktree kernel with validated source bytes."""
    if not artifacts.ok:
        raise ValueError("cannot synchronize invalid Triton artifacts: " + "; ".join(artifacts.problems))
    generated_file = artifacts.generated_file
    if generated_file is None:  # Narrowing for type checkers; artifacts.ok already checks this.
        raise ValueError("cannot synchronize artifacts without a generated source file")
    normalized = _normalized_target(target_path)
    pure = PurePosixPath(normalized)
    try:
        root = worktree.resolve()
        if not root.is_dir():
            raise ValueError("worktree is not an existing directory")
        destination = root.joinpath(*pure.parts).resolve()
        try:
            destination.relative_to(root)
        except ValueError as exc:
            raise ValueError("resolved destination escapes the worktree") from exc
    except OSError as exc:
        raise ValueError(f"cannot resolve worktree destination: {exc}") from exc
    if not destination.is_file():
        raise ValueError(f"destination must already exist: {normalized}")

    try:
        source = generated_file.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read generated source: {exc}") from exc
    try:
        ast.parse(source, filename=str(generated_file))
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"generated source is not valid Python: {exc}") from exc

    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(source)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return normalized
