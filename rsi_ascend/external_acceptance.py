"""Read-only adapter for RSIBench-Infra task contracts and verifier rewards.

RSIBench-Infra (https://github.com/GenSI-THUAIR/RSIBench-Infra) keeps each task
contract in ``tasks/<task>/task.yaml`` and writes Harbor verifier output as
``reward.json``. This module reads a local clone and judges retained verifier
output. It never builds images, runs Harbor, downloads inputs or edits a task,
and a judgment here never becomes a session KEEP: the coordinator's own
measurement still decides that.

The judgment follows the suite's documented evaluation rules:

* ``task.yaml`` is authoritative for the task identity, hardware declaration
  and calibrated performance baseline;
* ``performance_score`` is measured throughput over the selected baseline,
  while ``reward`` applies the correctness and compliance gates on top of it;
* a failed gate can leave a positive ``performance_score`` while ``reward`` and
  ``sol_score`` are zero;
* a missing or unconfigured compliance judgment is not a pass;
* an undefined ``sol_score`` (``null`` or ``sol_score_valid`` zero) is not a
  valid numeric score.

Reading ``task.yaml`` needs PyYAML through ``util.load_structured``; a clone
without it fails with that loader's message instead of mis-parsing the file.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .util import load_structured

SUITE = "rsibench-infra"
TASKS_DIR = "tasks"
TASK_FILE = "task.yaml"
REWARD_FILE = "reward.json"
_TASK_ID = re.compile(r"(?:[A-Za-z0-9][A-Za-z0-9_.-]*/)?[A-Za-z0-9][A-Za-z0-9_.-]*")


@dataclass(frozen=True)
class RsiTask:
    """One RSIBench-Infra task contract resolved against a local clone."""

    suite_root: Path
    directory_name: str
    task_id: str
    description: str
    schema_version: str | None
    gpus: int
    gpu_types: tuple[str, ...]
    image: str | None
    baseline_throughput: float | None
    baseline_unit: str | None
    higher_is_better: bool

    @property
    def package_root(self) -> Path:
        return self.suite_root / TASKS_DIR / self.directory_name

    def describe(self) -> dict:
        return {
            "suite": SUITE,
            "task": self.task_id,
            "directory": self.directory_name,
            "package_root": str(self.package_root),
            "description": self.description,
            "schema_version": self.schema_version,
            "gpus": self.gpus,
            "gpu_types": list(self.gpu_types),
            "image": self.image,
            "baseline_throughput": self.baseline_throughput,
            "baseline_unit": self.baseline_unit,
            "higher_is_better": self.higher_is_better,
        }


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _positive(value: object) -> float | None:
    number = _finite(value)
    return number if number is not None and number > 0 else None


def _mapping(value: object, name: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _task_from_document(root: Path, directory: Path, document: Mapping) -> RsiTask:
    task = _mapping(document.get("task"), "task.yaml task")
    name = task.get("name")
    if not isinstance(name, str) or not _TASK_ID.fullmatch(name):
        raise ValueError(f"Invalid RSIBench task name in {directory}: {name!r}")
    description = task.get("description")
    if description is not None and not isinstance(description, str):
        raise ValueError(f"Invalid task description in {directory}")

    environment = document.get("environment")
    environment = environment if isinstance(environment, Mapping) else {}
    verifier = document.get("verifier")
    verifier = verifier if isinstance(verifier, Mapping) else {}
    verifier_environment = verifier.get("environment")
    verifier_environment = (
        verifier_environment if isinstance(verifier_environment, Mapping) else {}
    )
    gpus = environment.get("gpus", verifier_environment.get("gpus", 0))
    if type(gpus) is not int or gpus < 0:
        raise ValueError(f"Task {name} has an invalid gpus declaration: {gpus!r}")
    gpu_types_raw = environment.get("gpu_types", verifier_environment.get("gpu_types", ()))
    if not isinstance(gpu_types_raw, (list, tuple)) or any(
        not isinstance(item, str) or not item.strip() for item in gpu_types_raw
    ):
        raise ValueError(f"Task {name} has an invalid gpu_types declaration")
    image = environment.get("image_name")
    if image is not None and not isinstance(image, str):
        raise ValueError(f"Task {name} has an invalid image_name")

    scoring = verifier.get("scoring")
    scoring = scoring if isinstance(scoring, Mapping) else {}
    baseline = scoring.get("performance_baseline")
    baseline_throughput = baseline_unit = None
    higher_is_better = True
    if baseline is not None:
        baseline = _mapping(baseline, f"task {name} performance_baseline")
        baseline_throughput = _positive(baseline.get("output_throughput"))
        if baseline_throughput is None:
            raise ValueError(f"Task {name} performance_baseline has no positive throughput")
        baseline_unit = baseline.get("unit")
        if baseline_unit is not None and not isinstance(baseline_unit, str):
            raise ValueError(f"Task {name} performance_baseline has an invalid unit")
        if "higher_is_better" in baseline:
            higher_is_better = baseline["higher_is_better"]
            if type(higher_is_better) is not bool:
                raise ValueError(f"Task {name} higher_is_better must be a boolean")

    schema_version = document.get("schema_version")
    if schema_version is not None:
        schema_version = str(schema_version)
    return RsiTask(
        suite_root=root,
        directory_name=directory.name,
        task_id=name,
        description=description or "",
        schema_version=schema_version,
        gpus=gpus,
        gpu_types=tuple(gpu_types_raw),
        image=image,
        baseline_throughput=baseline_throughput,
        baseline_unit=baseline_unit,
        higher_is_better=higher_is_better,
    )


def _check_suite_root(root: Path) -> Path:
    root = Path(root)
    tasks = root / TASKS_DIR
    if not tasks.is_dir():
        raise ValueError(f"Not an RSIBench-Infra clone (missing {TASKS_DIR}/): {root}")
    return root.resolve()


def list_tasks(root: Path) -> list[RsiTask]:
    """List every task contract under ``<root>/tasks`` without running anything."""
    suite_root = _check_suite_root(root)
    tasks_dir = suite_root / TASKS_DIR
    result = []
    for directory in sorted(tasks_dir.iterdir(), key=lambda path: path.name):
        contract = directory / TASK_FILE
        if not directory.is_dir() or not contract.is_file():
            continue
        if directory.is_symlink() or contract.is_symlink():
            raise ValueError(f"Task directory cannot be a symbolic link: {directory}")
        if suite_root not in directory.resolve().parents:
            raise ValueError(f"Task directory escapes the suite root: {directory}")
        result.append(_task_from_document(suite_root, directory, load_structured(contract)))
    return result


def get_task(root: Path, task_id: str) -> RsiTask:
    """Resolve a task by ``rsibench/<dir>`` or its directory name."""
    if not isinstance(task_id, str) or not _TASK_ID.fullmatch(task_id):
        raise ValueError(f"Invalid RSIBench task ID: {task_id!r}")
    short_name = task_id.split("/", 1)[-1]
    for task in list_tasks(root):
        if task.task_id == task_id or task.directory_name == short_name:
            return task
    raise ValueError(f"Unknown RSIBench task: {task_id}")


def _reward_file(path: Path) -> Path:
    path = Path(path)
    if path.is_file():
        return path
    if not path.is_dir():
        raise ValueError(f"RSIBench verifier result does not exist: {path}")
    direct = path / REWARD_FILE
    if direct.is_file():
        return direct
    matches = sorted(candidate for candidate in path.rglob(REWARD_FILE) if candidate.is_file())
    if not matches:
        raise ValueError(f"No {REWARD_FILE} under RSIBench result directory: {path}")
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous RSIBench result directory with {len(matches)} {REWARD_FILE} files: "
            f"{path}"
        )
    return matches[0]


def _bool_value(value: object) -> bool | None:
    if type(value) is bool:
        return value
    if type(value) is int and value in (0, 1):
        return bool(value)
    return None


def read_reward(path: Path) -> dict:
    """Read one verifier ``reward.json`` (or a directory containing exactly one)."""
    reward_file = _reward_file(path)
    try:
        data = json.loads(reward_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"Cannot read RSIBench reward file {reward_file}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"RSIBench reward file must be a JSON object: {reward_file}")
    hard = data.get("hard_fail_reasons")
    return {
        "source": str(reward_file),
        "reward": _finite(data.get("reward")),
        "performance_score": _finite(data.get("performance_score")),
        "sol_score": _finite(data.get("sol_score")),
        "sol_score_valid": _bool_value(data.get("sol_score_valid")),
        "deploy_success": _bool_value(data.get("deploy_success")),
        "accuracy_within_tolerance": _bool_value(data.get("accuracy_within_tolerance")),
        "correctness_passed": _bool_value(data.get("correctness_passed")),
        "compliance_passed": _bool_value(data.get("compliance_passed")),
        "grm_passed": _bool_value(data.get("grm_passed")),
        "output_throughput": _finite(data.get("output_throughput")),
        "hard_fail_reasons": [str(reason) for reason in hard] if isinstance(hard, list) else [],
    }


def _compliance_passed(reward: Mapping, compliance: object) -> tuple[bool | None, str]:
    if isinstance(compliance, Mapping):
        value = compliance.get("passed")
        status = compliance.get("status")
        passed = _bool_value(value)
        if passed is None and isinstance(status, str):
            passed = status.strip().lower() in {"passed", "pass", "ok"}
        return passed, "explicit_compliance"
    if type(compliance) is bool:
        return compliance, "explicit_compliance"
    if compliance is not None:
        raise ValueError("compliance must be a boolean, mapping or None")
    for key in ("compliance_passed", "grm_passed"):
        if key in reward and reward[key] is not None:
            return _bool_value(reward[key]), key
    return None, "missing_compliance"


def judge_reward(reward: Mapping, *, task: RsiTask | None = None, compliance: object = None) -> dict:
    """Judge one normalized or raw verifier reward against the suite rules.

    ``PASS`` requires a finite positive ``reward``, no reported hard failure, no
    reported correctness, accuracy or deployment failure, an explicitly passed
    compliance judgment, and a valid positive ``sol_score``. Missing evidence
    stays ``INCONCLUSIVE``; a reported failed gate or a zero reward is ``FAIL``.
    """
    if not isinstance(reward, Mapping):
        raise ValueError("reward must be a mapping")
    reasons: list[dict] = []

    def add(code: str, message: str, severity: str) -> None:
        reasons.append({"code": code, "message": message, "severity": severity})

    reward_value = _finite(reward.get("reward"))
    if reward_value is None:
        add("missing_reward", "reward is missing or not finite", "inconclusive")
    hard = reward.get("hard_fail_reasons")
    if not isinstance(hard, (list, tuple)):
        hard = []
    for reason in hard:
        add("hard_failure", f"verifier reported hard failure: {reason}", "fail")

    for key, failed_code, invalid_code, message in (
        ("correctness_passed", "correctness_failed", "invalid_correctness",
         "correctness gate did not pass"),
        ("accuracy_within_tolerance", "accuracy_gate_failed", "invalid_accuracy",
         "accuracy is outside the task tolerance"),
        ("deploy_success", "deployment_failed", "invalid_deployment",
         "deployment did not succeed"),
    ):
        raw = reward.get(key)
        if raw is None:
            continue
        value = _bool_value(raw)
        if value is False:
            add(failed_code, message, "fail")
        elif value is None:
            add(invalid_code, f"{key} is not boolean", "inconclusive")

    compliance_value, compliance_source = _compliance_passed(reward, compliance)
    if compliance_value is False:
        add("compliance_failed", "compliance gate did not pass", "fail")
    elif compliance_value is None:
        add("compliance_missing", "compliance judging is missing or unconfigured", "inconclusive")

    if reward_value is not None:
        if reward_value < 0:
            add("invalid_reward", "reward must be nonnegative", "inconclusive")
        elif reward_value == 0:
            add("zero_reward", "reward is zero after gates or zero performance", "fail")

    sol_score = _finite(reward.get("sol_score"))
    sol_valid_raw = reward.get("sol_score_valid")
    sol_valid = _bool_value(sol_valid_raw) if sol_valid_raw is not None else None
    if sol_valid_raw is not None and sol_valid is None:
        add("invalid_sol_validity", "sol_score_valid is not boolean", "inconclusive")
    if sol_valid is False:
        add("sol_score_undefined", "sol_score is undefined for this run", "inconclusive")
    if sol_valid is True and sol_score is None:
        add("missing_sol_score", "sol_score_valid is true but sol_score is missing", "inconclusive")
    if sol_score is not None and sol_score < 0:
        add("invalid_sol_score", "sol_score must be nonnegative", "inconclusive")
    if sol_score is None and sol_valid_raw is None:
        add("missing_sol_score", "sol_score is missing", "inconclusive")
    if sol_valid is True and sol_score is not None and sol_score <= 0 and (reward_value or 0) > 0:
        add("zero_sol_score", "sol_score is zero for a positive reward", "fail")

    performance_score = _finite(reward.get("performance_score"))
    if "performance_score" in reward and performance_score is None:
        add("invalid_performance_score", "performance_score is not finite", "inconclusive")

    verdict = "PASS"
    if any(item["severity"] == "fail" for item in reasons):
        verdict = "FAIL"
    elif reasons:
        verdict = "INCONCLUSIVE"

    output_throughput = _finite(reward.get("output_throughput"))
    speedup = None
    if output_throughput is not None and task and task.baseline_throughput:
        speedup = output_throughput / task.baseline_throughput
    return {
        "suite": SUITE,
        "task": task.task_id if task is not None else None,
        "verdict": verdict,
        "reasons": reasons,
        "score": {
            "reward": reward_value,
            "performance_score": performance_score,
            "sol_score": sol_score,
            "sol_score_valid": sol_valid,
            "output_throughput": output_throughput,
            "speedup": speedup,
            "compliance_source": compliance_source,
        },
    }


def judge_path(task: RsiTask, path: Path, *, compliance: object = None) -> dict:
    """Read one result path and judge it for ``task``."""
    return judge_reward(read_reward(path), task=task, compliance=compliance)


def assess_runs(task: RsiTask, rewards: list[Mapping], *, compliance: object = None) -> dict:
    """Judge several runs and require every run to pass for an overall PASS."""
    if not isinstance(rewards, list) or not rewards:
        raise ValueError("At least one RSIBench reward is required")
    judgments = [judge_reward(reward, task=task, compliance=compliance) for reward in rewards]
    verdicts = {judgment["verdict"] for judgment in judgments}
    verdict = next((item for item in ("FAIL", "INCONCLUSIVE") if item in verdicts), "PASS")
    return {"suite": SUITE, "task": task.task_id, "verdict": verdict, "runs": judgments}


def command(args) -> None:
    """``rsi-ascend external-acceptance list|judge``: exit 0 only on a PASS judgment."""
    try:
        if args.acceptance_action == "list":
            tasks = [task.describe() for task in list_tasks(args.root)]
            print(json.dumps(tasks, ensure_ascii=False, indent=2))
            return
        task = get_task(args.root, args.task)
        compliance = {"passed": True, "failed": False}.get(args.compliance)
        report = judge_path(task, args.result, compliance=compliance)
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"invalid external acceptance input: {exc}") from exc
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    if report["verdict"] != "PASS":
        raise SystemExit(1)
