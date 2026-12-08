"""Command-suite accuracy execution, measurement normalization, and state persistence."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from rsi_ascend.accuracy import CommandSuiteAccuracyRunner, make_accuracy_runner
from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult, ExecError, Executor
from rsi_ascend.measurement import AccuracyError, BenchMetrics, Measurer
from rsi_ascend.server import MockServerLauncher
from rsi_ascend.state import AttemptRecord, MeasurementRecord, SessionState, StackStep, load_state


class FakeExecutor(Executor):
    kind = "fake"

    def __init__(self, results: Sequence[CommandResult | Exception] = ()) -> None:
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []
        self.execution_paths: list[str] = []

    def execution_dir(self, path: str) -> str:
        self.execution_paths.append(path)
        return "/remote/work"

    def run(
        self,
        command: list[str] | str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> CommandResult:
        self.calls.append({"command": command, "cwd": cwd, "env": env, "timeout_s": timeout_s})
        outcome = self.results.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def make_cfg(tmp_path: Path, commands: Any, **accuracy: Any) -> Config:
    return Config(
        {
            "session": {"work_dir": str(tmp_path / "run")},
            "model": {"path": "org/model"},
            "objective": {
                "accuracy": {
                    "enabled": True,
                    "kind": "command-suite",
                    "commands": commands,
                    **accuracy,
                }
            },
        }
    )


def test_command_suite_runs_sequentially_with_score_parsing_env_and_default_timeout(tmp_path: Path) -> None:
    commands = {"gpqa": "python gpqa.py", "mme": "python mme.py"}
    executor = FakeExecutor(
        [
            CommandResult("gpqa", 0, 'samples=100\n{"score": 0.81}', "", 1.0),
            CommandResult("mme", 0, "evaluation finished\nAccuracy: 0.72\n", "", 1.0),
        ]
    )
    runner = make_accuracy_runner(make_cfg(tmp_path, commands), executor)

    assert isinstance(runner, CommandSuiteAccuracyRunner)
    scores = runner.run(stack_fingerprint="fp-123", out_dir="/remote/accuracy")

    assert scores == {"gpqa": 0.81, "mme": 0.72}
    assert [call["command"] for call in executor.calls] == list(commands.values())
    assert executor.execution_paths == [str(tmp_path.joinpath("run").resolve())]
    for call in executor.calls:
        assert call["cwd"] == "/remote/work"
        assert call["timeout_s"] == 7200.0
        assert call["env"] == {
            "RSI_ACCURACY_OUT_DIR": "/remote/accuracy",
            "RSI_STACK_FINGERPRINT": "fp-123",
        }


def test_command_suite_uses_the_configured_timeout_for_every_command(tmp_path: Path) -> None:
    executor = FakeExecutor(
        [
            CommandResult("gpqa", 0, "0.8", "", 1.0),
            CommandResult("mme", 0, "0.7", "", 1.0),
        ]
    )
    runner = CommandSuiteAccuracyRunner(
        make_cfg(tmp_path, {"gpqa": "gpqa", "mme": "mme"}, timeout_s=17), executor
    )

    assert runner.run(stack_fingerprint="fp", out_dir="out") == {"gpqa": 0.8, "mme": 0.7}
    assert [call["timeout_s"] for call in executor.calls] == [17.0, 17.0]


@pytest.mark.parametrize("commands", [None, {}, {"gpqa": ""}, {"gpqa": "   "}, {"gpqa": None}])
def test_command_suite_rejects_missing_or_empty_commands(tmp_path: Path, commands: Any) -> None:
    with pytest.raises(ValueError, match="objective.accuracy.commands"):
        make_accuracy_runner(make_cfg(tmp_path, commands), FakeExecutor())


def test_command_suite_failure_names_benchmark_and_contains_only_stderr_tail(tmp_path: Path) -> None:
    executor = FakeExecutor(
        [
            CommandResult("gpqa", 0, "0.8", "", 1.0),
            CommandResult("mme", 4, "0.7", "x" * 2100 + "OOM", 1.0),
        ]
    )
    runner = CommandSuiteAccuracyRunner(make_cfg(tmp_path, {"gpqa": "gpqa", "mme": "mme"}), executor)

    with pytest.raises(AccuracyError) as caught:
        runner.run(stack_fingerprint="fp", out_dir="out")

    message = str(caught.value)
    assert "mme" in message and "status 4" in message and message.endswith("OOM")
    assert "x" * 2000 not in message
    assert len(executor.calls) == 2


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (CommandResult("gpqa", 0, "not numeric", "", 1.0), "printed no score"),
        (ExecError("executable missing"), "could not run"),
    ],
)
def test_command_suite_other_failures_name_the_benchmark(
    tmp_path: Path, outcome: CommandResult | Exception, expected: str
) -> None:
    runner = CommandSuiteAccuracyRunner(make_cfg(tmp_path, {"gpqa": "gpqa"}), FakeExecutor([outcome]))

    with pytest.raises(AccuracyError) as caught:
        runner.run(stack_fingerprint="fp", out_dir="out")

    assert "gpqa" in str(caught.value) and expected in str(caught.value)


class StaticBench:
    def run_round(self, label: str, *, stack_fingerprint: str, out_dir: str) -> BenchMetrics:
        return BenchMetrics(output_tps=110.0, success_rate=1.0)


class StaticAccuracy:
    def __init__(self, result: Any) -> None:
        self.result = result

    def run(self, *, stack_fingerprint: str, out_dir: str) -> Any:
        return self.result


def measure_accuracy(tmp_path: Path, result: Any, *, label: str = "candidate", **overrides: Any) -> MeasurementRecord:
    cfg = Config(
        {
            "session": {"work_dir": str(tmp_path / "run")},
            "model": {"path": "org/model"},
            "measurement": {"warmup_rounds": 0, "repeats": 1},
            **overrides,
        }
    )
    measurer = Measurer(
        cfg,
        Executor(),
        bench=StaticBench(),
        accuracy=StaticAccuracy(result),
        launcher=MockServerLauncher(cfg),
    )
    return measurer.measure({}, label, needs_accuracy=True, out_dir=str(tmp_path / "measurement"))


@pytest.mark.parametrize(("label", "accuracy_expected"), [("baseline", True), ("candidate", False)])
def test_slo_rejection_skips_only_candidate_accuracy(tmp_path: Path, label: str, accuracy_expected: bool) -> None:
    scores = {"gpqa": 1.0, "mme": 0.75}
    record = measure_accuracy(
        tmp_path, scores, label=label, slo={"min_qps_per_card": 0.2},
        objective={"accuracy": {"skip_when_slo_fails": True}},
    )
    assert record.slo_ok is False
    assert record.accuracy_details == (scores if accuracy_expected else None)


def test_incremental_tuning_measures_accuracy_before_the_final_slo(tmp_path: Path) -> None:
    scores = {"gpqa": 1.0, "mme": 0.75}
    record = measure_accuracy(
        tmp_path, scores, slo={"min_qps_per_card": 0.2},
        objective={"incremental_improvement": True, "accuracy": {"skip_when_slo_fails": True}},
    )
    assert record.slo_ok is False
    assert record.accuracy_details == scores


def test_measurer_normalizes_suite_scores_without_coercing_the_mapping_to_float(tmp_path: Path) -> None:
    record = measure_accuracy(tmp_path, {"gpqa": 1, "mme": "0.75"})

    assert record.error is None
    assert record.accuracy is None
    assert record.accuracy_details == {"gpqa": 1.0, "mme": 0.75}
    assert all(type(score) is float and math.isfinite(score) for score in record.accuracy_details.values())


def test_measurer_rejects_non_finite_suite_scores(tmp_path: Path) -> None:
    record = measure_accuracy(tmp_path, {"gpqa": float("nan")})

    assert record.accuracy is None and record.accuracy_details is None
    assert record.error is not None and "gpqa" in record.error and "non-finite" in record.error


def test_measurer_preserves_legacy_scalar_accuracy(tmp_path: Path) -> None:
    record = measure_accuracy(tmp_path, "0.8")

    assert record.error is None
    assert record.accuracy == 0.8
    assert record.accuracy_details is None


def test_accuracy_details_survive_session_state_round_trip(tmp_path: Path) -> None:
    baseline = MeasurementRecord("baseline", "base", {"output_tps": 100.0}, True, None, accuracy_details={"gpqa": 0.8})
    candidate = MeasurementRecord(
        "candidate", "cand", {"output_tps": 110.0}, True, None, accuracy_details={"gpqa": 0.81, "mme": 0.7}
    )
    state = SessionState(session_id="suite", created_unix=0.0, budget_minutes=60)
    state.baseline = asdict(baseline)
    state.baseline_accuracy_details = baseline.accuracy_details
    state.current_record = asdict(candidate)
    state.current_accuracy_details = candidate.accuracy_details
    state.stack = [StackStep("step", "config", {}, "cand", "KEEP", 10.0, measurement=candidate)]
    state.record(
        AttemptRecord(
            id="c1-001", cycle=1, phase="FRAMEWORK", intent_type="explore_config", name="step",
            status="KEEP", reason="suite passed", candidate=candidate,
        )
    )

    path = tmp_path / "state.json"
    state.save(path)
    restored = load_state(path)

    assert restored.to_dict() == state.to_dict()
    assert restored.baseline_record is not None
    assert restored.baseline_record.accuracy_details == {"gpqa": 0.8}
    assert restored.stack[0].measurement is not None
    assert restored.stack[0].measurement.accuracy_details == {"gpqa": 0.81, "mme": 0.7}
    assert restored.attempts[0].candidate is not None
    assert restored.attempts[0].candidate.accuracy_details == {"gpqa": 0.81, "mme": 0.7}
    assert list(MeasurementRecord.__dataclass_fields__)[-1] == "accuracy_details"
