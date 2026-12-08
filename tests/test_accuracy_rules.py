"""Per-benchmark accuracy decision rules and coordinator integration."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from rsi_ascend.config import Config
from rsi_ascend.intents import Intent
from rsi_ascend.loop import Coordinator
from rsi_ascend.measurement import decide
from rsi_ascend.state import KEEP, REVERT, STACK, MeasurementRecord, StackStep


BASELINE_DETAILS = {"gpqa": 0.80, "mme": 0.70}


def make_cfg(
    tmp_path: Path,
    *,
    suite: bool = True,
    tolerance: float = 0.0,
    tolerances: dict[str, float] | None = None,
) -> Config:
    accuracy: dict[str, Any] = {"enabled": True, "tolerance": tolerance}
    if suite:
        accuracy.update(
            kind="command-suite",
            commands={"gpqa": "python gpqa.py", "mme": "python mme.py"},
            tolerances=tolerances if tolerances is not None else {"gpqa": 0.0, "mme": 0.0},
        )
    else:
        accuracy["kind"] = "mock"
    return Config(
        {
            "session": {"work_dir": str(tmp_path / "run"), "budget_minutes": 60, "max_cycles": 1},
            "model": {"path": "org/model"},
            "objective": {"accuracy": accuracy},
        }
    )


def record(
    value: float = 110.0,
    *,
    accuracy: float | None = None,
    details: dict[str, float] | None = None,
) -> MeasurementRecord:
    return MeasurementRecord(
        label="candidate",
        stack_fingerprint="f" * 16,
        median={"output_tps": value},
        slo_ok=True,
        accuracy=accuracy,
        rounds=[{"output_tps": value}],
        accuracy_details=details,
    )


def judge(
    cfg: Config,
    candidate: MeasurementRecord,
    *,
    baseline_accuracy: float | None = None,
    baseline_details: dict[str, float] | None = BASELINE_DETAILS,
    required: bool = True,
):
    return decide(
        cfg,
        candidate,
        reference_metric=100.0,
        reference_record=None,
        reference_accuracy=baseline_accuracy,
        cycle=1,
        accuracy_required=required,
        reference_accuracy_details=baseline_details,
    )


def test_suite_with_no_regressed_benchmark_can_keep(tmp_path: Path) -> None:
    decision = judge(
        make_cfg(tmp_path), record(details={"gpqa": 0.81, "mme": 0.70}), required=True
    )

    assert decision.verdict == KEEP


def test_zero_tolerance_rejects_any_benchmark_decrease_with_name_and_drop(tmp_path: Path) -> None:
    decision = judge(
        make_cfg(tmp_path), record(details={"gpqa": 0.79, "mme": 0.70}), required=True
    )

    assert decision.verdict == REVERT
    assert "gpqa" in decision.reason and "0.010" in decision.reason and "0.000" in decision.reason


def test_one_improving_benchmark_cannot_hide_another_regression(tmp_path: Path) -> None:
    decision = judge(
        make_cfg(tmp_path), record(details={"gpqa": 0.95, "mme": 0.69}), required=True
    )

    assert decision.verdict == REVERT
    assert "mme" in decision.reason and "0.010" in decision.reason


@pytest.mark.parametrize("details", [None, {"gpqa": 0.80}])
def test_required_suite_rejects_missing_candidate_suite_or_benchmark(
    tmp_path: Path, details: dict[str, float] | None
) -> None:
    decision = judge(make_cfg(tmp_path), record(details=details), required=True)

    assert decision.verdict == REVERT
    assert "accuracy" in decision.reason
    if details is not None:
        assert "mme" in decision.reason


def test_suite_rejects_a_missing_true_baseline_benchmark(tmp_path: Path) -> None:
    decision = judge(
        make_cfg(tmp_path),
        record(details=dict(BASELINE_DETAILS)),
        baseline_details={"gpqa": 0.80},
        required=False,
    )

    assert decision.verdict == REVERT
    assert "baseline" in decision.reason and "mme" in decision.reason


def test_per_benchmark_tolerance_overrides_and_falls_back_to_global(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path, tolerance=0.05, tolerances={"gpqa": 0.0})

    within_global = judge(cfg, record(details={"gpqa": 0.80, "mme": 0.66}))
    overridden = judge(cfg, record(details={"gpqa": 0.79, "mme": 0.70}))

    assert within_global.verdict == KEEP
    assert overridden.verdict == REVERT and "gpqa" in overridden.reason


def test_legacy_scalar_accuracy_behavior_is_unchanged(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path, suite=False, tolerance=0.05)

    assert judge(cfg, record(accuracy=0.79), baseline_accuracy=0.80, baseline_details=None).verdict == KEEP
    assert judge(cfg, record(accuracy=0.74), baseline_accuracy=0.80, baseline_details=None).verdict == REVERT
    assert judge(cfg, record(), baseline_accuracy=0.80, baseline_details=None, required=True).verdict == REVERT
    assert judge(cfg, record(), baseline_accuracy=0.80, baseline_details=None, required=False).verdict == KEEP


class StaticMeasurer:
    def __init__(self, *records: MeasurementRecord) -> None:
        self.records = list(records)
        self.needs_accuracy: list[bool] = []

    def measure(
        self,
        stack_config: dict[str, Any],
        label: str,
        *,
        needs_accuracy: bool,
        out_dir: str,
    ) -> MeasurementRecord:
        self.needs_accuracy.append(needs_accuracy)
        return self.records.pop(0)


def stack_config() -> dict[str, Any]:
    return {"serve_args": {}, "additional_config": {}, "env": {}}


def test_baseline_and_keep_store_true_baseline_and_current_suite_details(tmp_path: Path) -> None:
    coordinator = Coordinator(make_cfg(tmp_path))
    coordinator.state.phase = "FRAMEWORK"
    baseline = record(100.0, details=dict(BASELINE_DETAILS))
    candidate = record(120.0, details={"gpqa": 0.82, "mme": 0.71})
    coordinator.measurer = StaticMeasurer(baseline)

    coordinator._baseline()
    assert coordinator.state.baseline_accuracy is None
    assert coordinator.state.baseline_accuracy_details == BASELINE_DETAILS

    status = coordinator._judge(
        None,
        name="suite-keep",
        lever="quantization",
        change={},
        candidate=stack_config(),
        record=candidate,
        accuracy_required=True,
    )

    assert status == KEEP
    assert coordinator.state.current_accuracy is None
    assert coordinator.state.current_accuracy_details == {"gpqa": 0.82, "mme": 0.71}


def test_enablement_stores_current_suite_details(tmp_path: Path) -> None:
    coordinator = Coordinator(make_cfg(tmp_path))
    coordinator.state.phase = "ENABLEMENT"

    status = coordinator._judge(
        None,
        name="working",
        lever="config",
        change={},
        candidate=stack_config(),
        record=record(details=dict(BASELINE_DETAILS)),
    )

    assert status == KEEP
    assert coordinator.state.current_accuracy_details == BASELINE_DETAILS


def test_plain_config_requires_accuracy_even_after_suite_baseline_exists(tmp_path: Path) -> None:
    coordinator = Coordinator(make_cfg(tmp_path))
    coordinator.state.phase = "FRAMEWORK"
    coordinator.state.current_metric = 100.0
    coordinator.state.current_record = asdict(record(100.0))
    intent = Intent(
        "explore_config", {"name": "plain", "_stack_config": stack_config()}, lever="config"
    )

    coordinator.measurer = StaticMeasurer(record(details=dict(BASELINE_DETAILS)))
    coordinator._dispatch_explore(intent)
    assert coordinator.measurer.needs_accuracy == [True]

    coordinator.state.baseline_accuracy_details = dict(BASELINE_DETAILS)
    coordinator.measurer = StaticMeasurer(record(details=None))
    status = coordinator._dispatch_explore(intent)

    assert coordinator.measurer.needs_accuracy == [True]
    assert status == REVERT


@pytest.mark.parametrize(
    ("details", "failed_benchmark"),
    [
        ({"gpqa": 0.81, "mme": 0.70}, None),
        ({"gpqa": 0.90, "mme": 0.69}, "mme"),
        ({"gpqa": 0.80}, "mme"),
    ],
)
def test_stack_validation_enforces_every_suite_benchmark(
    tmp_path: Path, details: dict[str, float], failed_benchmark: str | None
) -> None:
    coordinator = Coordinator(make_cfg(tmp_path))
    state = coordinator.state
    state.phase = "CYCLE_END"
    state.current_metric = 100.0
    state.baseline_accuracy_details = dict(BASELINE_DETAILS)
    state.counters["cycle_start_metric"] = 100.0
    state.stack = [StackStep("carried", "config", {}, "fp", STACK, 0.0)]
    # A high legacy scalar must not allow a missing or regressed suite score to pass.
    coordinator.measurer = StaticMeasurer(record(110.0, accuracy=0.99, details=details))

    coordinator._cycle_end()

    if failed_benchmark is None:
        assert len(state.stack) == 1 and state.stack[0].verdict == KEEP
        assert state.current_accuracy_details == details
        assert any(message["kind"] == "stack_validated" for message in state.inbox)
    else:
        assert state.stack == []
        reverted = next(message for message in state.inbox if message["kind"] == "stack_reverted")
        assert failed_benchmark in reverted["reason"]
