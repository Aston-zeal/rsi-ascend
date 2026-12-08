"""Business SLO and complete-PD-service per-card throughput tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from rsi_ascend.config import Config
from rsi_ascend.executor import Executor
from rsi_ascend.measurement import METRIC_KEYS, BenchMetrics, Measurer, decide
from rsi_ascend.server import MockServerLauncher
from rsi_ascend.state import KEEP, REVERT, MeasurementRecord

BUSINESS_SLO = {"ttft_p50_ms": 550.0, "tpot_avg_ms": 9.0, "min_qps_per_card": 0.2}
BUSINESS_METRICS = {"ttft_p50_ms": 549.0, "tpot_avg_ms": 8.0, "qps_per_card": 0.21, "success_rate": 1.0}


def slo_measurer(slo: dict[str, Any]) -> Measurer:
    return Measurer(Config({"slo": slo}), Executor(), bench=object(), accuracy=None, launcher=object())


class ScriptedBench:
    def __init__(self, rounds: list[BenchMetrics]) -> None:
        self.rounds = rounds
        self.index = 0

    def run_round(self, label: str, *, stack_fingerprint: str, out_dir: str) -> BenchMetrics:
        metrics = self.rounds[self.index]
        self.index += 1
        return metrics


def measure_rounds(
    tmp_path: Path,
    rounds: list[BenchMetrics],
    *,
    total_cards: Any = 8,
    hardware_npus: int = 3,
) -> Any:
    cfg = Config(
        {
            "session": {"work_dir": str(tmp_path / "run")},
            "model": {"path": "Qwen/Qwen3.8"},
            "hardware": {"npus": hardware_npus},
            "server": {"total_cards": total_cards},
            "measurement": {"warmup_rounds": 0, "repeats": len(rounds)},
            "workload": {"output_len": 700},
        }
    )
    measurer = Measurer(
        cfg,
        Executor(),
        bench=ScriptedBench(rounds),
        accuracy=None,
        launcher=MockServerLauncher(cfg),
    )
    record = measurer.measure({}, "business", needs_accuracy=False, out_dir=str(tmp_path / "measurement"))
    assert record.error is None
    return record


def test_qps_per_card_is_an_optional_backward_compatible_metric() -> None:
    metrics = BenchMetrics(request_tps=1.6)

    assert metrics.qps_per_card is None
    assert metrics == BenchMetrics(request_tps=1.6)
    assert BenchMetrics.from_dict(metrics.to_dict()) == metrics
    assert "qps_per_card" in METRIC_KEYS


def test_business_slo_accepts_exact_throughput_threshold() -> None:
    median = {**BUSINESS_METRICS, "qps_per_card": 0.2}

    assert slo_measurer(BUSINESS_SLO).slo_ok(median) is True


def test_incremental_keep_requires_evidence_and_no_accuracy_loss_before_the_final_slo() -> None:
    scores = {"gpqa": 53.54, "mme": 2451.26}
    cfg = Config({
        "slo": BUSINESS_SLO,
        "objective": {
            "primary_metric": "qps_per_card", "incremental_improvement": True,
            "accuracy": {"commands": {"gpqa": "gpqa", "mme": "mme"}, "tolerance": 0},
        },
    })
    stock = {"qps_per_card": 0.1, "ttft_p50_ms": 5000, "tpot_avg_ms": 16.8, "success_rate": 1.0}
    reference = MeasurementRecord("baseline", "stock", stock, False, None)
    candidate = MeasurementRecord(
        "candidate", "patch", {**stock, "ttft_p50_ms": 4500, "tpot_avg_ms": 17.0}, False, None,
        accuracy_details=scores,
    )

    def judge(record: MeasurementRecord) -> str:
        return decide(
            cfg, record, reference_metric=0.1, reference_record=reference, reference_accuracy=None,
            reference_accuracy_details=scores, cycle=1, accuracy_required=True,
        ).verdict

    assert judge(candidate) == KEEP
    assert judge(replace(candidate, accuracy_details=None)) == REVERT
    assert judge(replace(candidate, accuracy_details={**scores, "mme": 2450})) == REVERT
    assert judge(replace(candidate, rounds=[stock, {**stock, "success_rate": 0.99}])) == REVERT
    assert judge(replace(candidate, median={**candidate.median, "tpot_avg_ms": 18.0})) == REVERT
    assert judge(replace(candidate, median=stock)) == REVERT

def test_confirmation_uses_per_card_throughput_and_checks_slo() -> None:
    from rsi_ascend.measurement import confirmation_agrees
    from rsi_ascend.state import MeasurementRecord

    first = MeasurementRecord("first", "fp", {"qps_per_card": 0.25, "output_tps": 2800.0}, True, None)
    second = MeasurementRecord("second", "fp", {"qps_per_card": 0.20, "output_tps": 2240.0}, True, None)
    assert not confirmation_agrees(first, second, 0.20, 3.0, metric="qps_per_card")
    second.median["qps_per_card"] = 0.25
    assert confirmation_agrees(first, second, 0.20, 3.0, metric="qps_per_card")
    second.slo_ok = False
    assert not confirmation_agrees(first, second, 0.20, 3.0, metric="qps_per_card")


@pytest.mark.parametrize(
    ("metric", "value"),
    [("ttft_p50_ms", 550.0), ("tpot_avg_ms", 9.0), ("qps_per_card", 0.199)],
)
def test_business_slo_fails_for_each_violated_metric(metric: str, value: float) -> None:
    assert slo_measurer(BUSINESS_SLO).slo_ok({**BUSINESS_METRICS, metric: value}) is False


@pytest.mark.parametrize("metric", ["ttft_p50_ms", "tpot_avg_ms", "qps_per_card"])
def test_business_slo_does_not_pass_when_a_required_metric_is_missing(metric: str) -> None:
    median = {key: value for key, value in BUSINESS_METRICS.items() if key != metric}

    assert slo_measurer(BUSINESS_SLO).slo_ok(median) is False


@pytest.mark.parametrize("metric", ["ttft_p99_ms", "tpot_p99_ms", "e2el_p99_ms"])
def test_existing_p99_slo_behavior_is_preserved_and_strict_about_missing_metrics(metric: str) -> None:
    measurer = slo_measurer({metric: 100.0})

    assert measurer.slo_ok({metric: 99.0, "success_rate": 1.0}) is True
    assert measurer.slo_ok({metric: 100.0, "success_rate": 1.0}) is True
    assert measurer.slo_ok({metric: 100.01, "success_rate": 1.0}) is False
    assert measurer.slo_ok({metric: 99.0, "success_rate": 0.99}) is False
    assert measurer.slo_ok({"success_rate": 1.0}) is False


def test_no_configured_slo_remains_unknown() -> None:
    assert slo_measurer({}).slo_ok({"success_rate": 0.0}) is None


def test_qps_per_card_is_derived_for_every_repeat_and_median(tmp_path: Path) -> None:
    rounds = [BenchMetrics(request_tps=value, output_tps=value * 700) for value in (1.6, 2.4, 3.2)]

    record = measure_rounds(tmp_path, rounds, total_cards=8, hardware_npus=99)

    assert [round_["qps_per_card"] for round_ in record.rounds] == pytest.approx([0.2, 0.3, 0.4])
    assert record.median["request_tps"] == pytest.approx(2.4)
    assert record.median["qps_per_card"] == pytest.approx(0.3)
    assert all(metrics.qps_per_card is None for metrics in rounds)  # frozen inputs were replaced, not mutated


def test_missing_total_cards_leaves_qps_per_card_none_without_using_hardware_npus(tmp_path: Path) -> None:
    record = measure_rounds(
        tmp_path,
        [BenchMetrics(request_tps=8.0), BenchMetrics(request_tps=12.0)],
        total_cards=None,
        hardware_npus=2,
    )

    assert [round_["qps_per_card"] for round_ in record.rounds] == [None, None]
    assert "qps_per_card" not in record.median


@pytest.mark.parametrize("total_cards", [0, -2, 2.0, "2", True])
def test_only_a_positive_integer_total_cards_enables_derivation(tmp_path: Path, total_cards: Any) -> None:
    record = measure_rounds(tmp_path, [BenchMetrics(request_tps=8.0)], total_cards=total_cards)

    assert record.rounds[0]["qps_per_card"] is None
    assert "qps_per_card" not in record.median


def test_missing_request_tps_does_not_manufacture_qps_per_card(tmp_path: Path) -> None:
    record = measure_rounds(tmp_path, [BenchMetrics(request_tps=None)], total_cards=8)

    assert record.rounds[0]["qps_per_card"] is None
    assert "qps_per_card" not in record.median
