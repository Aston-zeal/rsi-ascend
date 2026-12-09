from dataclasses import replace

import pytest

from rsi_ascend.bench import MockBenchRunner
from rsi_ascend.capacity import analyze, archive_report
from rsi_ascend.config import Config
from rsi_ascend.loop import Coordinator


def point(rate, ttft, tpot, *, repeats=2, actual=None):
    row = {"completed": 100, "duration_s": 100 / (actual or rate), "success_rate": 1,
           "ttft_p50_ms": ttft, "tpot_avg_ms": tpot}
    return {"offered_rps": rate, "rounds": [row.copy() for _ in range(repeats)]}


def report(*points):
    return analyze(points, cards=8, ttft=550, tpot=9)


def test_tpot_crossing_uses_completed_rps_and_strict_limits():
    result = report(point(1, 300, 8, actual=.8), point(2, 400, 10, actual=1.6))
    assert result["highest_verified_pass_qps_per_card"] == pytest.approx(.1)
    assert result["lowest_observed_fail_qps_per_card"] == pytest.approx(.2)
    assert result["estimated_capacity_qps_per_card"] == pytest.approx(.15)
    assert result["limiting_metrics"] == ["tpot_avg_ms"]
    assert result["next_offered_rps"] == 1.5
    assert report(point(2, 550, 9))["status"] == "only_fail"


def test_no_extrapolation_or_contradictory_boundary():
    good, bad = point(1, 300, 8), point(2, 700, 11)
    for series in ([good], [bad], [bad, point(3, 300, 8)], [point(1, 200, 8, repeats=1)],
                   [good, point(2, 600, 8, actual=.9)]):
        assert report(*series)["estimated_capacity_qps_per_card"] is None
    bad["rounds"][0]["tpot_avg_ms"] = 8
    bad["rounds"][0]["ttft_p50_ms"] = 350
    assert report(good, bad)["status"] == "mixed"


def test_ttft_crossing_and_request_loss_without_numeric_estimate():
    good, bad = point(1, 500, 7), point(2, 600, 8)
    assert report(good, bad)["limiting_metrics"] == ["ttft_p50_ms"]
    bad["rounds"][0]["success_rate"] = .99
    assert report(good, bad)["estimated_capacity_qps_per_card"] is None


def test_archive_distinguishes_confirmation_stage_and_rejects_duplicate_round():
    row = {"kernel": "candidate", "stage": "first", "run": "r1", "offered_rps": 1.9,
           "completed": 100, "failed": 0, "duration_s": 62.5, "completed_rps_per_physical_card": .2,
           "total_input_tokens": 1200000, "total_output_tokens": 70000, "median_ttft_ms": 390, "mean_tpot_ms": 13}
    doc = {"runs": [row, {**row, "stage": "confirmation"}], "model": "m", "topology": "1P1D",
           "images_per_request": 15, "request_file_sha256": "fixture", "kernel_sha256": {"candidate": "op"},
           "max_concurrency": 32}
    result = archive_report(doc, "candidate", 8, 550, 9)
    assert result["status"] == "only_fail" and result["next_offered_rps"] == .95
    doc["runs"].append(row)
    with pytest.raises(ValueError, match="duplicate"):
        archive_report(doc, "candidate", 8, 550, 9)


def test_coordinator_refines_real_rate_argument_and_keeps_stack(tmp_path, monkeypatch):
    cfg = Config({"session": {"work_dir": str(tmp_path)}, "agent": {"backend": "mock"},
                  "bench": {"kind": "mock"}, "server": {"kind": "mock", "total_cards": 8},
                  "objective": {"accuracy": {"kind": "mock"}}, "slo": {"ttft_p50_ms": 550, "tpot_avg_ms": 9},
                  "sweep": {"enabled": True, "capacity": {"start_rps": 1, "min_rps": .5, "max_rps": 3,
                                                         "max_points": 4, "resolution_rps": .01}},
                  "measurement": {"repeats": 2, "warmup_rounds": 0, "round_cost_estimate_s": 1, "launch_cost_estimate_s": 1}})
    base = MockBenchRunner.run_round
    calls = []
    def measure(self, label, **kwargs):
        rate = self.cfg.get("workload.request_rate")
        calls.append(rate)
        raw = base(self, label, **kwargs)
        return replace(raw, duration_s=raw.completed / rate, ttft_p50_ms=400, tpot_avg_ms=6 + 2*rate)
    monkeypatch.setattr(MockBenchRunner, "run_round", measure)
    c = Coordinator(cfg)
    c._components()
    c._sweep()
    summary = c.state.memory["slo_capacity"]
    assert calls == [1, 1, 2, 2, 1.5, 1.5, 1.25, 1.25]
    assert summary["estimated_capacity_qps_per_card"] == pytest.approx(1.5/8)
    assert summary["data_kind"] == "synthetic" and not c.state.stack
