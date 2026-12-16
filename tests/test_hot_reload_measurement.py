"""Measurer integration with the resident hot-update service (offline)."""

import pytest

from rsi_ascend import measurement as measurement_module
from rsi_ascend.config import Config
from rsi_ascend.executor import LocalExecutor
from rsi_ascend.hot_reload import Activation, ChangePlan, HotReloadError
from rsi_ascend.measurement import BenchMetrics, Measurer


class FakeBench:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.rounds = 0

    def run_round(self, label, *, stack_fingerprint, out_dir):
        self.rounds += 1
        if self.fail:
            from rsi_ascend.measurement import BenchError

            raise BenchError("benchmark round failed")
        return BenchMetrics(output_tps=100.0, request_tps=1.0, success_rate=1.0, completed=10, duration_s=1.0)


class FakeAccuracy:
    def run(self, *, stack_fingerprint, out_dir):
        return 0.8


class FakeHandle:
    def __init__(self, log_path: str) -> None:
        self.log_path = log_path
        self.details = {"readiness": {"ready": True}}
        self.stopped = 0

    def stop(self) -> None:
        self.stopped += 1


class FakeLauncher:
    def __init__(self) -> None:
        self.started: list[FakeHandle] = []

    def start(self, stack_config, *, log_dir):
        handle = FakeHandle(f"{log_dir}/server.log")
        self.started.append(handle)
        return handle


class StubSession:
    instances: list["StubSession"] = []

    def __init__(self, cfg, executor) -> None:
        self.plans: list[tuple] = []
        self.applied: list[str] = []
        self.next_plan = ChangePlan("cold", reason="first measurement")
        self.fail = False
        StubSession.instances.append(self)

    def plan(self, current, requested, *, resident_root=None, candidate_root=None):
        self.plans.append((current, requested))
        return self.next_plan

    def apply(self, plan):
        if self.fail:
            raise HotReloadError("apply refused")
        self.applied.append(plan.kind)
        return Activation(plan.kind, 0.25, len(self.applied), {"tier": plan.kind}, False)


def make_measurer(tmp_path, monkeypatch, *, enabled: bool, bench=None):
    StubSession.instances.clear()
    monkeypatch.setattr(measurement_module, "HotReloadSession", StubSession)
    cfg = Config({
        "model": {"path": "m"},
        "session": {"work_dir": str(tmp_path)},
        "hot_reload": {"enabled": enabled},
    })
    launcher = FakeLauncher()
    measurer = Measurer(cfg, LocalExecutor(), bench=bench or FakeBench(), accuracy=FakeAccuracy(),
                        launcher=launcher)
    return measurer, launcher


def config(value: int):
    return {"serve_args": {"max-num-seqs": value}, "additional_config": {}, "env": {}}


def test_hot_reload_is_off_by_default(tmp_path, monkeypatch):
    measurer, launcher = make_measurer(tmp_path, monkeypatch, enabled=False)
    assert measurer.hot_reload is None
    measurer.measure(config(8), "a", needs_accuracy=False, out_dir=str(tmp_path / "a"))
    measurer.measure(config(16), "b", needs_accuracy=False, out_dir=str(tmp_path / "b"))
    assert len(launcher.started) == 2
    assert [handle.stopped for handle in launcher.started] == [1, 1]


def test_resident_service_is_reused_and_evidence_is_recorded(tmp_path, monkeypatch):
    measurer, launcher = make_measurer(tmp_path, monkeypatch, enabled=True)
    session = StubSession.instances[-1]
    first = measurer.measure(config(8), "a", needs_accuracy=False, out_dir=str(tmp_path / "a"))
    assert first.hot_reload == {"kind": "cold", "reason": "first measurement"}
    session.next_plan = ChangePlan("tier-1", {"policy": {"serve_args.max-num-seqs": 16}})
    second = measurer.measure(config(16), "b", needs_accuracy=False, out_dir=str(tmp_path / "b"))
    assert second.hot_reload["tier"] == "tier-1"
    assert second.hot_reload["seconds"] == 0.25
    assert len(launcher.started) == 1 and launcher.started[0].stopped == 0
    assert session.applied == ["tier-1"]
    assert session.plans[0][0] is None and session.plans[1][0]["serve_args"]["max-num-seqs"] == 8


def test_a_refused_hot_update_falls_back_to_a_cold_start(tmp_path, monkeypatch):
    measurer, launcher = make_measurer(tmp_path, monkeypatch, enabled=True)
    session = StubSession.instances[-1]
    measurer.measure(config(8), "a", needs_accuracy=False, out_dir=str(tmp_path / "a"))
    session.next_plan = ChangePlan("tier-1", {"policy": {"serve_args.max-num-seqs": 16}})
    session.fail = True
    record = measurer.measure(config(16), "b", needs_accuracy=False, out_dir=str(tmp_path / "b"))
    assert record.hot_reload["kind"] == "cold"
    assert "hot update failed" in record.hot_reload["reason"]
    assert len(launcher.started) == 2
    assert launcher.started[0].stopped == 1


def test_a_failed_measurement_drops_the_resident_service(tmp_path, monkeypatch):
    measurer, launcher = make_measurer(tmp_path, monkeypatch, enabled=True)
    session = StubSession.instances[-1]
    measurer.measure(config(8), "a", needs_accuracy=False, out_dir=str(tmp_path / "a"))
    session.next_plan = ChangePlan("reuse")
    measurer.bench.fail = True
    record = measurer.measure(config(8), "b", needs_accuracy=False, out_dir=str(tmp_path / "b"))
    assert record.error and "benchmark round failed" in record.error
    assert measurer._resident_handle is None
    assert launcher.started[0].stopped == 1
    measurer.bench.fail = False
    measurer.measure(config(8), "c", needs_accuracy=False, out_dir=str(tmp_path / "c"))
    assert len(launcher.started) == 2


def test_planning_failures_fall_back_to_a_cold_start(tmp_path, monkeypatch):
    measurer, launcher = make_measurer(tmp_path, monkeypatch, enabled=True)
    session = StubSession.instances[-1]

    def broken_plan(*args, **kwargs):
        raise HotReloadError("endpoint unreadable")

    session.plan = broken_plan
    record = measurer.measure(config(8), "a", needs_accuracy=False, out_dir=str(tmp_path / "a"))
    assert record.hot_reload["kind"] == "cold"
    assert "planning failed" in record.hot_reload["reason"]
    assert len(launcher.started) == 1
