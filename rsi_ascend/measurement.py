"""Coordinator-owned measurement: the only source of performance numbers in a session.

A number the agent reports is never a measurement. The coordinator starts the
server for a stack configuration, runs the benchmark itself, applies the SLO
and accuracy gates, and only then decides whether a candidate stays.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from .config import Config
from .executor import Executor
from .state import KEEP, REVERT, STACK, MeasurementRecord
from .util import fingerprint

METRIC_KEYS = (
    "output_tps",
    "request_tps",
    "request_goodput",
    "ttft_p99_ms",
    "tpot_p99_ms",
    "ttft_avg_ms",
    "ttft_p50_ms",
    "tpot_avg_ms",
    "tpot_p50_ms",
    "itl_p99_ms",
    "e2el_p99_ms",
    "success_rate",
    "completed",
)


@dataclass(frozen=True)
class BenchMetrics:
    """One benchmark round against a running server."""

    output_tps: float | None = None
    request_tps: float | None = None
    request_goodput: float | None = None
    ttft_p99_ms: float | None = None
    tpot_p99_ms: float | None = None
    ttft_avg_ms: float | None = None
    ttft_p50_ms: float | None = None
    tpot_avg_ms: float | None = None
    tpot_p50_ms: float | None = None
    itl_p99_ms: float | None = None
    e2el_p99_ms: float | None = None
    success_rate: float | None = None
    completed: int | None = None
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BenchMetrics":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class Decision:
    verdict: str  # KEEP | STACK | REVERT
    gain_pct: float
    reason: str
    confirm_needed: bool = False  # the gain is implausibly large: confirm with an independent measurement


class BenchError(Exception):
    """A benchmark round could not be completed."""


class AccuracyError(Exception):
    """The accuracy gate could not be evaluated."""


class ServerLaunchError(Exception):
    """The server did not become healthy within the launch timeout."""

    def __init__(self, message: str, log_tail: str = "") -> None:
        super().__init__(message)
        self.log_tail = log_tail


# ----- decision rules -----------------------------------------------------------------


def keep_threshold_pct(cfg: Config, cycle: int) -> float:
    """Minimum gain that counts as an improvement; it decays with each cycle.

    ``base + 0.9 / cycle`` percent: 1.0 % in the first cycle, 0.55 % in the second, ...
    """
    base = float(cfg.get("measurement.keep_threshold_base_pct", 0.1))
    return base + 0.9 / max(1, int(cycle))


def gain_pct(value: float | None, reference: float | None) -> float | None:
    if value is None or reference is None or reference <= 0:
        return None
    return (value - reference) / reference * 100.0


def _rounds_overlap(candidate: MeasurementRecord, reference: MeasurementRecord | None, metric: str) -> bool | None:
    """True when the round ranges of candidate and reference overlap (cannot separate them).

    ``None`` when there are fewer than two rounds on either side: single rounds
    cannot show separation, so callers treat it like an overlap.
    """
    if reference is None:
        return None
    cand = [r.get(metric) for r in candidate.rounds if isinstance(r.get(metric), (int, float))]
    ref = [r.get(metric) for r in reference.rounds if isinstance(r.get(metric), (int, float))]
    if len(cand) < 2 or len(ref) < 2:
        return None
    return max(cand) >= min(ref) and max(ref) >= min(cand)


def decide(
    cfg: Config,
    candidate: MeasurementRecord,
    *,
    reference_metric: float | None,
    reference_record: MeasurementRecord | None,
    reference_accuracy: float | None,
    cycle: int,
    accuracy_required: bool = False,
) -> Decision:
    """Judge a measured candidate against the reference it was built on.

    Accuracy is always compared with the true baseline of the session, never with
    the previous leg of the stack. ``accuracy_required`` says whether this kind of
    change had to be evaluated for accuracy: a required but missing evaluation
    blocks a KEEP.
    """
    metric = str(cfg.get("objective.primary_metric", "output_tps"))
    if candidate.error:
        return Decision(REVERT, 0.0, f"measurement failed: {candidate.error}")
    value = candidate.primary(metric)
    gain = gain_pct(value, reference_metric)
    if gain is None:
        return Decision(REVERT, 0.0, f"primary metric `{metric}` is missing from the measurement")

    if candidate.slo_ok is False:
        return Decision(REVERT, gain, "SLO violated (latency target or request success)")
    tolerance = float(cfg.get("objective.accuracy.tolerance", 0.05))
    if cfg.get("objective.accuracy.enabled", True) and reference_accuracy is not None:
        if candidate.accuracy is None and accuracy_required:
            return Decision(REVERT, gain, "accuracy gate required but no accuracy was measured")
        if candidate.accuracy is not None and reference_accuracy - candidate.accuracy > tolerance:
            return Decision(
                REVERT,
                gain,
                f"accuracy dropped by {reference_accuracy - candidate.accuracy:.3f} (tolerance {tolerance:.3f})",
            )

    noise = float(cfg.get("measurement.noise_pct", 3.0))
    threshold = keep_threshold_pct(cfg, cycle)
    if gain <= -noise:
        return Decision(REVERT, gain, f"regression of {abs(gain):.2f}% exceeds the noise band ({noise:.1f}%)")
    if gain > threshold:
        # A gain inside the noise band is only kept when the rounds separate cleanly from the reference.
        if gain <= noise and _rounds_overlap(candidate, reference_record, metric) is not False:
            return Decision(STACK, gain, f"gain of {gain:.2f}% is inside the measurement noise band ({noise:.1f}%)")
        factor = float(cfg.get("measurement.implausible_gain_factor", 3.0))
        headroom = cfg.get("phases.headroom_pct")
        implausible = gain > 50.0 or (isinstance(headroom, (int, float)) and gain > factor * float(headroom))
        reason = f"gain of {gain:.2f}% exceeds the threshold ({threshold:.2f}%)"
        return Decision(KEEP, gain, reason, confirm_needed=bool(implausible))
    if gain > -noise:
        return Decision(STACK, gain, f"gain of {gain:.2f}% is below the threshold ({threshold:.2f}%) but not a regression")
    return Decision(REVERT, gain, f"regression of {abs(gain):.2f}%")


# ----- the measurer ---------------------------------------------------------------------


class Measurer:
    """Starts the server for a stack configuration and measures it."""

    def __init__(
        self,
        cfg: Config,
        executor: Executor,
        *,
        bench: Any,
        accuracy: Any | None,
        launcher: Any,
        log: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.executor = executor
        self.bench = bench  # run_round(label, *, stack_fingerprint, out_dir) -> BenchMetrics
        self.accuracy = accuracy  # run(*, stack_fingerprint, out_dir) -> float, or None
        self.launcher = launcher  # start(stack_config, *, log_dir) -> handle with stop()
        self.log = log
        from .evidence import LogCollector

        self.logs = LogCollector(cfg, executor)

    def slo_ok(self, median: dict[str, Any]) -> bool | None:
        limits = {k: self.cfg.get(f"slo.{k}") for k in ("ttft_p99_ms", "tpot_p99_ms", "e2el_p99_ms")}
        limits = {k: v for k, v in limits.items() if isinstance(v, (int, float))}
        if not limits:
            return None
        for key, limit in limits.items():
            value = median.get(key)
            if isinstance(value, (int, float)) and value > limit:
                return False
        success = median.get("success_rate")
        if isinstance(success, (int, float)) and success < 1.0:
            return False
        return True

    def measure(
        self,
        stack_config: dict[str, Any],
        label: str,
        *,
        needs_accuracy: bool,
        out_dir: str,
    ) -> MeasurementRecord:
        """Measure one stack configuration; never raises for a failed run (the record carries the error)."""
        fp = fingerprint(stack_config)
        local_out_dir = Path(out_dir)
        out_dir = self.executor.execution_dir(out_dir)
        started = time.time()
        record = MeasurementRecord(label=label, stack_fingerprint=fp, median={}, slo_ok=None, accuracy=None)
        try:
            handle = self.launcher.start(stack_config, log_dir=out_dir)
            if self.log and handle.details:
                self.log("warmup_complete", label=label, details=handle.details)
        except ServerLaunchError as exc:
            record.error = f"launch failed: {exc}"
            record.duration_s = time.time() - started
            try:
                record.logs = self.logs.collect(local_dir=local_out_dir, primary_log=None)
            except RuntimeError as log_exc:
                record.error += f"; required log evidence failed: {log_exc}"
            if self.log:
                self.log("server_launch_failed", label=label, error=str(exc), log_tail=exc.log_tail[-2000:])
            return record
        try:
            for index in range(int(self.cfg.get("measurement.warmup_rounds", 1))):
                self.bench.run_round(f"{label}-warmup{index + 1}", stack_fingerprint=fp, out_dir=out_dir)
            rounds: list[dict[str, Any]] = []
            for index in range(int(self.cfg.get("measurement.repeats", 3))):
                metrics = self.bench.run_round(f"{label}-r{index + 1}", stack_fingerprint=fp, out_dir=out_dir)
                rounds.append(metrics.to_dict())
            record.rounds = rounds
            record.median = {}
            for key in METRIC_KEYS:
                values = [r.get(key) for r in rounds if isinstance(r.get(key), (int, float))]
                if values:
                    record.median[key] = statistics.median(values)
            record.slo_ok = self.slo_ok(record.median)
            if needs_accuracy and self.accuracy is not None:
                record.accuracy = float(self.accuracy.run(stack_fingerprint=fp, out_dir=out_dir))
        except (BenchError, AccuracyError) as exc:
            record.error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                handle.stop()
            except Exception as exc:  # noqa: BLE001 - stopping must never mask the measurement
                if self.log:
                    self.log("server_stop_failed", label=label, error=str(exc))
            try:
                record.logs = self.logs.collect(local_dir=local_out_dir, primary_log=handle.log_path)
            except RuntimeError as log_exc:
                record.error = record.error or f"required log evidence failed: {log_exc}"
        record.duration_s = time.time() - started
        if self.log:
            self.log(
                "measured",
                label=label,
                fingerprint=fp,
                primary=record.primary(str(self.cfg.get("objective.primary_metric", "output_tps"))),
                slo_ok=record.slo_ok,
                accuracy=record.accuracy,
                duration_s=round(record.duration_s, 1),
                error=record.error,
            )
        return record


def confirmation_agrees(first: MeasurementRecord, second: MeasurementRecord, reference_metric: float | None, threshold_pct: float) -> bool:
    """Whether an independent re-measurement confirms a gain above the threshold."""
    metric = "output_tps"
    for key in ("output_tps", "request_goodput", "request_tps"):
        if first.median.get(key) is not None:
            metric = key
            break
    gains = [gain_pct(r.primary(metric), reference_metric) for r in (first, second)]
    if any(g is None for g in gains):
        return False
    return all(g > threshold_pct for g in gains)  # type: ignore[operator]
