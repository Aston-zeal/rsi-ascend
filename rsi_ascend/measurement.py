"""Coordinator-owned measurement: the only source of performance numbers in a session.

A number the agent reports is never a measurement. The coordinator starts the
server for a stack configuration, runs the benchmark itself, applies the SLO
and accuracy gates, and only then decides whether a candidate stays.
"""

from __future__ import annotations

import copy
import math
import json
import re
import statistics
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

from .config import Config
from .executor import ExecError, Executor
from .hot_reload import ChangePlan, HotReloadError, HotReloadSession
from .state import KEEP, REVERT, STACK, MeasurementRecord
from .util import fingerprint, write_json_atomic

METRIC_KEYS = (
    "output_tps",
    "request_tps",
    "qps_per_card",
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
    qps_per_card: float | None = None
    pd_stages: dict[str, Any] | None = None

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
    performance_rejected: bool = False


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


def gain_pct(value: float | None, reference: float | None, *, metric: str = "output_tps") -> float | None:
    if value is None or reference is None or reference <= 0:
        return None
    direction = -1 if metric == "tpot_avg_ms" else 1
    return direction * (value - reference) / reference * 100.0


def _normalize_accuracy_details(scores: Mapping[Any, Any]) -> dict[str, float]:
    """Convert suite scores to finite floats without ever coercing the mapping itself."""
    normalized: dict[str, float] = {}
    for benchmark, value in scores.items():
        name = str(benchmark)
        if isinstance(value, bool):
            raise AccuracyError(f"accuracy benchmark {name!r} returned a non-numeric score")
        try:
            score = float(value)
        except (TypeError, ValueError) as exc:
            raise AccuracyError(f"accuracy benchmark {name!r} returned a non-numeric score") from exc
        if not math.isfinite(score):
            raise AccuracyError(f"accuracy benchmark {name!r} returned a non-finite score")
        normalized[name] = score
    return normalized


def accuracy_suite_benchmarks(cfg: Config) -> tuple[str, ...]:
    """Expected benchmark names when the enabled accuracy configuration declares a suite."""
    if not cfg.get("objective.accuracy.enabled", True):
        return ()
    commands = cfg.get("objective.accuracy.commands")
    if not isinstance(commands, dict):
        return ()
    return tuple(str(name) for name in commands)


def accuracy_suite_problem(
    cfg: Config,
    candidate: Mapping[str, float] | None,
    reference: Mapping[str, float] | None,
    *,
    required: bool,
) -> str | None:
    """Return the first suite-gate failure, or ``None`` when every required benchmark passes."""
    expected = accuracy_suite_benchmarks(cfg)
    if not expected:
        return None
    if candidate is None:
        return "accuracy gate required but no accuracy suite was measured" if required else None
    tolerances = cfg.get("objective.accuracy.tolerances")
    if not isinstance(tolerances, dict):
        tolerances = {}
    default_tolerance = cfg.get("objective.accuracy.tolerance", 0.05)
    for benchmark in expected:
        if reference is None or benchmark not in reference:
            return f"accuracy baseline is missing benchmark {benchmark!r}"
        if benchmark not in candidate:
            if required:
                return f"accuracy gate required but benchmark {benchmark!r} was not measured"
            continue
        configured_tolerance = tolerances.get(benchmark)
        if configured_tolerance is None:
            configured_tolerance = default_tolerance
        tolerance = float(configured_tolerance)
        drop = reference[benchmark] - candidate[benchmark]
        if drop > tolerance:
            return f"accuracy benchmark {benchmark!r} dropped by {drop:.3f} (tolerance {tolerance:.3f})"
    return None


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


SLO_METRICS = {
    "ttft_p99_ms": "ttft_p99_ms",
    "tpot_p99_ms": "tpot_p99_ms",
    "e2el_p99_ms": "e2el_p99_ms",
    "ttft_p50_ms": "ttft_p50_ms",
    "tpot_avg_ms": "tpot_avg_ms",
    "min_qps_per_card": "qps_per_card",
}


def _incremental_performance(
    cfg: Config, candidate: MeasurementRecord, reference: MeasurementRecord | None, policy_gain: float, cycle: int, *, primary_only: bool = False,
) -> Decision:
    for row in candidate.rounds or [candidate.median]:
        if row.get("success_rate") != 1.0:
            return Decision(REVERT, policy_gain, "every benchmark round must complete all requests successfully")
    if reference is None:
        return Decision(REVERT, policy_gain, "incremental tuning requires a measured reference")
    required_qps = cfg.get("objective.min_round_qps_per_card")
    if required_qps is not None:
        if not candidate.rounds:
            return Decision(REVERT, policy_gain, "per-round QPS gate requires individual rounds")
        for row in candidate.rounds:
            qps = row.get("qps_per_card")
            if not isinstance(qps, (int, float)) or not math.isfinite(qps) or qps < required_qps:
                return Decision(REVERT, policy_gain, f"a measured round missed {required_qps:g} completed QPS per physical card")
    if not primary_only and candidate.slo_ok is True and reference.slo_ok is False:
        return Decision(KEEP, policy_gain, "all final business SLOs are met")
    primary = str(cfg.get("objective.primary_metric", "output_tps"))
    directions = {primary: -1 if primary == "tpot_avg_ms" else 1}
    for limit, metric in SLO_METRICS.items():
        if isinstance(cfg.get(f"slo.{limit}"), (int, float)):
            directions[metric] = 1 if limit == "min_qps_per_card" else -1
    noise = float(cfg.get("measurement.noise_pct", 3.0))
    threshold = keep_threshold_pct(cfg, cycle)
    ttft_limit = cfg.get("slo.ttft_p50_ms")
    if ttft_limit is not None:
        previous = reference.median.get("ttft_p50_ms")
        current = candidate.median.get("ttft_p50_ms")
        if isinstance(previous, (float, int)) and previous < ttft_limit and isinstance(current, (float, int)) and current >= ttft_limit:
            return Decision(REVERT, policy_gain, "previously satisfied TTFT p50 limit would be violated")
    improvements = []
    for metric, direction in directions.items():
        value = candidate.median.get(metric)
        baseline = reference.median.get(metric)
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (value, baseline)):
            return Decision(REVERT, policy_gain, f"incremental comparison is missing a valid `{metric}`")
        gain = gain_pct(value, baseline)
        if gain is None:
            return Decision(REVERT, policy_gain, f"incremental comparison needs a positive reference for `{metric}`")
        improvement = direction * gain
        if improvement < -noise:
            return Decision(REVERT, policy_gain, f"`{metric}` regressed by {-improvement:.2f}% beyond the {noise:g}% noise band", performance_rejected=True)
        if improvement > threshold and (improvement > noise or _rounds_overlap(candidate, reference, metric) is False):
            if primary_only and metric != primary:
                continue
            improvements.append(f"`{metric}` improved by {improvement:.2f}%")
    if improvements:
        return Decision(KEEP, policy_gain, ", ".join(improvements))
    return Decision(REVERT, policy_gain, "no target metric showed a measurable improvement", performance_rejected=True)


def decide(
    cfg: Config,
    candidate: MeasurementRecord,
    *,
    reference_metric: float | None,
    reference_record: MeasurementRecord | None,
    reference_accuracy: float | None,
    cycle: int,
    accuracy_required: bool = False,
    primary_only: bool = False,
    reference_accuracy_details: dict[str, float] | None = None,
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
    gain = gain_pct(value, reference_metric, metric=metric)
    if gain is None:
        return Decision(REVERT, 0.0, f"primary metric `{metric}` is missing from the measurement")

    if reference_record and reference_record.runtime_digests.get("workload") != candidate.runtime_digests.get("workload"):
        return Decision(REVERT, gain, "runtime workload digest differs from the measured reference")
    incremental = cfg.get("objective.incremental_improvement", False)
    if candidate.slo_ok is False and not incremental:
        return Decision(REVERT, gain, "SLO violated (latency target or request success)")
    tolerance = float(cfg.get("objective.accuracy.tolerance", 0.05))
    suite_problem = accuracy_suite_problem(
        cfg,
        candidate.accuracy_details,
        reference_accuracy_details,
        required=True,
    )
    if suite_problem is not None:
        return Decision(REVERT, gain, suite_problem)
    if cfg.get("objective.accuracy.enabled", True) and reference_accuracy is not None:
        if candidate.accuracy is None and accuracy_required:
            return Decision(REVERT, gain, "accuracy gate required but no accuracy was measured")
        if candidate.accuracy is not None and reference_accuracy - candidate.accuracy > tolerance:
            return Decision(
                REVERT,
                gain,
                f"accuracy dropped by {reference_accuracy - candidate.accuracy:.3f} (tolerance {tolerance:.3f})",
            )

    if primary_only:
        for suite in ("gpqa", "mme"):
            baseline = (reference_accuracy_details or {}).get(suite)
            control_scores = reference_record.accuracy_details if reference_record else None
            control = (control_scores or {}).get(suite)
            after = (candidate.accuracy_details or {}).get(suite)
            if any(value is None or not math.isfinite(value) for value in (baseline, control, after)):
                return Decision(REVERT, gain, f"MTP comparison lacks a finite {suite} score")
            if after < max(baseline, control):
                return Decision(REVERT, gain, f"MTP {suite} score {after:g} below baseline {baseline:g} or control {control:g}")
        limit = cfg.get("slo.ttft_p50_ms")
        if limit is not None and candidate.median.get("ttft_p50_ms", math.inf) >= limit:
            return Decision(REVERT, gain, "MTP candidate misses TTFT p50 target")
    if incremental:
        return _incremental_performance(cfg, candidate, reference_record, gain, cycle, primary_only=primary_only)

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
        self.accuracy = accuracy  # run(*, stack_fingerprint, out_dir) -> float | dict[str, float], or None
        self.launcher = launcher  # start(stack_config, *, log_dir) -> handle with stop()
        self.log = log
        from .evidence import LogCollector

        self.logs = LogCollector(cfg, executor)
        self.hot_reload: HotReloadSession | None = (
            HotReloadSession(cfg, executor) if cfg.get("hot_reload.enabled", False) else None
        )
        self._resident_handle: Any | None = None
        self._resident_config: dict[str, Any] | None = None

    # ----- resident service ---------------------------------------------------------------
    def _drop_resident(self) -> None:
        handle, self._resident_handle, self._resident_config = self._resident_handle, None, None
        if handle is not None:
            try:
                handle.stop()
            except Exception:  # noqa: BLE001 - stopping must never mask the measurement
                pass

    def _acquire(self, stack_config: dict[str, Any], out_dir: str) -> tuple[Any, dict[str, Any] | None]:
        """Return the service for ``stack_config`` and how it was obtained."""
        if self.hot_reload is None:
            return self.launcher.start(stack_config, log_dir=out_dir), None
        resident_root = ((self._resident_config or {}).get("env") or {}).get("PYTHONPATH")
        candidate_root = (stack_config.get("env") or {}).get("PYTHONPATH")
        try:
            plan = self.hot_reload.plan(
                self._resident_config, stack_config,
                resident_root=resident_root, candidate_root=candidate_root,
            )
        except HotReloadError as exc:
            plan = ChangePlan("cold", reason=f"hot-update planning failed: {exc}")
        if plan.kind != "cold" and self._resident_handle is not None:
            try:
                activation = self.hot_reload.apply(plan)
            except HotReloadError as exc:
                plan = ChangePlan("cold", reason=f"hot update failed: {exc}")
            else:
                self._resident_config = copy.deepcopy(stack_config)
                return self._resident_handle, activation.as_dict()
        self._drop_resident()
        handle = self.launcher.start(stack_config, log_dir=out_dir)
        self._resident_handle, self._resident_config = handle, copy.deepcopy(stack_config)
        return handle, {"kind": "cold", "reason": plan.reason}

    def _with_qps_per_card(self, metrics: BenchMetrics) -> BenchMetrics:
        """Derive service throughput per card only from the explicit PD card count."""
        total_cards = self.cfg.get("server.total_cards")
        if (
            metrics.request_tps is not None
            and isinstance(total_cards, int)
            and not isinstance(total_cards, bool)
            and total_cards > 0
        ):
            return replace(metrics, qps_per_card=metrics.request_tps / total_cards)
        return metrics

    def slo_ok(self, median: dict[str, Any]) -> bool | None:
        limits = {k: self.cfg.get(f"slo.{k}") for k in SLO_METRICS}
        limits = {k: v for k, v in limits.items() if isinstance(v, (int, float))}
        if not limits:
            return None
        for key, limit in limits.items():
            metric = SLO_METRICS[key]
            value = median.get(metric)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                return False
            if key == "min_qps_per_card":
                if value < limit:
                    return False
            elif key in ("ttft_p50_ms", "tpot_avg_ms"):
                if value >= limit:
                    return False
            elif value > limit:
                return False
        success = median.get("success_rate")
        if isinstance(success, (int, float)) and success < 1.0:
            return False
        return True

    def _runtime_digests(self):
        digests = {}
        for component, command in self.cfg.get("evidence.identity_commands", {}).items():
            try:
                result = self.executor.run(command, timeout_s=120)
            except (OSError, ExecError) as exc:
                raise BenchError(f"could not collect runtime digest for {component}") from exc
            digest = result.stdout.strip().lower()
            if not result.ok or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise BenchError(f"identity command for {component} must return a single SHA-256 digest")
            digests[component] = digest
        return digests

    def _verify_runtime(self, expected):
        actual = self._runtime_digests()
        for component, digest in expected.items():
            if actual.get(component) != digest:
                raise BenchError(f"runtime digest for {component} changed during measurement")

    def measure(
        self,
        stack_config: dict[str, Any],
        label: str,
        *,
        needs_accuracy: bool,
        out_dir: str,
        resume_key: str | None = None,
    ) -> MeasurementRecord:
        """Measure one stack configuration; never raises for a failed run (the record carries the error)."""
        fp = fingerprint(stack_config)
        local_out_dir = Path(out_dir)
        out_dir = self.executor.execution_dir(out_dir)
        started = time.time()
        record = MeasurementRecord(label=label, stack_fingerprint=fp, median={}, slo_ok=None, accuracy=None)
        try:
            handle, activation = self._acquire(stack_config, out_dir)
            record.hot_reload = activation
            if self.log and handle.details:
                self.log("warmup_complete", label=label, details=handle.details)
        except ServerLaunchError as exc:
            self._drop_resident()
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
            record.runtime_digests = self._runtime_digests()
            for index in range(int(self.cfg.get("measurement.warmup_rounds", 1))):
                metrics = self.bench.run_round(f"{label}-warmup{index + 1}", stack_fingerprint=fp, out_dir=out_dir)
                self._with_qps_per_card(metrics)
            rounds: list[dict[str, Any]] = []
            repeats = int(self.cfg.get("measurement.repeats", 3))
            checkpoint = local_out_dir / "completed-rounds.json"
            identity = fingerprint([resume_key, label, fp, record.runtime_digests, repeats])
            if resume_key and checkpoint.exists():
                saved = json.loads(checkpoint.read_bytes())
                if saved.get("identity") != identity or len(saved["rounds"]) > repeats:
                    raise BenchError("saved measurement rounds belong to a different runtime or experiment")
                if saved.get("verified_after_each_round") is True:
                    rounds = saved["rounds"]
            for index in range(len(rounds), repeats):
                metrics = self.bench.run_round(f"{label}-r{index + 1}", stack_fingerprint=fp, out_dir=out_dir)
                metrics = self._with_qps_per_card(metrics)
                rounds.append(metrics.to_dict())
                if resume_key:
                    self._verify_runtime(record.runtime_digests)
                    write_json_atomic(checkpoint, {"identity": identity, "rounds": rounds,
                                                   "verified_after_each_round": True})
            record.rounds = rounds
            record.median = {}
            for key in METRIC_KEYS:
                values = [r.get(key) for r in rounds if isinstance(r.get(key), (int, float))]
                if values:
                    record.median[key] = statistics.median(values)
            record.slo_ok = self.slo_ok(record.median)
            floor = self.cfg.get("objective.min_round_qps_per_card")
            if floor is not None and any(not isinstance(r.get("qps_per_card"), (int, float)) or not r["qps_per_card"] >= floor for r in rounds):
                record.slo_ok = False
            reject_by_slo = (
                record.slo_ok is False and label != "baseline"
                and not self.cfg.get("objective.incremental_improvement", False)
                and self.cfg.get("objective.accuracy.skip_when_slo_fails", False)
            )
            if needs_accuracy and reject_by_slo:
                if self.log:
                    self.log("accuracy_skipped", label=label, reason="candidate failed a performance gate")
            elif needs_accuracy and self.accuracy is not None:
                accuracy_result = self.accuracy.run(stack_fingerprint=fp, out_dir=out_dir)
                if isinstance(accuracy_result, Mapping):
                    record.accuracy_details = _normalize_accuracy_details(accuracy_result)
                    record.accuracy = None
                else:
                    record.accuracy = float(accuracy_result)
            if resume_key and needs_accuracy:
                self._verify_runtime(record.runtime_digests)
        except (BenchError, AccuracyError) as exc:
            record.error = f"{type(exc).__name__}: {exc}"
        finally:
            if handle is self._resident_handle and not record.error:
                pass  # the resident service stays up for the next candidate
            elif handle is self._resident_handle:
                self._drop_resident()
            else:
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
                accuracy_details=record.accuracy_details,
                hot_reload=record.hot_reload,
                duration_s=round(record.duration_s, 1),
                error=record.error,
            )
        return record


def confirmation_agrees(first: MeasurementRecord, second: MeasurementRecord, reference_metric: float | None, threshold_pct: float, *, metric: str) -> bool:
    """Whether an independent re-measurement confirms a gain above the threshold."""
    if second.error or second.slo_ok is False or first.runtime_digests != second.runtime_digests:
        return False
    gains = [gain_pct(r.primary(metric), reference_metric, metric=metric) for r in (first, second)]
    if any(g is None for g in gains):
        return False
    return all(g > threshold_pct for g in gains)  # type: ignore[operator]
