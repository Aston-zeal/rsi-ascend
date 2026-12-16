"""AutoTuneBench-inspired paired measurement protocol checks.

The checks enforce measurement discipline without imposing a gain threshold:

* readings are pre-registered with a canonical protocol digest;
* baseline and candidate arms use the same paired seeds;
* cross-run coefficient of variation must stay within the caller's frozen
  ``max_cv`` cap, otherwise the measurement is ``INCONCLUSIVE``;
* evaluator paths must stay outside the agent's writable modification surface.

This module is pure CPU: it performs no I/O, runs no command and reads no
device. Callers pass the frozen protocol and the retained readings, and no
numeric cap is hard-coded here.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Mapping

DIRECTIONS = ("minimize", "maximize")


class MeasurementProtocolError(ValueError):
    """The frozen measurement protocol is malformed or violates isolation."""


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MeasurementProtocolError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise MeasurementProtocolError(f"{name} must be a finite number")
    return number


def _nonempty_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MeasurementProtocolError(f"{name} must be a nonempty string")
    return value


def _relative_parts(path: object, name: str) -> tuple[str, ...]:
    if not isinstance(path, str) or not path or path != path.strip():
        raise MeasurementProtocolError(f"{name} must be a clean relative path")
    if "\\" in path or ":" in path or "\0" in path or path.startswith("/"):
        raise MeasurementProtocolError(f"{name} must be a clean relative POSIX path")
    parts = tuple(path.split("/"))
    if any(part in ("", ".", "..") for part in parts):
        raise MeasurementProtocolError(f"{name} must be a clean relative POSIX path")
    return parts


def _path_list(value: object, name: str) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise MeasurementProtocolError(f"{name} must be a list of relative paths")
    result = []
    for index, path in enumerate(value):
        parts = _relative_parts(path, f"{name}[{index}]")
        result.append("/".join(parts))
    if len(set(result)) != len(result):
        raise MeasurementProtocolError(f"{name} must not contain duplicate paths")
    return result


def _overlaps(one: tuple[str, ...], other: tuple[str, ...]) -> bool:
    shortest = min(len(one), len(other))
    return one[:shortest] == other[:shortest]


def validate_protocol(protocol: Mapping) -> dict:
    """Validate and normalize a frozen measurement protocol.

    Evaluator paths must not overlap any agent-writable path; an overlap raises
    :class:`MeasurementProtocolError` before any reading is assessed.
    """
    if not isinstance(protocol, Mapping):
        raise MeasurementProtocolError("protocol must be an object")
    required = {
        "schema_version",
        "experiment_id",
        "metric",
        "unit",
        "direction",
        "baseline",
        "candidate",
        "seeds",
        "max_cv",
        "evaluator_paths",
        "agent_writable_paths",
    }
    missing = sorted(required - set(protocol))
    if missing:
        raise MeasurementProtocolError(
            "protocol is missing required fields: " + ", ".join(missing)
        )
    schema_version = protocol["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise MeasurementProtocolError("protocol schema_version must be 1")
    experiment_id = _nonempty_text(protocol["experiment_id"], "experiment_id")
    metric = _nonempty_text(protocol["metric"], "metric")
    unit = _nonempty_text(protocol["unit"], "unit")
    direction = protocol["direction"]
    if direction not in DIRECTIONS:
        raise MeasurementProtocolError("direction must be 'minimize' or 'maximize'")
    baseline = _nonempty_text(protocol["baseline"], "baseline")
    candidate = _nonempty_text(protocol["candidate"], "candidate")
    if baseline == candidate:
        raise MeasurementProtocolError("baseline and candidate arms must differ")
    seeds = protocol["seeds"]
    if not isinstance(seeds, (list, tuple)) or len(seeds) < 2:
        raise MeasurementProtocolError("seeds must contain at least two paired seeds")
    normalized_seeds = []
    for seed in seeds:
        if type(seed) is not int:
            raise MeasurementProtocolError("seeds must be integers")
        normalized_seeds.append(seed)
    if len(set(normalized_seeds)) != len(normalized_seeds):
        raise MeasurementProtocolError("seeds must be unique")
    max_cv = _finite(protocol["max_cv"], "max_cv")
    if max_cv <= 0:
        raise MeasurementProtocolError("max_cv must be positive")
    evaluator_paths = _path_list(protocol["evaluator_paths"], "evaluator_paths")
    agent_paths = _path_list(protocol["agent_writable_paths"], "agent_writable_paths")
    if not evaluator_paths:
        raise MeasurementProtocolError("evaluator_paths must not be empty")
    for evaluator in evaluator_paths:
        evaluator_parts = tuple(evaluator.split("/"))
        for writable in agent_paths:
            if _overlaps(evaluator_parts, tuple(writable.split("/"))):
                raise MeasurementProtocolError(
                    "evaluator path overlaps the agent modification surface: "
                    f"{evaluator!r} vs {writable!r}"
                )
    normalized = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "metric": metric,
        "unit": unit,
        "direction": direction,
        "baseline": baseline,
        "candidate": candidate,
        "seeds": normalized_seeds,
        "max_cv": max_cv,
        "evaluator_paths": evaluator_paths,
        "agent_writable_paths": agent_paths,
    }
    for key, value in protocol.items():
        if key not in normalized:
            normalized[key] = value
    return normalized


def protocol_digest(protocol: Mapping) -> str:
    """Return the canonical SHA-256 digest of a validated protocol."""
    validated = validate_protocol(protocol)
    payload = json.dumps(
        validated, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def seal_protocol(protocol: Mapping) -> dict:
    """Return a validated protocol with its pre-registration digest attached."""
    validated = validate_protocol(protocol)
    return {"protocol": validated, "protocol_sha256": protocol_digest(validated)}


def compute_cv(values: list[float] | tuple[float, ...]) -> float:
    """Return the sample coefficient of variation (stdev / |mean|)."""
    if not isinstance(values, (list, tuple)) or len(values) < 2:
        raise MeasurementProtocolError("CV requires at least two values")
    numbers = [_finite(value, "value") for value in values]
    mean = statistics.fmean(numbers)
    deviation = statistics.stdev(numbers)
    if mean == 0:
        return 0.0 if deviation == 0 else math.inf
    cv = deviation / abs(mean)
    return cv if math.isfinite(cv) else math.inf


def _issue(code: str, message: str, severity: str = "fail") -> dict:
    return {"code": code, "message": message, "severity": severity}


def assess_readings(protocol: Mapping, readings: list[Mapping] | tuple[Mapping, ...]) -> dict:
    """Assess retained paired readings against a frozen protocol.

    ``PASS`` means the measurement is valid under the protocol, not that the
    candidate achieved a gain. Missing evidence or excessive noise is
    ``INCONCLUSIVE``; duplicate, unpaired or protocol-drifted readings are
    ``FAIL``.
    """
    validated = validate_protocol(protocol)
    digest = protocol_digest(validated)
    if not isinstance(readings, (list, tuple)):
        raise MeasurementProtocolError("readings must be a list")
    issues: list[dict] = []
    expected_seeds = set(validated["seeds"])
    arms = (validated["baseline"], validated["candidate"])
    collected: dict[tuple[str, int], float] = {}
    for index, reading in enumerate(readings):
        if not isinstance(reading, Mapping):
            issues.append(_issue("invalid_reading", f"readings[{index}] is not an object"))
            continue
        arm = reading.get("arm")
        if arm not in arms:
            issues.append(_issue("unknown_arm", f"readings[{index}] has unknown arm {arm!r}"))
            continue
        seed = reading.get("seed")
        if type(seed) is not int or seed not in expected_seeds:
            issues.append(
                _issue("unpaired_seed", f"readings[{index}] seed {seed!r} is not pre-registered")
            )
            continue
        value = reading.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(
            float(value)
        ):
            issues.append(
                _issue("invalid_metric_value", f"readings[{index}] value must be finite")
            )
            continue
        if "metric" in reading and reading["metric"] != validated["metric"]:
            issues.append(
                _issue(
                    "metric_mismatch",
                    f"readings[{index}] metric {reading['metric']!r} differs from "
                    f"{validated['metric']!r}",
                )
            )
            continue
        recorded_digest = reading.get("protocol_sha256", reading.get("protocol_digest"))
        if recorded_digest is not None and recorded_digest != digest:
            issues.append(
                _issue(
                    "preregistration_mismatch",
                    f"readings[{index}] protocol digest does not match the frozen protocol",
                )
            )
            continue
        key = (arm, seed)
        if key in collected:
            issues.append(
                _issue("duplicate_reading", f"duplicate reading for arm {arm} seed {seed}")
            )
            continue
        collected[key] = float(value)

    if issues:
        return {
            "verdict": "FAIL",
            "measurement_valid": False,
            "protocol_sha256": digest,
            "experiment_id": validated["experiment_id"],
            "metric": validated["metric"],
            "direction": validated["direction"],
            "max_cv": validated["max_cv"],
            "arms": {},
            "paired": None,
            "issues": issues,
        }

    for arm in arms:
        for seed in validated["seeds"]:
            if (arm, seed) not in collected:
                issues.append(
                    _issue("missing_reading", f"missing reading for arm {arm} seed {seed}",
                           "inconclusive")
                )
    if issues:
        return {
            "verdict": "INCONCLUSIVE",
            "measurement_valid": False,
            "protocol_sha256": digest,
            "experiment_id": validated["experiment_id"],
            "metric": validated["metric"],
            "direction": validated["direction"],
            "max_cv": validated["max_cv"],
            "arms": {},
            "paired": None,
            "issues": issues,
        }

    arm_rows = {}
    for arm in arms:
        values = [collected[(arm, seed)] for seed in validated["seeds"]]
        mean = statistics.fmean(values)
        deviation = statistics.stdev(values)
        cv = compute_cv(values)
        arm_rows[arm] = {"values": values, "mean": mean, "stdev": deviation, "cv": cv}
        if not math.isfinite(cv) or cv > validated["max_cv"]:
            issues.append(
                _issue(
                    "cross_run_cv_exceeds_cap",
                    f"arm {arm} cross-run CV {cv:.6g} exceeds frozen max_cv "
                    f"{validated['max_cv']:.6g}",
                    "inconclusive",
                )
            )

    deltas, ratios, wins = [], [], 0
    for seed in validated["seeds"]:
        base = collected[(arms[0], seed)]
        candidate = collected[(arms[1], seed)]
        deltas.append(candidate - base)
        if base != 0:
            ratios.append(candidate / base)
        if validated["direction"] == "maximize":
            wins += int(candidate > base)
        else:
            wins += int(candidate < base)
    paired = {
        "count": len(validated["seeds"]),
        "mean_delta": statistics.fmean(deltas),
        "mean_ratio": statistics.fmean(ratios) if ratios else None,
        "candidate_wins": wins,
    }
    verdict = "PASS" if not issues else "INCONCLUSIVE"
    return {
        "verdict": verdict,
        "measurement_valid": verdict == "PASS",
        "protocol_sha256": digest,
        "experiment_id": validated["experiment_id"],
        "metric": validated["metric"],
        "unit": validated["unit"],
        "direction": validated["direction"],
        "max_cv": validated["max_cv"],
        "arms": arm_rows,
        "paired": paired,
        "issues": issues,
    }
