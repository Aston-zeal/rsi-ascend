"""Session state: the single source of truth for one run.

Every orchestration turn is rebuilt from this state (never from a transcript),
and every transition is a pure function of it, so an interrupted session can be
resumed and replays to the same decisions.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .util import write_json_atomic

PHASES = ("PRELUDE", "ENABLEMENT", "FRAMEWORK", "KERNEL", "SWEEP", "CYCLE_END", "CLOSE")

# Verdicts a measured candidate can receive.
KEEP = "KEEP"  # gain above the threshold: becomes the new baseline for the stack
STACK = "STACK"  # inside the noise band and not regressing: carried, validated with the stack
REVERT = "REVERT"  # regression, SLO or accuracy failure, or inconclusive after re-measurement

STATUS_VALUES = (KEEP, STACK, REVERT, "ERROR", "DENIED", "INFO")


@dataclass
class MeasurementRecord:
    """One coordinator-owned measurement of a stack configuration."""

    label: str
    stack_fingerprint: str
    median: dict[str, Any]
    slo_ok: bool | None
    accuracy: float | None
    rounds: list[dict[str, Any]] = field(default_factory=list)
    duration_s: float = 0.0
    unix: float | None = None
    error: str | None = None
    logs: dict[str, Any] | None = None  # local log-evidence index from LogCollector
    runtime_digests: dict[str, str] = field(default_factory=dict, kw_only=True)
    hot_reload: dict[str, Any] | None = None  # how the service for this measurement was obtained
    accuracy_details: dict[str, float] | None = None

    def primary(self, metric: str) -> float | None:
        value = self.median.get(metric)
        return float(value) if isinstance(value, (int, float)) else None


@dataclass
class StackStep:
    """An accepted change on top of the previous accepted stack."""

    name: str
    lever: str
    change: dict[str, Any]
    fingerprint: str
    verdict: str
    gain_pct: float
    measurement: MeasurementRecord | None = None
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class AttemptRecord:
    """What happened to one intent the agent proposed."""

    id: str
    cycle: int
    phase: str
    intent_type: str
    name: str
    status: str
    reason: str
    lever: str | None = None
    gain_pct: float | None = None
    rule: str | None = None
    fingerprint: str | None = None
    candidate: MeasurementRecord | None = None
    performance_rejected: bool = field(default=False, kw_only=True)
    unix: float | None = None


def _measurement(data: dict | None) -> MeasurementRecord | None:
    if not data:
        return None
    known = {f.name for f in MeasurementRecord.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    return MeasurementRecord(**{k: v for k, v in data.items() if k in known})


def _measurement_out(record: MeasurementRecord | None) -> dict | None:
    return asdict(record) if record else None


@dataclass
class SessionState:
    session_id: str
    created_unix: float
    budget_minutes: int
    phase: str = "PRELUDE"
    phase_started_unix: float = field(default_factory=time.time)
    cycle: int = 1
    elapsed_charged_sec: float = 0.0
    stop_reason: str | None = None
    identity: dict[str, str] = field(default_factory=dict)
    baseline: dict | None = None
    baseline_accuracy: float | None = None
    baseline_accuracy_details: dict[str, float] | None = None
    stack: list[StackStep] = field(default_factory=list)
    current_metric: float | None = None
    current_accuracy: float | None = None
    current_accuracy_details: dict[str, float] | None = None
    current_record: dict | None = None  # measurement of the current validated stack
    attempts: list[AttemptRecord] = field(default_factory=list)
    profile: dict[str, Any] | None = None
    kb_hit: dict[str, Any] | None = None
    memory: dict[str, Any] = field(default_factory=dict)
    inbox: list[dict[str, Any]] = field(default_factory=list)
    counters: dict[str, Any] = field(default_factory=dict)
    cycles: list[dict[str, Any]] = field(default_factory=list)
    host: dict[str, Any] = field(default_factory=dict)
    phase_history: list[dict[str, Any]] = field(default_factory=list)

    # ----- records -----------------------------------------------------------------
    @property
    def baseline_record(self) -> MeasurementRecord | None:
        return _measurement(self.baseline)

    def next_attempt_id(self) -> str:
        return f"c{self.cycle}-{len(self.attempts) + 1:03d}"

    def record(self, attempt: AttemptRecord) -> None:
        attempt.unix = attempt.unix or time.time()
        self.attempts.append(attempt)

    def post(self, kind: str, **fields: Any) -> None:
        """Queue an observation for the agent's next turn."""
        self.inbox.append({"kind": kind, "unix": time.time(), **fields})

    def drain_inbox(self) -> list[dict[str, Any]]:
        messages, self.inbox = self.inbox, []
        return messages

    def counter(self, name: str) -> int:
        return int(self.counters.get(name, 0))

    def bump(self, name: str, delta: int = 1) -> int:
        self.counters[name] = self.counter(name) + delta
        return int(self.counters[name])

    def current_fingerprint(self) -> str:
        if self.stack:
            return self.stack[-1].fingerprint
        record = self.baseline_record
        return record.stack_fingerprint if record else "stock"

    def fingerprints_tried(self) -> dict[str, str]:
        """Map from candidate fingerprint to the status it received."""
        tried: dict[str, str] = {}
        for attempt in self.attempts:
            if attempt.fingerprint and attempt.status != "ERROR":
                tried[attempt.fingerprint] = attempt.status
        return tried

    def levers_used(self) -> list[str]:
        return [step.lever for step in self.stack]

    # ----- transitions -------------------------------------------------------------
    def enter_phase(self, phase: str, reason: str = "") -> None:
        now = time.time()
        if self.phase_history and self.phase_history[-1]["phase"] == self.phase and not self.phase_history[-1].get("ended"):
            self.phase_history[-1]["ended"] = now
            self.phase_history[-1]["duration_s"] = now - self.phase_history[-1]["started"]
        self.phase_history.append({"phase": phase, "started": now, "reason": reason, "cycle": self.cycle})
        self.phase = phase
        self.phase_started_unix = now

    def charge_time(self, seconds: float) -> None:
        self.elapsed_charged_sec += max(0.0, seconds)

    # ----- persistence -------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionState":
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        state = cls(**{k: v for k, v in data.items() if k in known})
        state.stack = [
            StackStep(
                **{**step, "measurement": _measurement(step.get("measurement"))}
            )
            for step in state.stack
        ]
        state.attempts = [
            AttemptRecord(**{**att, "candidate": _measurement(att.get("candidate"))}) for att in state.attempts
        ]
        return state

    def save(self, path: Path | str) -> None:
        write_json_atomic(path, self.to_dict())


def load_state(path: Path | str) -> SessionState:
    with open(path, "r", encoding="utf-8") as handle:
        return SessionState.from_dict(json.load(handle))


class EventLog:
    """Append-only JSONL log of everything the coordinator did."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        self._seq += 1

    def append(self, event: str, **fields: Any) -> dict[str, Any]:
        self._seq += 1
        row = {"seq": self._seq, "unix": time.time(), "event": event, **fields}
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return row
