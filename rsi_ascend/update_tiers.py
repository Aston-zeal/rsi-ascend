"""Update tiers and shortest-job-first validation scheduling.

Validation time in a session is dominated by what a change needs before it can
be measured: a serving-argument change only needs a fresh launch, a source or
operator change also needs its own verification gate, and a weights or compiled
cache refresh needs the heaviest evidence. Two planning rules keep that queue
cheap and honest:

* classify every requested change into one of three update tiers and name the
  verification gate the tier requires;
* order pending validation jobs shortest-job-first with linear aging, so cheap
  jobs are not stuck behind expensive ones and expensive ones are not starved.

This module is a pure planner. It performs no I/O, starts no process and touches
no device. ``NOMINAL_REFRESH_S`` holds the tier budgets reported by RedRSI-Serve
(arXiv:2612.18163); they are planning estimates, not measured rsi-ascend
latencies. ``requires_service_restart=True`` records the cold-path default:
the coordinator restarts the service unless ``rsi_ascend.hot_reload`` finds a
resident service that declares the capability for this change (see
``docs/hot-reload.md``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class UpdateTier(str, Enum):
    """The three update tiers with their nominal refresh budgets."""

    POLICY = "tier-1"
    CODE = "tier-2"
    WEIGHTS_CACHE = "tier-3"


#: Planning estimates from the cited source, not measurements of this harness.
NOMINAL_REFRESH_S = {
    UpdateTier.POLICY: 1.0,
    UpdateTier.CODE: 10.0,
    UpdateTier.WEIGHTS_CACHE: 30.0,
}

#: A host, scheduling or routing change must keep outputs bit-identical.
BITWISE_GATE = "bitwise"
#: A precision-sensitive change is judged against an independently computed
#: operator-contract reference, never against an eager run with a tolerance.
INDEPENDENT_REFERENCE_GATE = "independent_reference"

#: Change kinds this harness can be asked to validate.
CHANGES = frozenset({"config", "source", "operator", "weights", "compiled_cache"})

_TIER_BY_CHANGE = {
    "config": UpdateTier.POLICY,
    "source": UpdateTier.CODE,
    "operator": UpdateTier.CODE,
    "weights": UpdateTier.WEIGHTS_CACHE,
    "compiled_cache": UpdateTier.WEIGHTS_CACHE,
}


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


@dataclass(frozen=True)
class UpdatePlan:
    """The tier, budget and verification gate of one requested change."""

    change: str
    tier: UpdateTier
    nominal_refresh_s: float
    verification_gate: str
    requires_independent_reference: bool
    requires_service_restart: bool = True

    def as_dict(self) -> dict:
        return {
            "change": self.change,
            "tier": self.tier.value,
            "nominal_refresh_s": self.nominal_refresh_s,
            "verification_gate": self.verification_gate,
            "requires_independent_reference": self.requires_independent_reference,
            "requires_service_restart": self.requires_service_restart,
        }


def classify_update(change: str, *, precision_sensitive: bool = False) -> UpdatePlan:
    """Classify one requested change into its tier and verification gate.

    ``change`` is one of ``config`` (serving arguments, plugin options, environment),
    ``source`` (a framework source patch), ``operator`` (a kernel or operator
    change), ``weights`` or ``compiled_cache``. A ``config`` change is a host,
    scheduling or routing change: it keeps the strict bitwise gate and cannot be
    declared precision-sensitive.
    """
    if change not in CHANGES:
        raise ValueError(f"Unknown update change: {change!r}")
    if type(precision_sensitive) is not bool:
        raise ValueError("precision_sensitive must be a boolean")
    if change == "config" and precision_sensitive:
        raise ValueError("config updates require the strict bitwise gate")
    tier = _TIER_BY_CHANGE[change]
    independent = bool(precision_sensitive)
    return UpdatePlan(
        change=change,
        tier=tier,
        nominal_refresh_s=NOMINAL_REFRESH_S[tier],
        verification_gate=INDEPENDENT_REFERENCE_GATE if independent else BITWISE_GATE,
        requires_independent_reference=independent,
    )


@dataclass(frozen=True)
class ValidationJob:
    """One queued validation task with its estimated device time."""

    job_id: str
    estimated_seconds: float
    submitted_at: float
    tier: UpdateTier | None = None


class SJFValidationScheduler:
    """Deterministic shortest-job-first validation queue with linear aging.

    A queued job's effective priority is
    ``max(0, estimated_seconds - aging_per_second * waited_seconds)``. Lower
    values run first; ties use submission time and then submission order. Linear
    aging promotes a waiting long job until it reaches zero priority, at which
    point starved jobs are served oldest-first, so the queue keeps the SJF
    benefit without postponing long validations indefinitely.

    Callers supply their own estimates (for example ``Budget.expected_cost_s``);
    the scheduler never reads a device or measures elapsed time.
    """

    def __init__(self, *, aging_per_second: float = 0.05) -> None:
        aging = _finite(aging_per_second, "aging_per_second")
        if aging < 0:
            raise ValueError("aging_per_second must be nonnegative")
        self.aging_per_second = aging
        self._pending: list[tuple[ValidationJob, int]] = []
        self._seen: set[str] = set()
        self._sequence = 0

    def submit(
        self,
        job_id: str,
        estimated_seconds: float,
        now: float,
        *,
        tier: UpdateTier | None = None,
    ) -> ValidationJob:
        """Add one job to the queue and return its immutable descriptor."""
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job_id must be a nonempty string")
        if job_id in self._seen:
            raise ValueError(f"Duplicate validation job: {job_id}")
        estimate = _finite(estimated_seconds, "estimated_seconds")
        if estimate <= 0:
            raise ValueError("estimated_seconds must be positive")
        submitted = _finite(now, "now")
        if tier is not None and not isinstance(tier, UpdateTier):
            raise ValueError("tier must be an UpdateTier or None")
        job = ValidationJob(
            job_id=job_id,
            estimated_seconds=estimate,
            submitted_at=submitted,
            tier=tier,
        )
        self._pending.append((job, self._sequence))
        self._sequence += 1
        self._seen.add(job_id)
        return job

    def submit_plan(
        self,
        job_id: str,
        plan: UpdatePlan,
        now: float,
        *,
        estimated_seconds: float | None = None,
    ) -> ValidationJob:
        """Submit a classified change, defaulting to its tier's nominal budget."""
        if not isinstance(plan, UpdatePlan):
            raise ValueError("plan must be an UpdatePlan")
        estimate = plan.nominal_refresh_s if estimated_seconds is None else estimated_seconds
        return self.submit(job_id, estimate, now, tier=plan.tier)

    @property
    def pending(self) -> tuple[ValidationJob, ...]:
        return tuple(job for job, _ in self._pending)

    def __len__(self) -> int:
        return len(self._pending)

    def priority(self, job: ValidationJob, now: float) -> float:
        """Return the linearly aged SJF priority at ``now``."""
        if not isinstance(job, ValidationJob):
            raise ValueError("job must be a ValidationJob")
        current = _finite(now, "now")
        waited = max(0.0, current - job.submitted_at)
        return max(0.0, job.estimated_seconds - self.aging_per_second * waited)

    def _ordered(self, now: float) -> list[tuple[ValidationJob, int]]:
        return sorted(
            self._pending,
            key=lambda item: (
                self.priority(item[0], now),
                item[0].submitted_at,
                item[1],
            ),
        )

    def peek_next(self, now: float) -> ValidationJob | None:
        """Return the next job without removing it."""
        current = _finite(now, "now")
        ordered = self._ordered(current)
        return ordered[0][0] if ordered else None

    def pop_next(self, now: float) -> ValidationJob | None:
        """Remove and return the next job, or ``None`` when the queue is empty."""
        current = _finite(now, "now")
        ordered = self._ordered(current)
        if not ordered:
            return None
        job, sequence = ordered[0]
        self._pending.remove((job, sequence))
        return job

    def schedule(self, now: float) -> tuple[ValidationJob, ...]:
        """Return the queue order at a frozen ``now`` without consuming jobs."""
        current = _finite(now, "now")
        return tuple(job for job, _ in self._ordered(current))
