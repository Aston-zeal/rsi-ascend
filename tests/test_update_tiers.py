"""Update tiers and the shortest-job-first validation queue (offline)."""

import pytest

from rsi_ascend.update_tiers import (
    BITWISE_GATE,
    INDEPENDENT_REFERENCE_GATE,
    NOMINAL_REFRESH_S,
    SJFValidationScheduler,
    UpdatePlan,
    UpdateTier,
    classify_update,
)


@pytest.mark.parametrize(
    ("change", "tier", "seconds", "gate"),
    [
        ("config", UpdateTier.POLICY, 1.0, BITWISE_GATE),
        ("source", UpdateTier.CODE, 10.0, BITWISE_GATE),
        ("operator", UpdateTier.CODE, 10.0, BITWISE_GATE),
        ("weights", UpdateTier.WEIGHTS_CACHE, 30.0, BITWISE_GATE),
        ("compiled_cache", UpdateTier.WEIGHTS_CACHE, 30.0, BITWISE_GATE),
    ],
)
def test_classifies_the_three_update_tiers(change, tier, seconds, gate):
    plan = classify_update(change)
    assert plan.tier is tier
    assert plan.nominal_refresh_s == seconds == NOMINAL_REFRESH_S[tier]
    assert plan.verification_gate == gate
    assert plan.requires_independent_reference is False
    assert plan.requires_service_restart is True


def test_precision_sensitive_changes_use_the_independent_reference_gate():
    plan = classify_update("operator", precision_sensitive=True)
    assert plan.tier is UpdateTier.CODE
    assert plan.requires_independent_reference is True
    assert plan.verification_gate == INDEPENDENT_REFERENCE_GATE
    assert plan.as_dict() == {
        "change": "operator",
        "tier": "tier-2",
        "nominal_refresh_s": 10.0,
        "verification_gate": INDEPENDENT_REFERENCE_GATE,
        "requires_independent_reference": True,
        "requires_service_restart": True,
    }
    weights = classify_update("weights", precision_sensitive=True)
    assert weights.tier is UpdateTier.WEIGHTS_CACHE
    assert weights.requires_independent_reference is True


@pytest.mark.parametrize("change", ["", "host", "STATIC_KERNEL", None])
def test_rejects_unknown_change(change):
    with pytest.raises(ValueError, match="Unknown update change"):
        classify_update(change)


@pytest.mark.parametrize(("change", "kwargs"), [
    ("config", {"precision_sensitive": True}),
    ("source", {"precision_sensitive": 1}),
    ("operator", {"precision_sensitive": "yes"}),
])
def test_rejects_invalid_update_flags(change, kwargs):
    with pytest.raises(ValueError):
        classify_update(change, **kwargs)


def test_sjf_prefers_shortest_and_ties_follow_submission_order():
    scheduler = SJFValidationScheduler(aging_per_second=0)
    scheduler.submit("long", 30.0, 0.0)
    scheduler.submit("short-a", 2.0, 1.0)
    scheduler.submit("short-b", 2.0, 1.0)
    scheduler.submit("medium", 10.0, 1.0)
    assert [job.job_id for job in scheduler.schedule(1.0)] == [
        "short-a", "short-b", "medium", "long",
    ]
    assert scheduler.peek_next(1.0).job_id == "short-a"
    assert len(scheduler) == 4
    order = [scheduler.pop_next(1.0).job_id for _ in range(4)]
    assert order == ["short-a", "short-b", "medium", "long"]
    assert scheduler.pop_next(1.0) is None
    assert scheduler.pending == ()


def test_linear_aging_prevents_starvation_and_clamps_at_zero():
    scheduler = SJFValidationScheduler(aging_per_second=0.5)
    long_job = scheduler.submit("long", 30.0, 0.0)
    scheduler.submit("short", 2.0, 10.0)
    # At t=10 the short job has priority 2 and the long job 25.
    assert scheduler.peek_next(10.0).job_id == "short"
    # At t=60 the long job's effective priority is max(0, 30 - 30) = 0.
    assert scheduler.priority(long_job, 60.0) == 0.0
    scheduler.submit("new-short", 1.0, 60.0)
    # Starved jobs are now served oldest-first ahead of the fresh short job.
    assert scheduler.peek_next(60.0).job_id == "long"
    assert [job.job_id for job in scheduler.schedule(60.0)] == [
        "long", "short", "new-short",
    ]


def test_submit_plan_uses_tier_nominal_estimate_and_can_override():
    plan = classify_update("source")
    assert isinstance(plan, UpdatePlan)
    scheduler = SJFValidationScheduler()
    job = scheduler.submit_plan("source-patch", plan, 5.0)
    assert job.tier is UpdateTier.CODE
    assert job.estimated_seconds == 10.0
    other = scheduler.submit_plan("cache-refresh", classify_update("compiled_cache"),
                                  5.0, estimated_seconds=4.0)
    assert other.tier is UpdateTier.WEIGHTS_CACHE
    assert other.estimated_seconds == 4.0
    assert scheduler.peek_next(5.0).job_id == "cache-refresh"


@pytest.mark.parametrize("aging", [-0.1, float("nan"), float("inf"), True, "0.1"])
def test_rejects_invalid_aging(aging):
    with pytest.raises(ValueError, match="aging_per_second"):
        SJFValidationScheduler(aging_per_second=aging)


@pytest.mark.parametrize("estimate", [0, -1, float("nan"), float("inf"), True, "2"])
def test_rejects_invalid_estimates(estimate):
    scheduler = SJFValidationScheduler()
    with pytest.raises(ValueError):
        scheduler.submit("job", estimate, 0.0)


@pytest.mark.parametrize("job_id", ["", "   ", None, 1])
def test_rejects_invalid_job_ids(job_id):
    scheduler = SJFValidationScheduler()
    with pytest.raises(ValueError):
        scheduler.submit(job_id, 1.0, 0.0)


def test_rejects_duplicate_jobs_and_invalid_tier_or_plan():
    scheduler = SJFValidationScheduler()
    scheduler.submit("job", 1.0, 0.0)
    with pytest.raises(ValueError, match="Duplicate"):
        scheduler.submit("job", 1.0, 1.0)
    with pytest.raises(ValueError, match="tier"):
        scheduler.submit("other", 1.0, 1.0, tier="tier-2")
    with pytest.raises(ValueError, match="UpdatePlan"):
        scheduler.submit_plan("other", object(), 1.0)
    with pytest.raises(ValueError, match="ValidationJob"):
        scheduler.priority(object(), 0.0)


@pytest.mark.parametrize("now", [float("nan"), float("inf"), -float("inf"), True, "1"])
def test_rejects_invalid_clock_reads(now):
    scheduler = SJFValidationScheduler()
    scheduler.submit("job", 1.0, 0.0)
    with pytest.raises(ValueError):
        scheduler.peek_next(now)
    with pytest.raises(ValueError):
        scheduler.pop_next(now)
    with pytest.raises(ValueError):
        scheduler.schedule(now)
