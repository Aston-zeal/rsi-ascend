"""AutoTuneBench-style measurement protocol checks (offline)."""

import math

import pytest

from rsi_ascend import measurement_protocol as protocol


def make_protocol(**updates):
    value = {
        "schema_version": 1,
        "experiment_id": "exp-1",
        "metric": "output_throughput",
        "unit": "tokens/s",
        "direction": "maximize",
        "baseline": "base",
        "candidate": "cand",
        "seeds": [11, 22],
        "max_cv": 0.05,
        "evaluator_paths": ["grader/score.py"],
        "agent_writable_paths": ["src/engine"],
    }
    value.update(updates)
    return value


def readings(base=(100.0, 101.0), cand=(110.0, 112.0), **extra):
    result = []
    for index, (base_value, cand_value) in enumerate(zip(base, cand)):
        seed = 11 if index == 0 else 22
        result.append({"arm": "base", "seed": seed, "value": base_value, **extra})
        result.append({"arm": "cand", "seed": seed, "value": cand_value, **extra})
    return result


def test_validate_normalizes_and_digest_is_deterministic():
    validated = protocol.validate_protocol(make_protocol())
    assert validated["seeds"] == [11, 22]
    digest = protocol.protocol_digest(make_protocol())
    assert len(digest) == 64
    assert digest == protocol.protocol_digest(make_protocol())
    assert digest != protocol.protocol_digest(make_protocol(metric="ttft_ms"))
    sealed = protocol.seal_protocol(make_protocol())
    assert sealed["protocol_sha256"] == digest
    assert sealed["protocol"]["metric"] == "output_throughput"


@pytest.mark.parametrize("updates", [
    {"schema_version": True},
    {"schema_version": 2},
    {"direction": "sideways"},
    {"baseline": "same", "candidate": "same"},
    {"seeds": [1]},
    {"seeds": [1, 1]},
    {"seeds": [1, True]},
    {"max_cv": 0},
    {"max_cv": float("inf")},
    {"evaluator_paths": []},
    {"evaluator_paths": ["../grader.py"]},
    {"evaluator_paths": ["src/engine/check.py"]},
    {"evaluator_paths": ["src"]},
    {"agent_writable_paths": ["src/engine", "src/engine"]},
    {"experiment_id": "  "},
])
def test_rejects_malformed_or_cheatable_protocols(updates):
    with pytest.raises(protocol.MeasurementProtocolError):
        protocol.validate_protocol(make_protocol(**updates))


def test_requires_all_required_fields():
    value = make_protocol()
    del value["evaluator_paths"]
    with pytest.raises(protocol.MeasurementProtocolError, match="evaluator_paths"):
        protocol.validate_protocol(value)


def test_cross_run_cv_is_sample_stdev_over_absolute_mean():
    assert protocol.compute_cv([100.0, 101.0]) == pytest.approx(math.sqrt(0.5) / 100.5)
    assert protocol.compute_cv([0.0, 0.0]) == 0.0
    assert protocol.compute_cv([-1.0, 1.0]) == math.inf
    with pytest.raises(protocol.MeasurementProtocolError):
        protocol.compute_cv([1.0])


def test_valid_paired_readings_pass_and_report_descriptive_pairs():
    digest = protocol.protocol_digest(make_protocol())
    result = protocol.assess_readings(make_protocol(), readings(protocol_sha256=digest))
    assert result["verdict"] == "PASS"
    assert result["measurement_valid"] is True
    assert result["arms"]["base"]["mean"] == pytest.approx(100.5)
    assert result["arms"]["cand"]["cv"] <= 0.05
    assert result["paired"]["count"] == 2
    assert result["paired"]["candidate_wins"] == 2
    assert result["paired"]["mean_delta"] == pytest.approx(10.5)
    assert result["paired"]["mean_ratio"] == pytest.approx((110 / 100 + 112 / 101) / 2)


def test_measurement_validity_is_separate_from_candidate_gain():
    result = protocol.assess_readings(
        make_protocol(), readings(base=(110.0, 112.0), cand=(100.0, 101.0))
    )
    assert result["verdict"] == "PASS"
    assert result["paired"]["candidate_wins"] == 0
    assert result["paired"]["mean_delta"] < 0


def test_minimize_direction_counts_lower_candidate_as_win():
    result = protocol.assess_readings(
        make_protocol(direction="minimize", metric="ttft_ms", unit="ms"),
        readings(base=(110.0, 112.0), cand=(100.0, 101.0)),
    )
    assert result["verdict"] == "PASS"
    assert result["paired"]["candidate_wins"] == 2


def test_missing_reading_is_inconclusive():
    result = protocol.assess_readings(make_protocol(), readings()[:-1])
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["measurement_valid"] is False
    assert any(issue["code"] == "missing_reading" for issue in result["issues"])


def test_noisy_runs_above_cap_are_inconclusive():
    noisy = readings(base=(80.0, 120.0), cand=(100.0, 101.0))
    result = protocol.assess_readings(make_protocol(max_cv=0.1), noisy)
    assert result["verdict"] == "INCONCLUSIVE"
    codes = [issue["code"] for issue in result["issues"]]
    assert codes.count("cross_run_cv_exceeds_cap") >= 1
    assert result["arms"]["base"]["cv"] > 0.1


@pytest.mark.parametrize(("mutate", "code"), [
    (lambda rows: rows + [rows[0]], "duplicate_reading"),
    (lambda rows: rows[:-1] + [{**rows[-1], "seed": 99}], "unpaired_seed"),
    (lambda rows: rows[:-1] + [{**rows[-1], "arm": "other"}], "unknown_arm"),
    (lambda rows: rows[:-1] + [{**rows[-1], "value": float("nan")}], "invalid_metric_value"),
    (lambda rows: rows[:-1] + [{**rows[-1], "metric": "other"}], "metric_mismatch"),
    (lambda rows: rows[:-1] + [{**rows[-1], "protocol_sha256": "0" * 64}],
     "preregistration_mismatch"),
])
def test_protocol_violations_fail(mutate, code):
    result = protocol.assess_readings(make_protocol(), mutate(readings()))
    assert result["verdict"] == "FAIL"
    assert result["measurement_valid"] is False
    assert code in {issue["code"] for issue in result["issues"]}
