"""Independent operator-contract reference gate (offline, CPU only)."""

import json
import math
from pathlib import Path

import pytest

from rsi_ascend.cli import main
from rsi_ascend.reference_gate import (
    case_digest,
    check_w8a8_candidate,
    emit_reference,
    validate_case,
    w8a8_routed_expert_reference,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/w8a8_reference_case.json"


def example_case():
    return json.loads(EXAMPLE.read_bytes())


def _expert(down_scale):
    return {
        "gate": [[2]], "gate_scales": [0.5],
        "up": [[3]], "up_scales": [2],
        "down": [[-1]], "down_scales": [down_scale],
    }


def tiny_case():
    return {
        "tokens": [[2]],
        "token_scales": [0.5],
        "active": [True],
        "routes": [[[0, 0.25], [1, 0.75]]],
        "experts": [_expert(1), _expert(3)],
    }


def test_per_channel_dequantization_and_weighted_combine():
    result = w8a8_routed_expert_reference(tiny_case())
    assert result["outputs"][0][0] == pytest.approx(-15 / (1 + math.exp(-1)))
    assert result["tokens_per_expert"] == [1, 1]


def test_example_case_masks_tokens_and_keeps_an_idle_expert():
    case = example_case()
    validate_case(case)
    result = w8a8_routed_expert_reference(case)
    assert result["tokens_per_expert"] == [3, 2, 0]
    assert result["outputs"][2] == [0.0, 0.0]
    assert all(value != 0.0 for value in result["outputs"][0])


def test_emit_reference_round_trips_through_the_checker():
    case = example_case()
    reference = emit_reference(case)
    assert reference["input_sha256"] == case_digest(case)
    report = check_w8a8_candidate(case, reference)
    assert report["passed"] is True
    assert report["max_abs_error"] == 0
    assert report["tokens_per_expert"] == [3, 2, 0]


@pytest.mark.parametrize(("fault", "location"), [
    (None, None),
    ("count", "tokens_per_expert[1]"),
    ("value", "outputs[0][1]"),
    ("shape", "outputs[1]"),
    ("nan", "outputs[0][1]"),
    ("boolean", "tokens_per_expert[1]"),
    ("digest", "input_sha256"),
    ("object", "JSON object"),
])
def test_candidate_checker_reports_the_first_mismatch(fault, location):
    case = example_case()
    result = emit_reference(case)
    if fault == "count":
        result["tokens_per_expert"][1] -= 1
    elif fault == "value":
        result["outputs"][0][1] += 0.01
    elif fault == "shape":
        result["outputs"][1].pop()
    elif fault == "nan":
        result["outputs"][0][1] = float("nan")
    elif fault == "boolean":
        result["tokens_per_expert"][1] = True
    elif fault == "digest":
        result["input_sha256"] = "0" * 64
    elif fault == "object":
        result = ["not", "an", "object"]
    report = check_w8a8_candidate(case, result)
    assert report["passed"] is (fault is None)
    if location is None:
        assert report["max_abs_error"] == 0
    else:
        assert location in report["error"]
        assert report["input_sha256"] == case_digest(case)


def test_result_from_another_case_is_rejected():
    case = example_case()
    other = emit_reference(tiny_case())
    report = check_w8a8_candidate(case, other)
    assert report["passed"] is False
    assert "input_sha256" in report["error"]


@pytest.mark.parametrize("mutate", [
    lambda case: case.pop("routes"),
    lambda case: case.update(tokens=[]),
    lambda case: case.update(token_scales=[0.5]),
    lambda case: case.update(active=[True, True]),
    lambda case: case.update(active=[1, 1, 1, 1]),
    lambda case: case.update(tokens=[[1.5, 0], [0, 0], [0, 0], [0, 0]]),
    lambda case: case.update(tokens=[[200, 0], [0, 0], [0, 0], [0, 0]]),
    lambda case: case.update(tokens=[[1, 0], [0, 1, 2], [0, 0], [0, 0]]),
    lambda case: case.update(experts=[]),
    lambda case: case["experts"][0].pop("down_scales"),
    lambda case: case["experts"][0].update(gate_scales=[0.5]),
    lambda case: case["experts"][0].update(down=[[1, 0, 0], [0, 1, 0]]),
    lambda case: case.update(routes=[[[7, 1.0]], [[0, 1.0]], [[0, 1.0]], [[0, 1.0]]]),
    lambda case: case.update(routes=[[[0]], [[0, 1.0]], [[0, 1.0]], [[0, 1.0]]]),
    lambda case: case.update(routes=[[[0, float("nan")]], [[0, 1.0]], [[0, 1.0]], [[0, 1.0]]]),
])
def test_rejects_malformed_cases(mutate):
    case = example_case()
    mutate(case)
    with pytest.raises(ValueError):
        validate_case(case)


@pytest.mark.parametrize("tolerance", [float("nan"), float("inf"), -1e-9, True, "1e-6"])
def test_rejects_invalid_tolerances(tolerance):
    case = example_case()
    with pytest.raises(ValueError, match="finite nonnegative"):
        check_w8a8_candidate(case, emit_reference(case), abs_tol=tolerance)
    with pytest.raises(ValueError, match="finite nonnegative"):
        check_w8a8_candidate(case, emit_reference(case), rel_tol=tolerance)


def test_cli_exits_zero_only_for_a_passing_candidate(tmp_path, capsys):
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps(example_case()), encoding="utf-8")
    good = tmp_path / "good.json"
    good.write_text(json.dumps(emit_reference(example_case())), encoding="utf-8")
    out = tmp_path / "report.json"
    assert main(["check-operator-reference", "--case", str(case_path),
                 "--result", str(good), "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    assert json.loads(out.read_text(encoding="utf-8"))["max_abs_error"] == 0

    bad = emit_reference(example_case())
    bad["outputs"][0][0] += 1.0
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SystemExit) as failed:
        main(["check-operator-reference", "--case", str(case_path), "--result", str(bad_path)])
    assert failed.value.code == 1
    assert json.loads(capsys.readouterr().out)["passed"] is False


def test_cli_reports_invalid_input(tmp_path, capsys):
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps({"tokens": []}), encoding="utf-8")
    result_path = tmp_path / "result.json"
    result_path.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as invalid:
        main(["check-operator-reference", "--case", str(case_path), "--result", str(result_path)])
    assert isinstance(invalid.value.code, str)
    assert "invalid operator reference input" in invalid.value.code
