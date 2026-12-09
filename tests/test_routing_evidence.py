import json

import pytest

from examples.simulate_probe_routing import generate
from rsi_ascend.compare_moe_probe import CASES
from rsi_ascend.probe_contract import freeze_contract
from rsi_ascend.routing_evidence import compare_routing


@pytest.fixture
def sample(tmp_path):
    shape = "14,2560;64,2560,1280;64,640,2560;14,10;64,1280;64,2560;14,10;14"
    records = [{"rank": f"dp0_ep{i}_rank0", "input_shapes": shape, "shape_in_probe": True} for i in range(8)]
    sha = freeze_contract(tmp_path, {"probe_cases": CASES, "production": records, "calls_with_covered_shape": 8,
                          "control_object_sha256": "test", "workload_sha256": "data"}, [])
    out = tmp_path / "example"
    result = generate(tmp_path, out)
    return tmp_path, sha, out / "synthetic-calls.json", out / "control-probe", result


def test_identical_shape_and_rank_load_can_hide_different_experts(sample):
    report = sample[-1]
    assert report["data_kind"] == "synthetic"
    assert report["calls_with_exact_count_match"] == 1
    first, second = [r["comparisons"][0] for r in report["calls"]]
    assert first["relative_count_distance"] == 0 and second["relative_count_distance"] == 1
    assert all(r["production_tokens"] == r["probe_tokens"] == 140 for r in second["per_ep"])


@pytest.mark.parametrize("issue", ["rank", "control", "digest"])
def test_rejects_incomplete_or_mixed_evidence(sample, issue):
    bundle, sha, capture, probe, _ = sample
    doc = json.loads(capture.read_bytes())
    if issue == "rank":
        del doc["calls"][0]["tokens_per_local_expert"]["5"]
    elif issue == "control":
        doc["control_object_sha256"] = "candidate"
    else:
        path = probe / "rank-7.json"
        path.write_bytes(path.read_bytes() + b" ")
    capture.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        compare_routing(bundle, sha, capture, probe)
