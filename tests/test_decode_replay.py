import json
from copy import deepcopy

import pytest

from rsi_ascend.compare_moe_probe import compare
from rsi_ascend.decode_replay import analyze


def evidence():
    interval = {"period_ms": 40, "comm_without_other_ops_ms": 3, "CloudMoeFusion": 10}
    steps = {"ranks": {"rank0": {"steps": [interval, interval, {**interval, "period_ms": 850, "comm_without_other_ops_ms": 812}]}}}
    ops = {"ranks": {"rank0/ops.csv": {"moe_launches": 192, "hot_groups": [{"op": "CloudMoeFusion", "shape": "14", "count": 192}]}}}
    counters = {"rank0": {"shape_counts": {"14": 192}, "counters": {
        "aic_mte2_time(us)": {"samples": 192, "median": 90}, "aic_mac_time(us)": {"samples": 192, "median": 15}}}}
    row = {"kernel": "base", "offered_rps": 1.9, "completed": 100, "failed": 0, "total_input_tokens": 1200000,
           "total_output_tokens": 70000, "duration_s": 60, "completed_rps_per_physical_card": 100/480,
           "mean_tpot_ms": 13, "run": "test", "spec_counters": {"drafts": 100, "draft_tokens": 300, "accepted_tokens": 145}}
    business = {"runs": [row, deepcopy(row)], "model": "fixture", "kernel_sha256": {"base": "digest"},
                "request_file_sha256": "fixture", "topology": "test", "images_per_request": 15}
    return steps, ops, counters, business


def replay(data):
    return analyze(*data, "base", cards=8, qps_floor=.2, target_ms=9)


def test_priority_changes_with_device_evidence():
    data = evidence()
    result = replay(data)
    assert result["priority"] == "expert_gemm"
    assert result["median_of_ranks"]["comm_only_ms"] == 3
    assert result["business"]["emitted_per_verify"] == 2.45
    data[2]["rank0"]["counters"]["aic_mte2_time(us)"]["median"] = 40
    assert replay(data)["priority"] == "communication_overlap"


def test_profile_mismatch_and_underloaded_round_fail_closed():
    data = evidence()
    data[2]["rank0"]["shape_counts"]["14"] = 25
    with pytest.raises(ValueError, match="shapes disagree"):
        replay(data)
    data = evidence()
    data[3]["runs"][1]["completed_rps_per_physical_card"] = .19
    with pytest.raises(ValueError, match="does not qualify"):
        replay(data)


def test_microbench_requires_separation_and_all_rank_parity(tmp_path):
    for leg in ("A1", "B1", "B2", "A2"):
        dest = tmp_path / leg
        dest.mkdir()
        for rank in range(8):
            rows = [{"rows": m, "skew": skew, "active_output_digest": "a" * 64, "counts_digest": "b" * 64,
                     "times_us": [9 if leg.startswith("B") else 10] * 9}
                    for m, skew in [(4, False), (8, False), (8, True), (14, False), (14, True), (16, False)]]
            (dest / f"rank-{rank}.json").write_text(json.dumps(rows))
    assert compare(tmp_path)["target_cases_separate"]
    path = tmp_path / "B2/rank-7.json"
    rows = json.loads(path.read_text())
    rows[3]["times_us"] = [11] * 9
    path.write_text(json.dumps(rows))
    assert not compare(tmp_path)["target_cases_separate"]
    rows[5]["counts_digest"] = "c" * 64
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="differs from control"):
        compare(tmp_path)


def test_matched_depth_trial_can_take_priority_over_device_proxies():
    from rsi_ascend.decode_replay import consider_mtp_trial

    data = evidence()
    control = data[-1]
    control.update(max_concurrency=32, hardware="A3")
    result = replay(data)
    trial = {**deepcopy(control), "only_change": "num_speculative_tokens", "kernel_sha256": "digest"}
    for row in trial["runs"]:
        row.update(mean_tpot_ms=12.2, median_ttft_ms=400)
        row["spec_counters"].update(draft_tokens=400, accepted_tokens=175)
    consider_mtp_trial(result, trial, control, "base")
    assert result["priority"] == "mtp"
    trial["request_file_sha256"] = "wrong"
    with pytest.raises(ValueError, match="request_file"):
        consider_mtp_trial(result, trial, control, "base")
