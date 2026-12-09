"""The coordinator owns both the verdict and the next experiment after a measured miss."""
import json
from pathlib import Path

import pytest

from examples.simulate_decode_route import scenario_run


@pytest.mark.parametrize(("scenario", "expected"), [
    ("gain", [("expert_gemm", "KEEP")]),
    ("flat", [("expert_gemm", "REVERT"), ("communication_overlap", "KEEP")]),
    ("both_flat", [("expert_gemm", "REVERT"), ("communication_overlap", "REVERT")]),
    ("accuracy_loss", [("expert_gemm", "REVERT")]),
])
def test_decode_routing_through_coordinator(tmp_path, scenario, expected):
    decision = {"priority": "expert_gemm", "median_of_ranks": {"comm_only_ms": 3.3},
                "business": {"model": "test-model", "physical_cards": 8, "control": "prefix",
                             "kernel_sha256": "a" * 64, "fixture_sha256": "b" * 64}}
    path = tmp_path / "decision.json"
    path.write_text(json.dumps(decision))
    row = {"kernel": "prefix", "completed_rps": 1.64, "mean_tpot_ms": 13.28, "median_ttft_ms": 386,
           "completed": 100, "duration_s": 61}
    scores = {"gpqa": 66.67, "mme": 2482.41}
    outcome = scenario_run(tmp_path / "campaign", path, {"runs": [row, row]}, scores, scenario)
    history = outcome["route"]["history"]
    assert [(h["direction"], h["verdict"]) for h in history] == expected
    assert outcome["route"]["done"]
    assert outcome["resumed_between_experiments"] == (scenario == "flat")
    assert len(outcome["kept"]) == sum(v == "KEEP" for _, v in expected)
    run = tmp_path / "campaign/run"
    attempts = json.loads((run / "state.json").read_text())["attempts"]
    for h in history:
        a = next(a for a in attempts if a["id"] == h["attempt"])
        assert a["candidate"]["rounds"]
        workspace = run / "kernel" / a["id"]
        assert json.loads((workspace / "decode-experiment.json").read_text())["serving_evidence"]["archived_decode_decision"] == decision
        assert (workspace / "simulated-specialist-report.json").is_file()
    if scenario == "accuracy_loss":
        assert "mme" in history[0]["reason"]


@pytest.mark.parametrize(("scenario", "expected_status"), [
    ("mtp_gain", "KEEP"), ("mtp_slower", "REVERT"), ("both_flat", "REVERT"), ("mtp_accuracy_loss", "REVERT"),
    ("mtp_no_counters", None),
])
def test_depth_only_after_two_measured_misses(tmp_path, scenario, expected_status):
    decision = {"priority": "expert_gemm", "median_of_ranks": {}, "business": {
        "model": "m", "physical_cards": 8, "control": "prefix", "draft_depth": 3,
        "kernel_sha256": "a" * 64, "fixture_sha256": "b" * 64}}
    path = tmp_path / "decision.json"
    path.write_text(json.dumps(decision))
    row = {"kernel": "prefix", "completed_rps": 1.64, "mean_tpot_ms": 13.28, "median_ttft_ms": 386,
           "completed": 100, "duration_s": 61, "spec_counters": {"drafts": 1000, "draft_tokens": 3000, "accepted_tokens": 1470}}
    result = scenario_run(tmp_path / "campaign", path, {"runs": [row, row]}, {"gpqa": 66.67, "mme": 2482.41}, scenario)
    route = result["route"]
    assert [(r["direction"], r["verdict"]) for r in route["history"][:2]] == [
        ("expert_gemm", "REVERT"), ("communication_overlap", "REVERT")]
    if expected_status is None:
        assert len(route["history"]) == 2 and "verification counters" in route["reason"]
        return
    assert route["history"][2]["direction"] == "mtp"
    assert route["history"][2]["verdict"] == expected_status
    assert route["mtp_candidate"]["tokens_per_verify"] > route["mtp_control"]["tokens_per_verify"]
    state = json.loads((tmp_path / "campaign/run/state.json").read_text())
    attempt = state["attempts"][-1]
    assert attempt["lever"] == "speculative" and attempt["intent_type"] == "explore_config"
    assert not any(s["lever"] == "kernel" for s in state["stack"])
    if expected_status == "KEEP":
        assert state["stack"][-1]["change"]["set_env"] == {"RSI_PD_DECODE_MTP_TOKENS": "4"}
    else:
        assert not state["stack"]
    if scenario == "mtp_accuracy_loss":
        assert "gpqa" in route["history"][2]["reason"]


def test_depth_decision_skips_low_yield_and_rejects_wrong_effective_depth():
    from rsi_ascend.config import Config
    from rsi_ascend.mtp_trial import choose_depth, verification

    row = {"pd_stages": {"decode-0": {"counters": {"spec_decode_num_drafts_total": 100,
           "spec_decode_num_draft_tokens_total": 300, "spec_decode_num_accepted_tokens_total": 1}}}}
    record = {"rounds": [row], "accuracy_details": {"gpqa": 1, "mme": 1}}
    candidate, reason = choose_depth({"business": {"draft_depth": 3}}, record, {"env": {}}, Config({}))
    assert not candidate and "measurement noise" in reason
    assert verification([row], 4) is None

def test_control_must_cover_configured_decode_replicas_even_if_one_is_always_missing():
    from rsi_ascend.config import Config
    from rsi_ascend.mtp_trial import choose_depth

    cfg = Config({"server": {"readiness": [{"name": name, "url": f"http://localhost:{8000 + i}/health"}
                                          for i, name in enumerate(("prefill", "decode-0", "decode-1"))]}})
    decision = {"business": {"draft_depth": 3}}
    stage = {"counters": {"spec_decode_num_drafts_total": 100, "spec_decode_num_draft_tokens_total": 300,
                          "spec_decode_num_accepted_tokens_total": 150}}
    row = {"pd_stages": {"decode-0": stage, "prefill": {}}}
    record = {"accuracy_details": {"gpqa": 66, "mme": 2450}, "rounds": [row, row]}
    plan, reason = choose_depth(decision, record, {"env": {}}, cfg)
    assert plan is None and "decode-1" in reason
    row["pd_stages"]["decode-1"] = stage
    plan, _ = choose_depth(decision, record, {"env": {}}, cfg)
    assert plan["roles"] == ["decode-0", "decode-1"]
    assert plan["verifications"] == 400
