from dataclasses import replace

import pytest

from rsi_ascend.config import Config
from rsi_ascend.loop import Coordinator, CoordinatorError
from rsi_ascend.measurement import decide, confirmation_agrees
from rsi_ascend.profiler import moe_overlap, pd_stage_evidence
from rsi_ascend.recipe_kb import RecipeIdentity, RecipeKB
from rsi_ascend.report import build_summary
from rsi_ascend.state import KEEP, REVERT, MeasurementRecord


def test_tpot_keep_requires_comparable_workload_every_round_and_each_accuracy_score(tmp_path):
    cfg = Config({"session": {"work_dir": str(tmp_path)}, "server": {"total_cards": 8},
                  "objective": {"primary_metric": "tpot_avg_ms", "incremental_improvement": True,
                                "min_round_qps_per_card": 0.2,
                                "accuracy": {"commands": {"gpqa": "eval1", "mme": "eval2"}, "tolerance": 0}},
                  "slo": {"tpot_avg_ms": 9, "ttft_p50_ms": 550, "min_qps_per_card": 0.2}})
    scores = {"gpqa": 64.14, "mme": 2457.52}
    baseline = {"tpot_avg_ms": 13.3, "qps_per_card": 0.205, "ttft_p50_ms": 388, "success_rate": 1.0}
    stock = MeasurementRecord("stock", "parent", baseline, False, None, accuracy_details=scores, runtime_digests={"workload": "a"})
    metrics = {**baseline, "tpot_avg_ms": 12.5}
    candidate = replace(stock, label="candidate", median=metrics, rounds=[metrics, metrics])

    def judge(record):
        return decide(cfg, record, reference_metric=13.3, reference_record=stock, cycle=1,
                      reference_accuracy=None, reference_accuracy_details=scores)

    decision = judge(candidate)
    assert decision.verdict == KEEP
    assert decision.gain_pct == pytest.approx(100 * 0.8 / 13.3)
    assert judge(replace(candidate, rounds=[metrics, {**metrics, "qps_per_card": 0.199}])).verdict == REVERT
    assert judge(replace(candidate, accuracy_details={**scores, "mme": 2450})).verdict == REVERT
    assert judge(replace(candidate, runtime_digests={"workload": "b"})).verdict == REVERT
    good = replace(candidate, slo_ok=True)
    assert confirmation_agrees(good, good, 13.3, 1, metric="tpot_avg_ms")
    assert not confirmation_agrees(good, replace(good, runtime_digests={}), 13.3, 1, metric="tpot_avg_ms")

    run = Coordinator(cfg)
    run.state.current_metric = 12.5
    from dataclasses import asdict
    run.state.baseline = asdict(stock)
    run._update_round_cost(replace(candidate, duration_s=900))
    summary = build_summary(cfg, run.state, stop_reason=None)
    assert summary["total_gain_pct"] == round(decision.gain_pct, 3)
    assert summary["measurement_card_hours"] == 2
    run._save()
    with pytest.raises(CoordinatorError, match="workload"):
        Coordinator(Config({**cfg.data, "workload": {"input_len": 4096}}))


def test_latency_recipe_prefers_lower_latency_in_its_own_metric_space(tmp_path):
    identity = RecipeIdentity("m", "A3", "vllm", "moe", "q", "v", "w8")
    path = tmp_path / "recipes.db"
    for metric, points in [("output_tps", [900]), ("tpot_avg_ms", [13, 12, 14])]:
        kb = RecipeKB(path, metric=metric)
        for point in points:
            kb.close_session(identity, session_id="s", lessons=[], best_config={"point": point},
                             best_metric=point, metric_name=metric)
    assert RecipeKB(path).lookup(identity).recipe.best_metric == 900
    assert kb.lookup(identity).recipe.best_metric == 12


def test_overlap_uses_interval_union_and_separate_device_clocks():
    def row(name, start, duration, trace="a"):
        return {"Name": name, "Start Time(us)": str(start), "Duration(us)": str(duration), "_trace_file": trace}
    result = moe_overlap([row("GroupedMatmul", 0, 8), row("GroupedMatmul", 5, 7),
                          row("MoeDistributeDispatchV2", 8, 8), row("hcom_allReduce_", 12, 8),
                          row("GroupedMatmul", 0, 20, "b")])
    assert result[0]["expert_gemm_us"] == 12
    assert result[0]["communication_us"] == 12
    assert result[0]["overlap_us"] == 4
    assert result[0]["communication_outside_expert_gemm_us"] == 8
    assert result[1]["communication_us"] == 0
    assert moe_overlap([{"Name": "GroupedMatmul", "Total Time(us)": 5}]) == []


def test_stage_evidence_weights_per_role_across_timed_rounds():
    def stats(n, seconds, drafts, accepted):
        return {"histograms": {"request_queue_time_seconds": {"count": n, "mean": seconds}},
                "counters": {"spec_decode_num_drafts_total": drafts, "spec_decode_num_accepted_tokens_total": accepted}}
    evidence = pd_stage_evidence([{"pd_stages": {"decode-0": stats(3, .001, 10, 17)}},
                                  {"pd_stages": {"decode-0": stats(1, .005, 20, 34)}}])
    assert evidence["decode-0"] == {"request_queue_time_mean_ms": 2, "accepted_draft_tokens_per_draft": 1.7}


@pytest.mark.parametrize("probe_output,expected_error", [("a" * 64, False), ("wrong output", True)])
def test_measurer_collects_runtime_identity_before_benchmark(tmp_path, probe_output, expected_error):
    from rsi_ascend.bench import MockBenchRunner
    from rsi_ascend.executor import CommandResult, Executor
    from rsi_ascend.measurement import Measurer
    from rsi_ascend.server import MockServerLauncher

    class LocalProbe(Executor):
        def run(self, command, **kwargs):
            assert command == "probe-fixture"
            return CommandResult(command, 0, probe_output, "", 0)

    cfg = Config({"session": {"work_dir": str(tmp_path)}, "evidence": {"identity_commands": {"workload": "probe-fixture"}}})
    run = Measurer(cfg, LocalProbe(), bench=MockBenchRunner(), accuracy=None, launcher=MockServerLauncher(cfg))
    record = run.measure({}, "candidate", needs_accuracy=False, out_dir=str(tmp_path))
    assert bool(record.error) == expected_error
    if expected_error:
        assert not record.rounds
    else:
        assert record.runtime_digests == {"workload": probe_output}
        assert record.rounds


@pytest.mark.parametrize(("initial", "control", "candidate", "verdict"), [
    (65, 67, 66, REVERT),
    (67, 65, 66, REVERT),
    (65, 67, 67, KEEP),
])
def test_mtp_preserves_accuracy_of_initial_baseline_and_measured_control(initial, control, candidate, verdict):
    cfg = Config({"objective": {"primary_metric": "tpot_avg_ms", "incremental_improvement": True,
                                "accuracy": {"commands": {"gpqa": "eval", "mme": "eval"}, "tolerance": 2}}})
    def record(label, ms, gpqa):
        metrics = {"tpot_avg_ms": ms, "success_rate": 1.0}
        return MeasurementRecord(label, label, metrics, False, None, rounds=[metrics, metrics],
                                 accuracy_details={"gpqa": gpqa, "mme": 2450})

    result = decide(cfg, record("candidate", 12.0, candidate), reference_metric=13.0,
                    reference_record=record("control", 13.0, control), cycle=1, primary_only=True,
                    reference_accuracy=None, reference_accuracy_details={"gpqa": initial, "mme": 2450})
    assert result.verdict == verdict
