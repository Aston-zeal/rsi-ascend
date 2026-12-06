"""Tests for the policy gate, the decision rules, phase logic, the stack replay and the time budget."""

import statistics

import pytest

from rsi_ascend.config import Config
from rsi_ascend.intents import Intent
from rsi_ascend.measurement import BenchMetrics, Decision, decide, keep_threshold_pct
from rsi_ascend.phases import carried_steps, framework_exit, should_open_new_cycle
from rsi_ascend.policy import PolicyEngine, classify_lever
from rsi_ascend.stack import apply_explore_config, base_stack_config, stack_config_at
from rsi_ascend.state import KEEP, REVERT, STACK, MeasurementRecord, SessionState, StackStep
from rsi_ascend.time_budget import Budget


def make_cfg(tmp_path, **override) -> Config:
    data = {
        "session": {"work_dir": str(tmp_path / "run"), "budget_minutes": 240},
        "model": {"path": "org/model"},
        "framework": {"checkout": None},
    }
    for key, value in override.items():
        node = data
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return Config(data)


def make_state(**fields) -> SessionState:
    state = SessionState(session_id="s", created_unix=0.0, budget_minutes=240)
    state.phase = "FRAMEWORK"
    state.current_metric = 100.0
    state.baseline_accuracy = 0.80
    for key, value in fields.items():
        setattr(state, key, value)
    return state


def record(value: float, *, accuracy=None, slo_ok=True, rounds=None, error=None) -> MeasurementRecord:
    median = {"output_tps": value, "request_tps": value / 256, "success_rate": 1.0}
    return MeasurementRecord(
        label="c",
        stack_fingerprint="f" * 16,
        median=median,
        slo_ok=slo_ok,
        accuracy=accuracy,
        rounds=rounds if rounds is not None else [{"output_tps": value}],
        error=error,
    )


# ----- policy -------------------------------------------------------------------------


def explore(payload=None, **extra):
    return Intent("explore_config", payload or {"set_args": {"max-num-seqs": 256}, **extra})


def validate(intent, state=None, cfg=None, budget=None, stack=None):
    state = state or make_state()
    cfg = cfg or make_config_for_policy()
    budget = budget or Budget(cfg, state)
    stack = stack or base_stack_config(cfg)
    return PolicyEngine(cfg).validate(intent, state, budget, stack)


_CFG = None


def make_config_for_policy() -> Config:
    global _CFG
    if _CFG is None:
        import tempfile
        from pathlib import Path

        _CFG = Config({"session": {"work_dir": str(Path(tempfile.mkdtemp()) / "run")}, "model": {"path": "m"}})
    return _CFG


def test_policy_accepts_a_plain_config_change_and_classifies_the_lever():
    accepted, denied = validate(explore())
    assert denied is None and accepted.lever == "config"
    assert accepted.payload["_fingerprint"] and accepted.expected_cost_s > 0


@pytest.mark.parametrize(
    "payload,lever",
    [
        ({"set_args": {"kv-cache-dtype": "int8"}}, "quantization"),
        ({"set_additional": {"fp8_mode": "native"}}, "quantization"),
        ({"set_args": {"speculative-config": '{"method":"mtp"}'}}, "speculative"),
        ({"set_env": {"VLLM_ASCEND_MTP": "1"}}, "speculative"),
    ],
)
def test_lever_classification(payload, lever):
    assert classify_lever(explore(payload)) == lever


def test_mixed_lever_classes_are_denied_as_non_atomic():
    _, denied = validate(explore({"set_args": {"max-num-seqs": 256, "kv-cache-dtype": "int8"}}))
    assert denied and denied.rule == "atomic_required"


def test_protected_fields_are_denied():
    _, denied = validate(explore({"set_args": {"port": 9000}}))
    assert denied and denied.rule == "protected_field"


def test_phase_incompatible_and_unknown_types():
    state = make_state(phase="KERNEL")
    _, denied = validate(explore(), state=state)
    assert denied.rule == "phase_incompatible"
    _, denied = validate(Intent("teleport", {}))
    assert denied.rule == "unknown_intent_type"


def test_disabled_and_denylisted_levers():
    cfg = make_config_for_policy()
    cfg.data["levers"]["kernel"] = False
    _, denied = PolicyEngine(cfg).validate(Intent("delegate_kernel", {"kernel": "k"}), make_state(phase="KERNEL"), Budget(cfg, make_state()), {})
    assert denied.rule == "lever_disabled"
    cfg2 = make_config_for_policy()
    cfg2.data["levers"]["denylist"]["serve_args"] = ["enforce-eager"]
    _, denied = validate(explore({"set_args": {"enforce-eager": True}}), cfg=cfg2)
    assert denied and denied.rule == "denylisted"


def test_duplicate_configuration_is_denied_with_the_earlier_attempt():
    state = make_state()
    accepted, _ = validate(explore(), state=state)
    from rsi_ascend.state import AttemptRecord

    state.record(AttemptRecord(id="c1-001", cycle=1, phase="FRAMEWORK", intent_type="explore_config", name="x", status=REVERT, reason="r", fingerprint=accepted.payload["_fingerprint"]))
    _, denied = validate(explore(), state=state)
    assert denied and denied.rule == "duplicate_config" and "c1-001" in denied.reason


def test_time_budget_denies_actions_that_do_not_fit():
    state = make_state(elapsed_charged_sec=240 * 60 - 60)
    _, denied = validate(explore(), state=state)
    assert denied and denied.rule in ("time_budget", "phase_time_budget")


def test_patch_source_path_outside_the_session_is_denied(tmp_path):
    cfg = make_cfg(tmp_path, **{"framework.checkout": str(tmp_path / "checkout")})
    state = make_state()
    (tmp_path / "checkout").mkdir()
    intent = Intent("patch_source", {"instruction": "do it", "files_hint": [str(tmp_path.parent / "elsewhere" / "file.py")]})
    _, denied = PolicyEngine(cfg).validate(intent, state, Budget(cfg, state), {})
    assert denied and denied.rule == "path_outside_session"


def test_remember_is_free_and_allowed_with_other_phases():
    state = make_state(phase="KERNEL")
    accepted, denied = validate(Intent("remember", {"notes": ["x"]}), state=state)
    assert denied is None and accepted.expected_cost_s == 0.0


# ----- decisions ------------------------------------------------------------------------


def decide_with(value, *, reference=100.0, accuracy=0.80, reference_accuracy=0.80, slo_ok=True, cycle=1, cfg=None, accuracy_required=True):
    cfg = cfg or make_config_for_policy()
    return decide(cfg, record(value, accuracy=accuracy, slo_ok=slo_ok), reference_metric=reference, reference_record=record(reference), reference_accuracy=reference_accuracy, cycle=cycle, accuracy_required=accuracy_required)


def test_keep_stack_revert_bands():
    reference = [99.5, 100.0, 100.5]

    def cand(values, **extra):
        cfg = make_config_for_policy()
        return decide(
            cfg,
            record(statistics.median(values), accuracy=0.80, rounds=[{"output_tps": v} for v in values], **extra),
            reference_metric=100.0,
            reference_record=record(100.0, rounds=[{"output_tps": v} for v in reference]),
            reference_accuracy=0.80,
            cycle=1,
            accuracy_required=True,
        ).verdict

    assert cand([103.0, 103.5, 104.0]) == KEEP  # above the noise band
    assert cand([99.8, 101.5, 103.0]) == STACK  # above the 1% threshold but overlapping the reference
    assert cand([101.0, 101.5, 102.0]) == KEEP  # every candidate round beats the best reference round
    assert cand([98.5, 99.0, 99.5]) == STACK  # small regression inside the band
    assert cand([95.5, 96.0, 96.5]) == REVERT
    assert decide_with(101.5).verdict == STACK  # one round each: cannot separate, so not kept


def test_non_overlapping_rounds_confirm_a_small_gain():
    cand = record(102.0, rounds=[{"output_tps": 101.5}, {"output_tps": 102.5}])
    ref = record(100.0, rounds=[{"output_tps": 99.5}, {"output_tps": 100.2}])
    decision = decide(make_config_for_policy(), cand, reference_metric=100.0, reference_record=ref, reference_accuracy=0.8, cycle=1)
    assert decision.verdict == KEEP


def test_slo_and_accuracy_vetoes():
    assert decide_with(110.0, slo_ok=False).verdict == REVERT
    assert decide_with(110.0, accuracy=0.70).verdict == REVERT
    assert decide_with(110.0, accuracy=None).verdict == REVERT  # required but missing
    assert decide_with(110.0, accuracy=None, accuracy_required=False).verdict == KEEP  # not required for this change
    assert decide_with(110.0, accuracy=0.79).verdict == KEEP


def test_errors_and_missing_metrics_revert():
    cfg = make_config_for_policy()
    failed = record(0, error="launch failed")
    assert decide(cfg, failed, reference_metric=100.0, reference_record=None, reference_accuracy=0.8, cycle=1).verdict == REVERT
    empty = MeasurementRecord("x", "f", {}, None, None)
    assert decide(cfg, empty, reference_metric=100.0, reference_record=None, reference_accuracy=None, cycle=1).verdict == REVERT
    assert decide(cfg, record(105.0), reference_metric=100.0, reference_record=None, reference_accuracy=None, cycle=1).verdict == KEEP


def test_threshold_decays_with_cycles():
    cfg = make_config_for_policy()
    assert keep_threshold_pct(cfg, 1) == pytest.approx(1.0)
    assert keep_threshold_pct(cfg, 2) == pytest.approx(0.55)


def test_implausible_gain_requests_confirmation():
    assert decide_with(200.0).confirm_needed is True
    assert decide_with(105.0).confirm_needed is False


# ----- phases ----------------------------------------------------------------------------


def test_lever_dryness_ends_the_framework_phase():
    cfg = make_config_for_policy()
    cfg.data["framework"]["checkout"] = None
    state = make_state()
    state.counters["since_keep_config"] = 5
    state.counters["since_keep_quantization"] = 5
    state.counters["since_keep_speculative"] = 5
    reason = framework_exit(state, cfg, Budget(cfg, state))
    assert reason and "dry" in reason


def test_new_cycle_conditions():
    cfg = make_config_for_policy()
    state = make_state()
    budget = Budget(cfg, state)
    ok, _ = should_open_new_cycle(state, cfg, budget, cycle_gain_pct=5.0, all_directions_dry=False)
    assert ok
    _, reason = should_open_new_cycle(state, cfg, budget, cycle_gain_pct=0.5, all_directions_dry=False)
    assert not reason.startswith("cycle gained") and "gained" in reason
    _, reason = should_open_new_cycle(state, cfg, budget, cycle_gain_pct=5.0, all_directions_dry=True)
    assert "saturated" in reason
    state.counters["finish_requested"] = 1
    ok, reason = should_open_new_cycle(state, cfg, budget, cycle_gain_pct=5.0, all_directions_dry=False)
    assert not ok and "finish" in reason


def test_carried_steps_are_listed():
    state = make_state()
    state.stack = [
        StackStep("a", "config", {}, "1", KEEP, 2.0),
        StackStep("b", "config", {}, "2", STACK, 0.5),
        StackStep("c", "config", {}, "3", STACK, 0.2),
    ]
    assert carried_steps(state) == [1, 2]


# ----- stack replay ------------------------------------------------------------------------


def test_stack_replay_and_pythonpath(tmp_path):
    cfg = make_cfg(tmp_path, **{"base.serve_args": {"max_num_seqs": 128}, "base.env": {"A": "1"}})
    state = make_state()
    state.stack = [
        StackStep("a", "config", {"set_args": {"max-num-seqs": 256}}, "1", KEEP, 1.0),
        StackStep("b", "source_patch", {"worktree": str(tmp_path / "wt")}, "2", KEEP, 2.0),
    ]
    config = stack_config_at(state, cfg)
    assert config["serve_args"] == {"max-num-seqs": 256}
    assert config["env"] == {"A": "1", "PYTHONPATH": str(tmp_path / "wt")}


# ----- budget ------------------------------------------------------------------------------


def test_phase_shares_and_admission():
    cfg = make_config_for_policy()
    state = make_state()
    budget = Budget(cfg, state)
    allowance = budget.grant_phase("FRAMEWORK")
    total = 240 * 60
    # FRAMEWORK gets its share of the time left for itself and every later phase (45 of 90).
    assert allowance == pytest.approx(total * 45 / 90, rel=1e-6)
    assert budget.admit(60.0) == (None, "")
    rule, _ = budget.admit(10**9)
    assert rule == "time_budget"
