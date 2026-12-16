"""RSIBench-Infra adapter: local task contracts, reward reading and judgment (offline)."""

import json

import pytest

from rsi_ascend import external_acceptance as rsibench
from rsi_ascend.cli import main

TASK_YAML = """schema_version: '1.4'
task:
  name: rsibench/infer-fake
  version: 0.1.0
  description: Optimize a fake inference engine on Ascend.
environment:
  image_name: docker.io/example/fake@sha256:abc
  gpus: 1
  gpu_types:
  - Ascend_910B1
verifier:
  scoring:
    performance_baseline:
      unit: tokens/s
      higher_is_better: true
      output_throughput: 100.0
"""


@pytest.fixture
def suite(tmp_path):
    root = tmp_path / "rsibench"
    package = root / "tasks" / "infer-fake"
    package.mkdir(parents=True)
    (package / "task.yaml").write_text(TASK_YAML, encoding="utf-8")
    return root


def good_reward(**updates):
    reward = {
        "reward": 1.2,
        "performance_score": 1.2,
        "sol_score": 0.7,
        "sol_score_valid": 1,
        "deploy_success": 1,
        "accuracy_within_tolerance": 1,
        "output_throughput": 120.0,
    }
    reward.update(updates)
    return reward


def test_lists_and_describes_task_contract(suite):
    tasks = rsibench.list_tasks(suite)
    assert [task.task_id for task in tasks] == ["rsibench/infer-fake"]
    task = rsibench.get_task(suite, "rsibench/infer-fake")
    assert task == tasks[0]
    assert rsibench.get_task(suite, "infer-fake") == task
    assert task.package_root == (suite / "tasks/infer-fake").resolve()
    described = task.describe()
    assert described["suite"] == "rsibench-infra"
    assert described["gpu_types"] == ["Ascend_910B1"]
    assert described["baseline_throughput"] == 100.0
    assert described["baseline_unit"] == "tokens/s"


@pytest.mark.parametrize("task_id", ["", "infer-fake/extra/path", "../infer-fake", "other/x"])
def test_rejects_malformed_or_missing_task_ids(suite, task_id):
    with pytest.raises(ValueError):
        rsibench.get_task(suite, task_id)


def test_missing_suite_root_and_bad_contracts_fail(tmp_path, suite):
    with pytest.raises(ValueError, match="Not an RSIBench-Infra clone"):
        rsibench.list_tasks(tmp_path / "empty")
    contract = suite / "tasks/infer-fake/task.yaml"
    contract.write_text("task: {name: '../escape'}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid RSIBench task name"):
        rsibench.list_tasks(suite)
    contract.write_text("task: {name: rsibench/infer-fake}\n", encoding="utf-8")
    assert rsibench.list_tasks(suite)[0].baseline_throughput is None


def test_reads_reward_file_and_single_nested_reward(tmp_path):
    file_path = tmp_path / "verifier" / "reward.json"
    file_path.parent.mkdir()
    file_path.write_text(json.dumps(good_reward()), encoding="utf-8")
    result = rsibench.read_reward(file_path)
    assert result["reward"] == 1.2 and result["sol_score_valid"] is True
    from_dir = tmp_path / "job"
    nested = from_dir / "logs" / "verifier" / "reward.json"
    nested.parent.mkdir(parents=True)
    nested.write_text(json.dumps(good_reward()), encoding="utf-8")
    assert rsibench.read_reward(from_dir)["performance_score"] == 1.2
    (from_dir / "other").mkdir()
    (from_dir / "other" / "reward.json").write_text(json.dumps(good_reward()), encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous"):
        rsibench.read_reward(from_dir)
    with pytest.raises(ValueError, match="does not exist"):
        rsibench.read_reward(tmp_path / "missing-dir")
    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        rsibench.read_reward(bad)


def test_judges_valid_reward_with_explicit_or_reported_compliance(suite):
    task = rsibench.get_task(suite, "rsibench/infer-fake")
    result = rsibench.judge_reward(good_reward(compliance_passed=True), task=task)
    assert result["verdict"] == "PASS"
    assert result["score"]["speedup"] == pytest.approx(1.2)
    explicit = rsibench.judge_reward(good_reward(), task=task, compliance={"status": "passed"})
    assert explicit["verdict"] == "PASS"
    assert rsibench.judge_reward(good_reward(), task=task, compliance=True)["verdict"] == "PASS"


def test_missing_or_failed_compliance_is_not_a_pass(suite):
    task = rsibench.get_task(suite, "rsibench/infer-fake")
    missing = rsibench.judge_reward(good_reward(), task=task)
    assert missing["verdict"] == "INCONCLUSIVE"
    assert {item["code"] for item in missing["reasons"]} == {"compliance_missing"}
    failed = rsibench.judge_reward(good_reward(), task=task, compliance=False)
    assert failed["verdict"] == "FAIL"
    assert {item["code"] for item in failed["reasons"]} == {"compliance_failed"}


def test_failed_gate_can_have_positive_performance_but_zero_reward(suite):
    task = rsibench.get_task(suite, "rsibench/infer-fake")
    result = rsibench.judge_reward(
        good_reward(reward=0.0, sol_score=0.0, accuracy_within_tolerance=0),
        task=task,
        compliance=True,
    )
    assert result["verdict"] == "FAIL"
    assert result["score"]["performance_score"] == 1.2
    assert {"accuracy_gate_failed", "zero_reward"} <= {item["code"] for item in result["reasons"]}


@pytest.mark.parametrize(("updates", "compliance", "verdict", "code"), [
    ({"reward": None}, True, "INCONCLUSIVE", "missing_reward"),
    ({"sol_score": None, "sol_score_valid": 0}, True, "INCONCLUSIVE", "sol_score_undefined"),
    ({"sol_score_valid": 0}, True, "INCONCLUSIVE", "sol_score_undefined"),
    ({"hard_fail_reasons": ["verifier_timed_out"]}, True, "FAIL", "hard_failure"),
    ({"deploy_success": 0}, True, "FAIL", "deployment_failed"),
    ({"correctness_passed": False}, True, "FAIL", "correctness_failed"),
])
def test_judgment_uses_conservative_precedence(suite, updates, compliance, verdict, code):
    task = rsibench.get_task(suite, "rsibench/infer-fake")
    result = rsibench.judge_reward(good_reward(**updates), task=task, compliance=compliance)
    assert result["verdict"] == verdict
    assert code in {item["code"] for item in result["reasons"]}


def test_assess_runs_requires_every_run_to_pass(suite):
    task = rsibench.get_task(suite, "rsibench/infer-fake")
    passed = rsibench.assess_runs(task, [good_reward(), good_reward()], compliance=True)
    assert passed["verdict"] == "PASS" and len(passed["runs"]) == 2
    failed = rsibench.assess_runs(task, [good_reward(), good_reward(reward=0.0)], compliance=True)
    assert failed["verdict"] == "FAIL"
    missing = rsibench.assess_runs(task, [good_reward()], compliance=None)
    assert missing["verdict"] == "INCONCLUSIVE"
    with pytest.raises(ValueError, match="At least one"):
        rsibench.assess_runs(task, [])


def test_cli_lists_and_judges_rsibench_results(suite, tmp_path, capsys):
    assert main(["external-acceptance", "list", "--root", str(suite)]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed[0]["task"] == "rsibench/infer-fake"
    reward_path = tmp_path / "reward.json"
    reward_path.write_text(json.dumps(good_reward()), encoding="utf-8")
    assert main([
        "external-acceptance", "judge", "--root", str(suite),
        "--task", "rsibench/infer-fake", "--result", str(reward_path),
        "--compliance", "passed",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "PASS"
    with pytest.raises(SystemExit) as unverified:
        main([
            "external-acceptance", "judge", "--root", str(suite),
            "--task", "rsibench/infer-fake", "--result", str(reward_path),
        ])
    assert unverified.value.code == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "INCONCLUSIVE"
    with pytest.raises(SystemExit) as invalid:
        main([
            "external-acceptance", "judge", "--root", str(suite),
            "--task", "rsibench/absent", "--result", str(reward_path),
        ])
    assert "invalid external acceptance input" in invalid.value.code
