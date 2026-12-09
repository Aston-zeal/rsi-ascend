import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from examples.simulate_decode_route import ArchiveBench, ArchiveExecutor, scenario_run
from rsi_ascend.loop import Coordinator, CoordinatorError
from rsi_ascend.worktree import restore_source, worktree_diff
from rsi_ascend.config import Config
from rsi_ascend.decode_promotion import leg_problem
from rsi_ascend.state import MeasurementRecord
from rsi_ascend.kernel_bridge import CannbotOrchestratorBridge, KernelTask
from rsi_ascend.executor import CommandResult
from rsi_ascend.recipe_kb import RecipeIdentity, RecipeKB


@pytest.mark.parametrize("repeat_gain", [True, False])
def test_tiny_gain_reconnect_and_recipe_gate(tmp_path, monkeypatch, repeat_gain):
    decision = {"priority": "expert_gemm", "median_of_ranks": {}, "business": {
        "model": "m", "physical_cards": 8, "control": "prefix",
        "kernel_sha256": "a" * 64, "fixture_sha256": "b" * 64}}
    path = tmp_path / "decision.json"
    path.write_text(json.dumps(decision))
    row = {"kernel": "prefix", "completed_rps": 1.64, "mean_tpot_ms": 13.28,
           "median_ttft_ms": 386, "completed": 100, "duration_s": 61}
    run_round = ArchiveBench.run_round
    labels = []
    interrupted = False

    def bench(self, label, **kwargs):
        nonlocal interrupted
        if not interrupted and "CloudMoeFusion" in label and label.endswith("-r3"):
            interrupted = True
            raise KeyboardInterrupt
        labels.append(label)
        metrics = run_round(self, label, **kwargs)
        if ("CloudMoeFusion" in label or "-2-B-r" in label or (repeat_gain and "-3-B-r" in label)):
            metrics = replace(metrics, tpot_avg_ms=13.23)
        return metrics

    monkeypatch.setattr(ArchiveBench, "run_round", bench)
    run = Coordinator.run

    def run_with_restart(self):
        try:
            return run(self)
        except KeyboardInterrupt:
            resumed = Coordinator(self.cfg, components=self.components, executor=self._executor, backend=self._backend)
            route = resumed.state.memory["decode_route"]
            stale = {**route, "in_flight": "different-attempt"}
            with pytest.raises(CoordinatorError, match="matching saved parent"):
                resumed._recover_decode(stale)
            return run(resumed)

    monkeypatch.setattr(Coordinator, "run", run_with_restart)
    root = tmp_path / "campaign"
    outcome = scenario_run(root, path, {"runs": [row] * 3}, {"gpqa": 66.67, "mme": 2482.41}, "tiny")
    state = json.loads((root / "run/state.json").read_text())
    assert interrupted and len([l for l in labels if "CloudMoeFusion" in l]) == 3
    assert len(outcome["kept"]) == 1 and len(outcome["route"]["history"]) == 1
    journal = state["memory"]["decode_promotion"]
    assert [r["label"].split("-")[-1] for r in journal["legs"]] == list("ABBA")
    assert journal["status"] == ("promoted" if repeat_gain else "unconfirmed")
    if repeat_gain:
        assert journal["metric"] == pytest.approx(13.23)
    kb = RecipeKB(root / "run/recipe_kb.sqlite3", metric="tpot_avg_ms")
    recipe = kb.get(RecipeIdentity(**state["identity"]))
    assert recipe.best_metric == (pytest.approx(13.23) if repeat_gain else None)
    change = state["stack"][0]["change"]
    source = change["source_snapshot"]
    dest = tmp_path / "new-session"
    restore_source(SimpleNamespace(checkout=root / "checkout", base_commit=source["base_commit"],
                                   patch=source["file"], sha256=source["sha256"], out=dest))
    assert worktree_diff(dest) == worktree_diff(change["worktree"])


@pytest.mark.parametrize(("field", "value"), [("qps_per_card", .199), ("ttft_p50_ms", 550),
                                               ("gpqa", 65), ("mme", 2481), ("operator", "other")])
def test_promotion_checks_each_round_suite_and_loaded_object(field, value):
    scores = {"gpqa": 66, "mme": 2482}
    identity = {"operator": "op", "workload": "work"}
    row = {"success_rate": 1, "tpot_avg_ms": 12, "qps_per_card": .2, "ttft_p50_ms": 549}
    record = MeasurementRecord("B", "candidate", {"tpot_avg_ms": 12}, False, None,
                               rounds=[row.copy(), row.copy()], runtime_digests=identity.copy(),
                               accuracy_details=scores.copy())
    expected = {"stack_fingerprint": "candidate", "runtime_digests": identity}
    cfg = Config({"objective": {"min_round_qps_per_card": .2}, "slo": {"ttft_p50_ms": 550}})
    assert leg_problem(record, cfg, expected, scores) is None
    if field in scores:
        record.accuracy_details[field] = value
    elif field == "operator":
        record.runtime_digests[field] = value
    else:
        record.rounds[1][field] = value
    assert leg_problem(record, cfg, expected, scores)


def test_ascendc_reconnect_uses_same_workdir_and_rejects_changed_request(tmp_path):
    scripts = tmp_path / "harness/workflow-orchestrator/scripts"
    scripts.mkdir(parents=True)
    (scripts / "orchestrator.py").touch()
    (scripts / "poll_workflow.py").touch()
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return CommandResult("poll", 0, "passed", "", 0)

    bridge = CannbotOrchestratorBridge(Config({"cannbot": {"root": str(tmp_path)}}),
                                       SimpleNamespace(run=execute))
    task = KernelTask("CloudMoeFusion", bridge.name, None, None, [], "Ascend")
    workspace = tmp_path / "attempt1"
    with pytest.raises(KeyboardInterrupt):
        bridge.run(task, workspace=workspace, worktree=tmp_path, timeout_s=60)
    assert bridge.resume(task, workspace=workspace, worktree=tmp_path).ok
    assert calls[0][calls[0].index("--work-dir") + 1] == calls[1][-1]
    (workspace / "optimization-request.json").write_text("{}")
    with pytest.raises(ValueError, match="does not match"):
        bridge.resume(task, workspace=workspace, worktree=tmp_path)
    assert len(calls) == 2


@pytest.mark.parametrize("drift", ["archive", "worktree", "operator"])
def test_decode_evidence_drift_blocks_recipe_publication(tmp_path, monkeypatch, drift):
    from pathlib import Path

    decision = {"priority": "expert_gemm", "median_of_ranks": {}, "business": {
        "model": "m", "physical_cards": 8, "control": "prefix",
        "kernel_sha256": "a" * 64, "fixture_sha256": "b" * 64}}
    path = tmp_path / "decision.json"
    path.write_text(json.dumps(decision))
    row = {"kernel": "prefix", "completed_rps": 1.64, "mean_tpot_ms": 13.28,
           "median_ttft_ms": 386, "completed": 100, "duration_s": 61}
    root = tmp_path / "campaign"
    run_round = ArchiveBench.run_round
    changed = False

    def bench(self, label, **kwargs):
        nonlocal changed
        if "CloudMoeFusion" in label and label.endswith("-r2"):
            changed = True
            state = json.loads((root / "run/state.json").read_bytes())
            change = state["memory"]["decode_route"]["pending"]["change"]
            if drift == "archive":
                Path(change["source_snapshot"]["file"]).write_bytes(b"unexpected patch")
            if drift == "worktree":
                (Path(change["worktree"]) / "README.md").write_text("unexpected source")
        return run_round(self, label, **kwargs)

    execute = ArchiveExecutor.run

    def runtime(self, command, **kwargs):
        if changed and drift == "operator" and command == "operator-id":
            self.identity[command] = "c" * 64
        return execute(self, command, **kwargs)

    monkeypatch.setattr(ArchiveBench, "run_round", bench)
    monkeypatch.setattr(ArchiveExecutor, "run", runtime)

    def replay():
        return scenario_run(root, path, {"runs": [row] * 3}, {"gpqa": 66, "mme": 2482}, "gain")

    if drift == "operator":
        assert not replay()["kept"]
        checkpoint, = (root / "run/measurements").glob("*CloudMoeFusion/completed-rounds.json")
        assert len(json.loads(checkpoint.read_bytes())["rounds"]) == 1
    else:
        with pytest.raises(CoordinatorError, match="cannot verify decode source"):
            replay()
    assert changed
    state = json.loads((root / "run/state.json").read_bytes())
    recipe = RecipeKB(root / "run/recipe_kb.sqlite3", metric="tpot_avg_ms").get(RecipeIdentity(**state["identity"]))
    assert recipe is None or recipe.best_metric is None
