"""Run the normal coordinator locally with archived W8A8 rounds and injected candidate outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from rsi_ascend.agents.mock import MockBackend
from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult, LocalExecutor
from rsi_ascend.kernel_bridge import MockKernelBridge
from rsi_ascend.loop import Coordinator
from rsi_ascend.measurement import BenchMetrics
from rsi_ascend.server import MockServerLauncher
from rsi_ascend.mtp_trial import DEPTH_ENV
from rsi_ascend.util import write_json_atomic


class ArchiveExecutor(LocalExecutor):
    def __init__(self, identity):
        self.identity = identity

    def run(self, command, **kwargs):
        if isinstance(command, str) and command in self.identity:
            return CommandResult(command, 0, self.identity[command], "", 0)
        raise AssertionError(f"unexpected simulation command: {command}")


class SimulatedSpecialist(MockKernelBridge):
    def run(self, task, *, workspace, worktree, timeout_s):
        result = super().run(task, workspace=workspace, worktree=worktree, timeout_s=timeout_s)
        # Identical specialist claim in every scenario, including the flat business run.
        result.report = {"simulation": True, "operator_time_ratio_candidate_to_control": .90}
        path = workspace / "simulated-specialist-report.json"
        write_json_atomic(path, result.report)
        result.artifacts.append(str(path))
        return result


class DepthLauncher(MockServerLauncher):
    def start(self, stack_config, *, log_dir):
        self.depth = int(stack_config["env"].get(DEPTH_ENV, 3))
        return super().start(stack_config, log_dir=log_dir)


MTP_FACTORS = {"mtp_gain": .95, "mtp_slower": 1.04, "mtp_accuracy_loss": .95}


class ArchiveBench:
    def __init__(self, rows, scenario, launcher):
        self.launcher = launcher
        self.rows = rows
        self.scenario = scenario

    def run_round(self, label, **kwargs):
        index = int(label.rsplit("-r", 1)[1]) - 1
        row = self.rows[index]
        factor = 1.0
        if "CloudMoeFusion" in label and self.scenario in ("gain", "accuracy_loss"):
            factor = .94
        elif "DecodeTPCollectiveOverlap" in label and self.scenario == "flat":
            factor = .96
        spec = row.get("spec_counters")
        stages = {}
        if spec and self.scenario != "mtp_no_counters":
            n, proposed, used = spec["drafts"], spec["draft_tokens"], spec["accepted_tokens"]
            if self.launcher.depth == 4:
                # Hold the number of emitted tokens approximately constant for a fixed workload.
                emitted = n + used
                n = round(emitted / 2.75)
                used, proposed = emitted - n, 4 * n
                factor = MTP_FACTORS.get(self.scenario, 1.0)
            stages["decode-aggregate"] = {"counters": {"spec_decode_num_drafts_total": n,
                    "spec_decode_num_draft_tokens_total": proposed, "spec_decode_num_accepted_tokens_total": used}}
        return BenchMetrics(pd_stages=stages, request_tps=row["completed_rps"], tpot_avg_ms=row["mean_tpot_ms"] * factor,
                            ttft_p50_ms=row["median_ttft_ms"], success_rate=1, completed=row["completed"],
                            duration_s=row["duration_s"])


class ArchiveAccuracy:
    def __init__(self, scores, scenario):
        self.scores = scores
        self.scenario = scenario

    def run(self, *, stack_fingerprint, out_dir):
        values = self.scores.copy()
        if self.scenario == "accuracy_loss" and "CloudMoeFusion" in str(out_dir):
            values["mme"] -= 1
        if self.scenario == "mtp_accuracy_loss" and "decode-mtp-depth" in str(out_dir):
            values["gpqa"] -= 1
        return values


def make_checkout(path):
    path.mkdir(parents=True)
    (path / "README.md").write_text("Local simulation worktree.\n")
    for args in (["init", "-q"], ["add", "README.md"], ["-c", "user.name=simulation",
                 "-c", "user.email=simulation@localhost", "commit", "-qm", "simulation fixture"]):
        subprocess.run(["git", *args], cwd=path, check=True)


def scenario_run(root, decision_path, document, scores, scenario):
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    ref = decision["business"]
    rows = [r for r in document["runs"] if r["kernel"] == ref["control"]]
    fixture = root / "checkout"
    make_checkout(fixture)
    cfg = Config({"session": {"name": "simulation-" + scenario, "work_dir": str(root / "run"), "max_cycles": 1},
                  "model": {"path": ref["model"]}, "framework": {"checkout": str(fixture)},
                  "agent": {"backend": "mock"}, "probe": {"kind": "mock"}, "server": {"kind": "mock", "total_cards": 8},
                  "bench": {"kind": "mock"}, "profile": {"enabled": False, "decode_replay_decision": str(decision_path)},
                  "evidence": {"identity_commands": {"workload": "fixture-id", "operator": "operator-id"}},
                  "cannbot": {"kernel_backend": "mock"}, "measurement": {"warmup_rounds": 0, "repeats": len(rows),
                  "round_cost_estimate_s": 1, "launch_cost_estimate_s": 1}, "objective": {"primary_metric": "tpot_avg_ms",
                  "incremental_improvement": True, "min_round_qps_per_card": .2, "accuracy": {"enabled": True, "kind": "mock",
                  "commands": {"gpqa": "simulation", "mme": "simulation"}, "tolerance": 0}},
                  "slo": {"min_qps_per_card": .2, "ttft_p50_ms": 550, "tpot_avg_ms": 9}})
    launcher = DepthLauncher(cfg)
    components = {"launcher": launcher, "kernel_bridge": SimulatedSpecialist(), "bench": ArchiveBench(rows, scenario, launcher), "accuracy": ArchiveAccuracy(scores, scenario)}
    executor = ArchiveExecutor({"fixture-id": ref["fixture_sha256"], "operator-id": ref["kernel_sha256"]})
    finish = {"turn": json.dumps({"intents": [{"intent_type": "finish", "payload": {"reason": "exercise archived kernel priority"}}]})}
    coordinator = Coordinator(cfg, executor=executor, components=components, backend=MockBackend([finish]))
    restarted = False
    if scenario == "flat":
        # Interrupt at the committed boundary using the same path as Ctrl+C.
        save = coordinator._save
        def checkpoint():
            nonlocal restarted
            save()
            route = coordinator.state.memory.get("decode_route", {})
            if not restarted and route.get("next") == "communication_overlap" and route.get("history"):
                restarted = True
                raise KeyboardInterrupt
        coordinator._save = checkpoint
    try:
        state = coordinator.run()
    except KeyboardInterrupt:
        if not restarted:
            raise
        coordinator = Coordinator(cfg, executor=executor, components=components, backend=MockBackend([]))
        state = coordinator.run()
    summary = json.loads((cfg.work_dir() / "summary.json").read_text(encoding="utf8"))
    return {"scenario": scenario, "simulation": True, "baseline_ms": summary["baseline"], "final_ms": summary["final"],
            "resumed_between_experiments": restarted, "route": state.memory["decode_route"], "kept": [s.name for s in state.stack], "accuracy": state.current_accuracy_details,
            "candidate_assumptions": {"mtp_tpot_factor": MTP_FACTORS.get(scenario, 1.0), "mtp_gpqa_delta": -1 if scenario == "mtp_accuracy_loss" else 0, "specialist_microbench_time_factor": .90, "expert_tpot_factor": .94 if scenario in ("gain", "accuracy_loss") else 1,
            "communication_tpot_factor": .96 if scenario == "flat" else 1, "expert_mme_delta": -1 if scenario == "accuracy_loss" else 0}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--decision", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    business_file = args.archive / "A3-W8A8-target-completed-QPS.json"
    raw = business_file.read_bytes()
    doc = json.loads(raw)
    decision = json.loads(args.decision.read_text(encoding="utf8"))
    if hashlib.sha256(raw).hexdigest() != decision["inputs_sha256"].get(business_file.name):
        raise ValueError("business rounds differ from the input used to produce the archived decision")
    acc = json.loads((args.archive / "A3-W8A8-accuracy.json").read_text())
    scores = {k: v["score"] for k,v in acc["scores"][decision["business"]["control"]].items()}
    args.out.mkdir(parents=True, exist_ok=False)
    results = [scenario_run(args.out.resolve()/name, args.decision.resolve(), doc, scores, name)
               for name in ("gain", "flat", "both_flat", "accuracy_loss", "mtp_no_counters", *MTP_FACTORS)]
    write_json_atomic(args.out / "simulation.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
