"""Offline replay of the A3 CloudMoeFusion W8A8 decode capture and timed business rounds."""

from __future__ import annotations

import hashlib
import json
import math
import shlex
from pathlib import Path, PurePosixPath
from statistics import mean, median
import zipfile

from .compare_moe_probe import CASES
from .probe_contract import callsite_contract, freeze_contract
from .kernel_bridge import KernelTask, write_cannbot_workflow
from .util import write_json_atomic, write_text_atomic


def number(value, label, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def analyze(steps, operators, counters, business, control, *, cards, qps_floor, target_ms):
    """Compare typical per-rank diagnostic opportunities; estimates are not additive or predicted savings."""
    ranks = steps["ranks"]
    ops = {PurePosixPath(k).parts[0]: v for k, v in operators["ranks"].items()}
    if not ranks or ranks.keys() != ops.keys() or ranks.keys() != counters.keys() or len(ops) != len(operators["ranks"]):
        raise ValueError("step, operator and PMU captures must identify the same distinct ranks")
    rows = []
    for rank, entry in sorted(ranks.items()):
        intervals = entry["steps"]
        periods = [number(s["period_ms"], "period", positive=True) for s in intervals]
        timings = [number(s["comm_without_other_ops_ms"], "communication") for s in intervals]
        if not periods or any(c > p for c, p in zip(timings, periods)):
            raise ValueError("invalid communication interval")
        # N boundaries observed for N-1 complete periods in this export.
        launches, remainder = divmod(ops[rank]["moe_launches"], len(intervals) + 1)
        pmu = counters[rank]["counters"]
        if remainder or not launches or any(pmu[key]["samples"] != ops[rank]["moe_launches"]
                                            for key in ("aic_mte2_time(us)", "aic_mac_time(us)")):
            raise ValueError(f"inconsistent fusion launch/sample counts for {rank}")
        shapes = counters[rank]["shape_counts"]
        observed = {op["shape"]: op["count"] for op in ops[rank]["hot_groups"] if op["op"] == "CloudMoeFusion"}
        if observed != shapes or sum(shapes.values()) != ops[rank]["moe_launches"]:
            raise ValueError(f"PMU and operator shapes disagree for {rank}")
        rows.append({"rank": rank, "steps": len(periods), "period_ms": median(periods), "max_period_ms": max(periods),
                     "comm_only_ms": median(timings), "fusion_ms": median(s["CloudMoeFusion"] for s in intervals),
                     "launches_per_step": launches, "shape_counts": shapes,
                     "mte2_proxy_ms": launches * number(pmu["aic_mte2_time(us)"]["median"], "MTE2") / 1000,
                     "mac_proxy_ms": launches * number(pmu["aic_mac_time(us)"]["median"], "MAC") / 1000})
    metrics = {key: median(r[key] for r in rows) for key in ("period_ms", "comm_only_ms", "fusion_ms", "mte2_proxy_ms", "mac_proxy_ms")}
    runs = [r for r in business["runs"] if r["kernel"] == control]
    if len(runs) < 2 or len({r["offered_rps"] for r in runs}) != 1:
        raise ValueError("the control needs repeated rounds at one offered rate")
    for r in runs:
        if (r["completed"] != 100 or r["failed"] or r["total_input_tokens"] != 1200000 or r["total_output_tokens"] != 70000
                or r["completed_rps_per_physical_card"] < qps_floor or business["images_per_request"] != 15
                or not math.isclose(r["completed"] / r["duration_s"] / cards, r["completed_rps_per_physical_card"], abs_tol=1e-6)):
            raise ValueError(f"control round does not qualify: {r['run']}")
    draft = sum(r["spec_counters"]["drafts"] for r in runs)
    accepted = sum(r["spec_counters"]["accepted_tokens"] for r in runs)
    depth = {r["spec_counters"]["draft_tokens"] / number(r["spec_counters"]["drafts"], "drafts", positive=True) for r in runs}
    if len(depth) != 1 or accepted < 0 or accepted > sum(r["spec_counters"]["draft_tokens"] for r in runs):
        raise ValueError("control must have consistent draft depth and valid acceptance counters")
    emitted = 1 + accepted / draft
    tpot = mean(number(r["mean_tpot_ms"], "TPOT", positive=True) for r in runs)
    # Choose what to probe first, with neither an assumed kernel speedup nor an assumed MTP acceptance uplift.
    expert = max(metrics["mac_proxy_ms"], metrics["mte2_proxy_ms"])
    priority = "expert_gemm" if expert > metrics["comm_only_ms"] else "communication_overlap"
    return {"priority": priority, "expert_focus": "weight tile supply" if metrics["mte2_proxy_ms"] > metrics["mac_proxy_ms"] else "Cube computation",
            "rule": "Compare typical exposed communication with the larger of the expert MAC and MTE2 activity proxies. Prefer the larger diagnostic window. PMU activity includes overlap and MTE2 is not exclusively weight reads. MTP has no measured depth contrast.",
            "per_rank": rows, "median_of_ranks": metrics,
            "comm_to_expert_proxy_ratio": metrics["comm_only_ms"] / expert if expert else None,
            "rank_votes_expert": sum(max(r["mac_proxy_ms"], r["mte2_proxy_ms"]) > r["comm_only_ms"] for r in rows), "business": {"control": control, "model": business["model"],
            "kernel_sha256": business["kernel_sha256"][control], "fixture_sha256": business["request_file_sha256"],
            "topology": business["topology"], "physical_cards": cards, "rounds": len(runs), "tpot_ms": tpot,
            "completed_qps_range": [min(r["completed_rps_per_physical_card"] for r in runs), max(r["completed_rps_per_physical_card"] for r in runs)],
            "draft_depth": depth.pop(), "emitted_per_verify": emitted, "target_ms": target_ms,
            "required_emitted_at_fixed_verify_cost": emitted * tpot / target_ms,
            "min_round_qps_per_card": qps_floor},
            "mtp_status": "unranked: one observed draft depth; measure both verify cost and emitted tokens under a depth change",
            "limitations": ["Per-rank medians retain long periods in the source distribution; ranks are not independent replications.",
                            "Profiled step time and uninstrumented TPOT come from separate runs; never sum them.",
                            "Archive paths identify a capture, not an attestation of the live binary. Verify the control digest before A/B."]}


def consider_mtp_trial(result, trial, control_doc, control):
    """Promote a measured depth hypothesis above counter-based hypotheses only for a matched A/B."""
    if trial.get("only_change") != "num_speculative_tokens":
        raise ValueError("MTP trial must declare a depth-only change")
    for field in ("request_file_sha256", "model", "topology", "images_per_request", "max_concurrency", "hardware"):
        if trial[field] != control_doc[field]:
            raise ValueError(f"MTP experiment differs in {field}")
    if trial["kernel_sha256"] != control_doc["kernel_sha256"][control]:
        raise ValueError("MTP experiment uses another operator binary")
    base = [r for r in control_doc["runs"] if r["kernel"] == control]
    rows = trial["runs"]
    if len(rows) < 2:
        raise ValueError("MTP experiment requires repeated timed rounds")
    business = result["business"]
    depths = set()
    tokens = []
    times = []
    for row in rows:
        qps = row["completed"] / number(row["duration_s"], "duration", positive=True) / business["physical_cards"]
        if (row["completed"] != 100 or row["failed"] or row["offered_rps"] != base[0]["offered_rps"]
                or row["total_input_tokens"] != 1200000 or row["total_output_tokens"] != 70000
                or qps < business["min_round_qps_per_card"] or row["median_ttft_ms"] >= 550):
            raise ValueError("MTP trial round does not match the timed workload gates")
        spec = row["spec_counters"]
        drafts = number(spec["drafts"], "drafts", positive=True)
        proposed = number(spec["draft_tokens"], "proposed", positive=True)
        accepted = number(spec["accepted_tokens"], "accepted")
        if accepted > proposed:
            raise ValueError("invalid MTP acceptance")
        depths.add(proposed / drafts)
        tokens.append(1 + accepted / drafts)
        times.append(number(row["mean_tpot_ms"], "TPOT", positive=True))
    if len(depths) != 1 or business["draft_depth"] in depths:
        raise ValueError("MTP comparison must use a single different depth")
    result["mtp_trial"] = {"depth": depths.pop(), "tpot_range_ms": [min(times), max(times)],
                           "mean_tokens_per_verify": mean(tokens)}
    if max(times) < min(r["mean_tpot_ms"] for r in base) and min(tokens) > business["emitted_per_verify"]:
        result["priority"] = "mtp"
        result["mtp_status"] = "prioritize independent validation: a matched depth trial improved both token yield and every timed TPOT round"
    else:
        result["mtp_status"] = "depth trial did not separate on both TPOT and token yield"


def run(args):
    out = Path(args.out)
    if bool(args.production_routing) != bool(args.control_probe):
        raise ValueError("provide both production-routing and control-probe for a routing comparison")
    if not all(PurePosixPath(p).is_absolute() for p in (args.execution_dir, args.code_dir)):
        raise ValueError("execution-dir and code-dir must be absolute execution-host paths")
    suffixes = ("target-step-profile", "target-operator-profile", "MoE-target-counters", "target-completed-QPS")
    files = [Path(args.archive) / f"A3-W8A8-{s}.json" for s in suffixes]
    data = [f.read_bytes() for f in files]
    result = analyze(*(json.loads(b) for b in data), args.control, cards=8, qps_floor=0.2, target_ms=9)
    result["inputs_sha256"] = {f.name: hashlib.sha256(b).hexdigest() for f, b in zip(files, data)}
    if getattr(args, "roofline_input", None):
        from .roofline import read_report
        result["roofline"] = read_report(args.roofline_input, replay=result)
    else:
        result["roofline"] = {"status": "insufficient_evidence", "required": [
            "per-die dense INT8 compute ceiling and HBM bandwidth with source",
            "same invocation and rank: useful operation count (or active expert GEMM shapes) and HBM read+write bytes",
            "aligned device duration to compare achieved performance with the model",
        ]}
    if len(result["per_rank"]) != 8:
        raise ValueError("the A3 TP4 DP2 replay requires all eight decode ranks")
    if args.mtp_trial:
        trial = Path(args.mtp_trial).read_bytes()
        consider_mtp_trial(result, json.loads(trial), json.loads(data[-1]), args.control)
        result["inputs_sha256"][Path(args.mtp_trial).name] = hashlib.sha256(trial).hexdigest()
    bundle = Path(args.archive) / "A3-W8A8-MoE-kernels.zip"
    with zipfile.ZipFile(bundle) as z:
        manifest = json.loads(z.read("manifest.json"))
        parent = result["business"]["kernel_sha256"]
        if not any(k.endswith(".o") and v == parent and hashlib.sha256(z.read(k)).hexdigest() == parent
                   for k, v in manifest["sha256"].items()):
            raise ValueError("binary bundle does not contain the measured control")
        result["inputs_sha256"][bundle.name] = hashlib.sha256(bundle.read_bytes()).hexdigest()
        result["image"] = manifest["image"]
        result["image_digest"] = manifest["image_id_or_digest_as_measured"]
        probe = z.read("validation/probe.py").decode()
        cases = "((4,False),(8,False),(8,True),(16,False))"
        if cases not in probe:
            raise ValueError("unknown archived probe case layout")
        contract = callsite_contract(result, json.loads(data[1]), hashlib.sha256(z.read("validation/probe.py")).hexdigest())
        probe = probe.replace(cases, repr(CASES))
        if contract["calls_with_covered_shape"] is not None:
            probe = probe.replace("    us=[]", "    record['tokens_per_local_expert'] = counts.cpu().tolist()\n    us=[]")
    out.mkdir(parents=True, exist_ok=False)
    write_text_atomic(out / "probe.py", probe)
    write_text_atomic(out / "compare.py", Path(__file__).with_name("compare_moe_probe.py").read_text(encoding="utf8"))
    with zipfile.ZipFile(bundle) as z:
        patches = manifest["stage_patches"].get("prefix", []) if control_is_prefix(manifest, parent) else []
        for name in ["build/param.json", "build/dynamic/cloud_moe_fusion.py", *patches]:
            if PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts or "\\" in name:
                raise ValueError("invalid build bundle member")
            dest = out / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(name))
        original = z.read("build/as-run.sh").decode().splitlines()
        compiler, = [line for line in original if line.startswith("asc_opc ")]
        build = """#!/usr/bin/env bash
set -eo pipefail
: "${BUILD_KERNEL_SRC:?set to the absolute CloudMoeFusion .cpp in the prepared isolated worktree}"
: "${ASCEND_CUSTOM_OPP_PATH:?set to the isolated vendor OPP}"
test -f "$BUILD_KERNEL_SRC"
case "$BUILD_KERNEL_SRC" in /*) ;; *) exit 2 ;; esac
package=$(cd "$(dirname "$0")" && pwd)
mkdir "$1"
cd "$1"
cp -r "$package/build/dynamic" "$package/build/param.json" .
mkdir bin
vendor="$ASCEND_CUSTOM_OPP_PATH"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_CUSTOM_OPP_PATH="$vendor"
"""
        write_text_atomic(out / "build.sh", build + compiler + "\n")
    frozen = ["probe.py", "compare.py", "build.sh", "build/param.json", "build/dynamic/cloud_moe_fusion.py", *patches]
    sha = freeze_contract(out, contract, frozen)
    result["callsite_contract"] = {"file": "callsite-contract.json", "sha256": sha,
                                   "matched_shape_calls": contract["calls_with_covered_shape"],
                                   "recorded_calls": contract["recorded_calls"], "evidence_needed": contract["evidence_needed"]}
    if args.production_routing:
        from .routing_evidence import compare_routing
        routing = compare_routing(out, sha, args.production_routing, args.control_probe)
        write_json_atomic(out / "routing-comparison.json", routing)
        result["callsite_contract"]["routing_comparison"] = {
            "file": "routing-comparison.json", "sha256": hashlib.sha256((out / "routing-comparison.json").read_bytes()).hexdigest(),
            "data_kind": routing["data_kind"], "sampled_calls": routing["sampled_calls"],
            "calls_with_exact_count_match": routing["calls_with_exact_count_match"],
        }
    write_json_atomic(out / "decision.json", result)
    from .capacity import archive_report
    from .performance_html import write_performance
    business = result["business"]
    try:
        cap = archive_report(json.loads(data[-1]), args.control, 8, 550, 9)
        capacity_note = ""
    except (KeyError, ValueError) as exc:
        cap = None
        capacity_note = f" · 缺少可用于容量评估的轮次记录（{exc}）"
    write_performance(out / "performance.html", cap, result["roofline"], callsite=contract,
                      context=f"{business['model']} · {business['topology']} · 8 张物理卡 · 12K 输入 / 15 图 / 700 输出 · {args.control}{capacity_note}")
    handoff(out, result, args.execution_dir, args.code_dir, manifest["tiling_key"])
    launch = f"""#!/usr/bin/env bash
set -eu
: "${{CANNBOT_ROOT:?set to the CANNBot checkout on the authorized execution host}}"
package=$(cd "$(dirname "$0")" && pwd)
test "$package" = {shlex.quote(args.execution_dir)}
test -d {shlex.quote(args.code_dir)}
mkdir "$1"
run_dir=$(cd "$1" && pwd)
cd "$package"
python3 "$CANNBOT_ROOT/harness/workflow-orchestrator/scripts/orchestrator.py" --yaml "$package/workflow.yaml" --work-dir "$run_dir" --provider opencode --prompt "Run the isolated experiment in $package/optimization-request.json and write the verification report."
python3 "$CANNBOT_ROOT/harness/workflow-orchestrator/scripts/poll_workflow.py" --work-dir "$run_dir"
"""
    write_text_atomic(out / "launch.sh", launch)
    print(f"{result['priority']}: {out.resolve()}")


def control_is_prefix(manifest, parent):
    return any(key.startswith("prefix/") and key.endswith(".o") and value == parent
               for key, value in manifest["sha256"].items())


def decode_experiment_note(direction):
    return ("In the MM1 specialization of CloudMoeFusion double only the L1 K tile size relative to the reproduced control for the observed small-M path. If unsupported, report the resource constraint and stop this variant. "
            "Record the original value and the legality, L1 footprint and fetch count of the alternative. "
            "Hold MM2, routing, accumulation semantics, HCCL, flags and MTP constant. Inspect generated code and "
            "MTE2/MAC counters to distinguish weight-tile supply from waits. Do not repeat first-weight prefetch."
            if direction == "expert_gemm" else "First attribute communication-only windows to individual collectives per rank, excluding the long stall as a separate stratum. "
            "Select one TP collective, identify its producer, consumer and independent compute. Move only its wait to the first true consumer; "
            "if no independent work exists report that result. Recheck dependencies, stream ordering and graph replay.")


def handoff(out, result, location, source, tiling):
    base = shlex.quote(location)
    business = result["business"]
    expert = result["priority"] == "expert_gemm"
    note = decode_experiment_note(result["priority"])
    if result["priority"] == "mtp":
        task = KernelTask(kernel="MTP depth validation", backend="ops-perf-optimize", soc="Ascend910_9391", heads=[],
                          evidence=f"Read {location}/decision.json", serving_evidence={**result["mtp_trial"], "roofline": result.get("roofline")},
                          note="Coordinate a depth-only A/B/B/A using the recorded control and trial depth. Use the unchanged weights and binary, actual completed QPS, TTFT, TPOT, emitted tokens per verification and full GPQA/MME. The EP8 probe cannot validate an MTP change.")
        write_cannbot_workflow(task, out, code_dir=source, execution_dir=location)
        return
    command = f'torchrun --standalone --nproc-per-node=8 {base}/probe.py "$RESULT_DIR"'
    task = KernelTask(kernel="CloudMoeFusion" if expert else "Decode TP collective scheduling",
                      backend="ops-perf-optimize", evidence=f"Read {location}/decision.json with per-rank counters and hashes.",
                      note=note, heads=[], soc="Ascend910_9391", serving_evidence={
                          "callsite_contract": result["callsite_contract"],
                          "roofline": result.get("roofline"),
                          "priority": result["priority"], "reference": business, "timings": result["median_of_ranks"],
                          "tiling_key": tiling, "image_digest": result["image_digest"],
                          "setup": "Use an isolated copy of the matching operator/serving source and vendor OPP. Rebuild the control and match its binary SHA before profiling. Point the compiler at the edited source and verify the candidate digest actually loaded in each D worker.",
                          "order": ["A1", "B1", "B2", "A2"], "controls": "Build A from image stock plus the bundled patches in numeric order when reproducing prefix. Reuse the same A binary in both legs and the same B binary in both legs. Record isolated loaded-object hashes, NPU clock policy and rank mapping per leg.", "cases": "EP8; rows 4,8,14,16; 14 uniform and skewed/masked; all active outputs and expert counts on every rank",
                          "promotion": "Remeasure 100 x (12K input, 15 images, 700 output) per round at 1.9 offered RPS. Require completed >=0.2 per physical card each round, TTFT p50 <550 ms, repeatable lower mean TPOT and full GPQA/MME each >= paired baseline. Final target 9 ms.",
                          "scope": "Direct operator probe tests expert changes. A scheduling change additionally requires two matched end-to-end timelines showing reduced exposed communication."},
                      commands={"verify_inputs": f"rsi-ascend verify-probe --bundle {base} --sha256 {result['callsite_contract']['sha256']}",
                                "build": f'Set BUILD_KERNEL_SRC and ASCEND_CUSTOM_OPP_PATH to isolated variant paths. Run bash {base}/build.sh "$NEW_BUILD_DIR".',
                                "correctness_and_benchmark": f'With the selected isolated OPP active in a fresh process, set RESULT_DIR to a new A1/B1/B2/A2 directory, mkdir -p "$RESULT_DIR", then run {command}.',
                                "compare": f'python3 {base}/compare.py "$RESULT_ROOT"'})
    write_cannbot_workflow(task, out, code_dir=source, execution_dir=location)
