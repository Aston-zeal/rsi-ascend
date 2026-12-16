"""Command line entry point: ``rsi-ascend <command>`` or ``python -m rsi_ascend``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .config import Config, ConfigError, load_config
from .state import load_state
from .util import write_text_atomic

EXAMPLE_TARGET = """# rsi-ascend target file. Only the keys you set differ from the defaults;
# run `rsi-ascend init --out target.yaml` to start from this template.
session:
  name: qwen3-8b-ascend
  work_dir: ./runs/qwen3-8b
  budget_minutes: 240
  max_cycles: 3
model:
  path: Qwen/Qwen3-8B
  precision: bf16
  tensor_parallel: 1
framework:
  name: vllm-ascend
  # Replace with your git checkout; required for source patches and kernel work.
  checkout: /opt/vllm-ascend
hardware:
  npus: 1
  # ASCEND_RT_VISIBLE_DEVICES, e.g. "0,1"
  visible_devices: null
base:
  serve_args:
    max-model-len: 32768
  additional_config: {}
  env:
    TASK_QUEUE_ENABLE: "2"
    CPU_AFFINITY_CONF: "1"
    PYTORCH_NPU_ALLOC_CONF: expandable_segments:True
workload:
  dataset: random
  input_len: 1024
  output_len: 256
  num_prompts: 200
  request_rate: inf
slo:
  ttft_p99_ms: null
  tpot_p99_ms: null
objective:
  primary_metric: output_tps
  accuracy:
    enabled: true
    # A command that prints one score (the last number on stdout is used),
    # e.g. an lm-eval or GSM8K evaluation against the running server.
    kind: null
    command: null
    tolerance: 0.05
agent:
  # dsh | claude-code | codex | mock
  backend: dsh
cannbot:
  # CANNBot checkouts used by the primary operator-optimization path.
  root: /opt/cannbot
  skills_root: /opt/cannbot-skills
  # CANNBot first: ops-perf-optimize | triton-op-generator | agent | mock
  # agent = CANNBot skills with supplementary msAgent profiling/validation.
  kernel_backend: ops-perf-optimize
  # Full triton-op-generator Phase 0-7 settings (when kernel_backend is triton-op-generator).
  install_plugin: true                 # project-local install into kernel/<attempt>/project
  skip_dependency_repos: false
  knowledge_root: null                 # optional existing cannbot-knowledge checkout
  plugin_timeout_s: 7200
  metric_mode: speedup                 # speedup | mfu
  target_speedup: 1.05
  target_mfu: 60
  target_policy: each_required_case    # or geometric_mean
  single_launch_required: false
msagent:
  # Optional checkout of gitcode.com/Ascend/msagent (26.2.0 or later).
  skills_root: null
  skills:
    - ops-performance-tuning
    - msot-msopprof-operator-profiler
  extra_skills: []
kg_tools:
  # Optional online read-only Ascend KG retrieval. Disabled by default.
  enabled: false
  root: null
  api_key_env: ASCEND_KG_API_KEY
kernel:
  # Direct-operator commands, never vllm serve. Null means "evidence missing".
  build_command: null
  correctness_command: null
  benchmark_command: null
  warmup: 3
  repeat: 20
  # Existing NPU Triton kernel for the full CANNBot plugin, relative to framework.checkout.
  # Example: vllm_ascend/ops/triton/attention/example.py
  target_path: null
"""

EXAMPLE_MOCK_TARGET = """# Offline demo: no NPU, no agent, no server. Everything is simulated.
session:
  name: mock-demo
  work_dir: ./runs/mock-demo
  budget_minutes: 60
  max_cycles: 2
model:
  path: Qwen/Qwen3-8B
framework:
  checkout: null
hardware:
  type: mock-910b
  npus: 1
probe:
  kind: mock
server:
  kind: mock
bench:
  kind: mock
profile:
  kind: mock
  enabled: true
objective:
  accuracy:
    enabled: true
    kind: mock
agent:
  backend: mock
  mock_script: null  # null uses the demo packaged inside the wheel
  turn_timeout_s: 5
# Simulated rounds are instant; the defaults assume real benchmarks.
measurement:
  round_cost_estimate_s: 1
  launch_cost_estimate_s: 1
cannbot:
  kernel_backend: mock
levers:
  source_patch: false
"""


def _config(args: argparse.Namespace) -> Config:
    try:
        return load_config(args.target)
    except (ConfigError, RuntimeError, ValueError) as exc:
        sys.exit(f"error: {exc}")
    raise AssertionError("unreachable")


def _print_summary(result: dict[str, Any]) -> None:
    gain = result.get("total_gain_pct")
    print(
        f"session {result['session_id']}: {result['primary_metric']} {_num(result.get('baseline'))} -> {_num(result.get('final'))}"
        f" ({'n/a' if gain is None else f'{gain:+.2f}'}%), {result['attempts']} attempts, stop: {result.get('stop_reason')}"
    )
    print(f"report: {result['report_path']}")


def _num(value: Any) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def cmd_init(args: argparse.Namespace) -> None:
    out = Path(args.out)
    if out.exists() and not args.force:
        sys.exit(f"error: {out} exists (use --force to overwrite)")
    write_text_atomic(out, EXAMPLE_MOCK_TARGET if args.mock else EXAMPLE_TARGET)
    print(f"wrote {out}")


def cmd_run(args: argparse.Namespace) -> None:
    from .loop import Coordinator, CoordinatorError

    cfg = _config(args)
    try:
        coordinator = Coordinator(cfg, resume=not args.fresh)
        state = coordinator.run()
    except CoordinatorError as exc:
        sys.exit(f"error: {exc}")
    from .report import write_report

    result = write_report(cfg, state, cfg.work_dir(), stop_reason=state.stop_reason)
    _print_summary(result)


def cmd_status(args: argparse.Namespace) -> None:
    cfg = _config(args)
    path = cfg.work_dir() / "state.json"
    if not path.is_file():
        sys.exit(f"error: no session found at {path}")
    state = load_state(path)
    metric = str(cfg.get("objective.primary_metric"))
    print(f"session {state.session_id}: phase {state.phase}, cycle {state.cycle}, {len(state.attempts)} attempts, stop: {state.stop_reason}")
    print(f"baseline {state.baseline_record.primary(metric) if state.baseline_record else None} -> current {state.current_metric} ({metric})")
    for step in state.stack:
        print(f"  [{step.verdict}] {step.name} ({step.lever}) {step.gain_pct:+.2f}%")


def cmd_report(args: argparse.Namespace) -> None:
    from .report import write_report

    cfg = _config(args)
    path = cfg.work_dir() / "state.json"
    if not path.is_file():
        sys.exit(f"error: no session found at {path}")
    state = load_state(path)
    result = write_report(cfg, state, cfg.work_dir(), stop_reason=state.stop_reason)
    _print_summary(result)


def cmd_check(args: argparse.Namespace) -> None:
    from .loop import Coordinator

    cfg = _config(args)
    print("target file: ok")
    if args.config_only:
        return

    try:
        coordinator = Coordinator(cfg, resume=True)
        problems = coordinator.check()
    except Exception as exc:  # noqa: BLE001 - a diagnostic command reports, it does not crash
        sys.exit(f"error: {exc}")
    for problem in problems:
        print(f"problem: {problem}")
    if not problems:
        print("agent backend: ready")
    if cfg.get("probe.kind") != "mock":
        result = coordinator.executor.run("npu-smi info", timeout_s=30)
        print(f"npu-smi info: exit {result.returncode}")
        print("\n".join(result.stdout.splitlines()[:12]))
    print(f"work dir: {cfg.work_dir()}")


def cmd_kb(args: argparse.Namespace) -> None:
    from .recipe_kb import RecipeKB

    path = Path(args.path) if args.path else None
    if path is None:
        cfg = _config(args)
        path = Path(cfg.get("kb.path") or cfg.work_dir() / "recipe_kb.sqlite3")
    if not path.is_file():
        sys.exit(f"error: no knowledge base at {path}")
    metrics = (None, "tpot_avg_ms") if args.path else (cfg.get("objective.primary_metric"),)
    for recipe in (row for metric in metrics for row in RecipeKB(path, metric=metric).all()):
        lessons = len(recipe.what_worked) + len(recipe.what_failed) + len(recipe.pitfalls)
        print(f"{recipe.identity.canonical_id()}  best={recipe.best_metric} ({recipe.metric_name})  sessions={recipe.sessions}  lessons={lessons}")


def cmd_visualize(args: argparse.Namespace) -> None:
    from .visualize import write_visualization

    if args.work_dir:
        work_dir = Path(args.work_dir)
    elif args.target:
        work_dir = _config(args).work_dir()
    else:
        sys.exit("error: provide --target or --work-dir")
    try:
        png = None
        if args.png is not None:
            from .visualize_png import write_metric_png

            png = write_metric_png(work_dir, out=None if args.png is True else args.png)
        out = write_visualization(work_dir, out=args.out, png_path=png)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"error: {exc}")
    print(f"visualization: {out}")
    if png is not None:
        print(f"metrics image: {png}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rsi-ascend", description="Sub-iteration closed-loop tuning for vLLM-Ascend.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="write an example target file")
    init.add_argument("--out", default="target.yaml")
    init.add_argument("--mock", action="store_true", help="write an offline demo target instead")
    init.add_argument("--force", action="store_true")
    init.set_defaults(func=cmd_init)

    from .decode_replay import run as replay_decode
    replay = sub.add_parser("replay-decode", help="replay an archived A3 W8A8 decode capture locally and prepare a CANNBot workflow")
    replay.add_argument("--archive", required=True, help="directory containing A3-W8A8 target profile, PMU, business measurements and kernel bundle")
    replay.add_argument("--out", required=True, help="new local output directory")
    replay.add_argument("--mtp-trial", help="optional matched depth-only business A/B trial JSON")
    replay.add_argument("--roofline-input", type=Path, help="matched single-die INT8 compute and HBM evidence")
    replay.add_argument("--production-routing", type=Path, help="sampled EP8 production call records")
    replay.add_argument("--control-probe", type=Path, help="control probe rank files and provenance")
    replay.add_argument("--control", default="moe-prefix")
    replay.add_argument("--execution-dir", required=True, help="future absolute path of the bundle on the execution host")
    replay.add_argument("--code-dir", required=True, help="future isolated source worktree path on the execution host")
    replay.set_defaults(func=replay_decode)

    from .capacity import command as capacity_command
    capacity = sub.add_parser("slo-capacity", help="estimate a latency-constrained capacity from W8A8 business rounds")
    capacity.add_argument("--input", required=True, type=Path)
    capacity.add_argument("--out", required=True, type=Path)
    capacity.add_argument("--html", type=Path, help="also write an offline visual capacity report")
    capacity.add_argument("--cards", required=True, type=int, help="total P and D physical cards")
    capacity.add_argument("--control", default="moe-prefix")
    capacity.add_argument("--ttft-ms", type=float, default=550)
    capacity.add_argument("--tpot-ms", type=float, default=9)
    capacity.set_defaults(func=capacity_command)

    from .roofline import command as roofline_command
    roofline = sub.add_parser("roofline", help="model compute and HBM ceilings for single-die operator samples")
    roofline.add_argument("--input", type=Path, required=True)
    roofline.add_argument("--out", type=Path, required=True)
    roofline.add_argument("--html", type=Path, help="also write a standalone visual operator report")
    roofline.set_defaults(func=roofline_command)

    from .probe_contract import verify_command
    verify = sub.add_parser("verify-probe", help="check a frozen probe against the SHA-256 recorded by the coordinator")
    verify.add_argument("--bundle", required=True)
    verify.add_argument("--sha256", required=True)
    verify.set_defaults(func=verify_command)

    from .reference_gate import DEFAULT_ABS_TOL, DEFAULT_REL_TOL
    from .reference_gate import command as reference_command
    reference = sub.add_parser(
        "check-operator-reference",
        help="compare a candidate operator result with the independent CPU contract reference",
    )
    reference.add_argument("--case", required=True, type=Path, help="contract case JSON or YAML")
    reference.add_argument("--result", required=True, type=Path, help="candidate result JSON")
    reference.add_argument("--out", type=Path, help="also write the report as JSON")
    reference.add_argument("--abs-tol", type=float, default=DEFAULT_ABS_TOL)
    reference.add_argument("--rel-tol", type=float, default=DEFAULT_REL_TOL)
    reference.set_defaults(func=reference_command)

    from .external_acceptance import command as acceptance_command
    acceptance = sub.add_parser(
        "external-acceptance",
        help="read RSIBench-Infra task contracts and judge retained verifier rewards",
    )
    acceptance_actions = acceptance.add_subparsers(dest="acceptance_action", required=True)
    acceptance_list = acceptance_actions.add_parser(
        "list", help="list task contracts in a local RSIBench-Infra clone"
    )
    acceptance_list.add_argument("--root", required=True, type=Path, help="local clone of the suite")
    acceptance_list.set_defaults(func=acceptance_command)
    acceptance_judge = acceptance_actions.add_parser("judge", help="judge one verifier reward.json")
    acceptance_judge.add_argument("--root", required=True, type=Path)
    acceptance_judge.add_argument("--task", required=True, help="e.g. rsibench/infer-qwen3p8-27b")
    acceptance_judge.add_argument(
        "--result", required=True, type=Path,
        help="reward.json, or a directory containing exactly one",
    )
    acceptance_judge.add_argument(
        "--compliance", choices=("passed", "failed", "missing"),
        help="explicit compliance judgment for this result",
    )
    acceptance_judge.set_defaults(func=acceptance_command)

    from .ascend_kb import CATEGORIES, LEVERS
    from .ascend_kb import command as ascend_kb_command
    from .state import PHASES
    ascend_kb = sub.add_parser(
        "ascend-kb", help="search the packaged Ascend knowledge references"
    )
    ascend_kb_actions = ascend_kb.add_subparsers(dest="ascend_kb_action", required=True)
    ascend_kb_list = ascend_kb_actions.add_parser("list", help="list every packaged entry")
    ascend_kb_list.add_argument("--category", choices=CATEGORIES)
    ascend_kb_list.set_defaults(func=ascend_kb_command)
    ascend_kb_search = ascend_kb_actions.add_parser("search", help="rank entries for a query")
    ascend_kb_search.add_argument("query", nargs="?", default="")
    ascend_kb_search.add_argument("--category", choices=CATEGORIES)
    ascend_kb_search.add_argument("--phase", choices=PHASES)
    ascend_kb_search.add_argument("--lever", choices=LEVERS)
    ascend_kb_search.add_argument("--limit", type=int)
    ascend_kb_search.set_defaults(func=ascend_kb_command)
    ascend_kb_show = ascend_kb_actions.add_parser("show", help="print one entry")
    ascend_kb_show.add_argument("entry_id")
    ascend_kb_show.set_defaults(func=ascend_kb_command)

    from .worktree import restore_source
    restore = sub.add_parser("restore-decode-source", help="rebuild a saved decode source patch in a fresh local worktree")
    for flag in ("checkout", "base-commit", "patch", "sha256", "out"):
        restore.add_argument("--" + flag, required=True)
    restore.set_defaults(func=restore_source)

    from .routing_evidence import compare_command
    routing = sub.add_parser("compare-probe-routing", help="compare production and control probe expert counts locally")
    routing.add_argument("--bundle", required=True)
    routing.add_argument("--sha256", required=True)
    routing.add_argument("--production", required=True)
    routing.add_argument("--control-probe", required=True)
    routing.add_argument("--out", required=True)
    routing.set_defaults(func=compare_command)

    run = sub.add_parser("run", help="run (or resume) a session")
    run.add_argument("--target", required=True)
    run.add_argument("--fresh", action="store_true", help="refuse to resume an existing session in the work dir")
    run.set_defaults(func=cmd_run)

    status = sub.add_parser("status", help="show the state of a session")
    status.add_argument("--target", required=True)
    status.set_defaults(func=cmd_status)

    report = sub.add_parser("report", help="rewrite report.md and summary.json")
    report.add_argument("--target", required=True)
    report.set_defaults(func=cmd_report)

    check = sub.add_parser("check", help="validate the target file and the environment")
    check.add_argument("--target", required=True)
    check.add_argument("--config-only", action="store_true")
    check.set_defaults(func=cmd_check)

    kb = sub.add_parser("kb", help="list knowledge-base recipes")
    kb.add_argument("--target")
    kb.add_argument("--path")
    kb.set_defaults(func=cmd_kb)

    visualize = sub.add_parser("visualize", help="render an interactive HTML report from a recorded session")
    visualize.add_argument("--target")
    visualize.add_argument("--work-dir")
    visualize.add_argument("--out")
    visualize.add_argument("--png", nargs="?", const=True, help="also render a PNG chart; optional output path")
    visualize.set_defaults(func=cmd_visualize)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
