#!/usr/bin/env python3
"""Collect per-role Prometheus and CANN system evidence for one business workload."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen


PORTS = {"prefill": 25568, **{f"decode-{rank}": 25569 + 10 * rank for rank in range(4)}}
HISTOGRAMS = (
    "request_queue_time_seconds",
    "request_prefill_time_seconds",
    "request_decode_time_seconds",
    "request_inference_time_seconds",
    "time_to_first_token_seconds",
    "inter_token_latency_seconds",
    "mooncake_xfer_time_seconds",
    "mooncake_bytes_transferred",
)
COUNTERS = (
    "prompt_tokens_total",
    "generation_tokens_total",
    "prefix_cache_hits_total",
    "external_prefix_cache_hits_total",
    "mm_cache_queries_total",
    "mm_cache_hits_total",
    "spec_decode_num_drafts_total",
    "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total",
    "mooncake_num_failed_transfers_total",
)
SAMPLE = re.compile(r"^vllm:([\w:]+)(?:\{[^}]*\})?\s+([^\s]+)")


def read_metrics(port: int | str, path: Path) -> dict[str, float]:
    url = f"http://127.0.0.1:{port}/metrics" if isinstance(port, int) else port
    with urlopen(url, timeout=5) as response:
        body = response.read().decode("utf-8")
    path.write_text(body, encoding="utf-8")
    metrics: dict[str, float] = {}
    for line in body.splitlines():
        match = SAMPLE.match(line)
        if match:
            name, raw = match.groups()
            value = float(raw)
            if math.isfinite(value):
                metrics[name] = metrics.get(name, 0.0) + value
    return metrics


def summarize(before: dict[str, float], after: dict[str, float]) -> dict:
    deltas = {name: value - before[name] for name, value in after.items() if name in before and value >= before[name]}
    histograms = {}
    for name in HISTOGRAMS:
        count = deltas.get(f"{name}_count", 0.0)
        total = deltas.get(f"{name}_sum")
        if count > 0 and total is not None:
            histograms[name] = {"count": int(count), "mean": round(total / count, 6)}
    return {"histograms": histograms, "counters": {name: deltas[name] for name in COUNTERS if name in deltas}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--container", default="rsi-qwen38-a3")
    parser.add_argument("--bench-script", default="/data/rsi-ascend/scripts/business_mm_bench.py")
    parser.add_argument("--requests", default="/data/rsi-ascend/business-mm/requests.json")
    args = parser.parse_args()
    root = args.out_dir
    root.mkdir(parents=True, exist_ok=False)
    before = {role: read_metrics(port, root / f"{role}-before.prom") for role, port in PORTS.items()}

    profile_dir = root / "cann-system"
    profile_command = [
        "docker", "exec", args.container, "bash", "--noprofile", "--norc", "-c",
        'source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec msprof "$@"',
        "rsi-profile", f"--output={profile_dir}", "--sys-period=25", "--sys-devices=0,4,8,12",
        "--sys-hardware-mem=on", "--sys-io-profiling=on", "--ai-core=on", "--aic-mode=sample-based", "--aic-freq=10",
    ]
    benchmark = [
        sys.executable, args.bench_script, "--requests", args.requests, "--url", "http://127.0.0.1:25570",
        "--output-tokens", "700", "--num-requests", "100", "--max-concurrency", "32", "--timeout", "90",
        "--output", str(root / "profile-workload.json"), "--details", str(root / "profile-workload-details.json"),
    ]
    with (root / "msprof.log").open("w", encoding="utf-8") as profile_log:
        with subprocess.Popen(profile_command, stdout=profile_log, stderr=subprocess.STDOUT) as profiler:
            try:
                with (root / "workload.log").open("w", encoding="utf-8") as workload_log:
                    workload = subprocess.run(benchmark, stdout=workload_log, stderr=subprocess.STDOUT, timeout=300)
            finally:
                try:
                    profiler.wait(timeout=100)
                except subprocess.TimeoutExpired:
                    profiler.terminate()
                    try:
                        profiler.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        profiler.kill()
                        profiler.wait()
    after = {role: read_metrics(port, root / f"{role}-after.prom") for role, port in PORTS.items()}
    profile = {
        "purpose": "diagnostic capture; not a candidate measurement",
        "benchmark_returncode": workload.returncode,
        "msprof_returncode": profiler.returncode,
        "roles": {role: summarize(before[role], after[role]) for role in PORTS},
    }
    rendered = json.dumps(profile, indent=2, allow_nan=False)
    (root / "pd-stage-summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return workload.returncode


if __name__ == "__main__":
    raise SystemExit(main())
