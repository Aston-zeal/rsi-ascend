#!/usr/bin/env python3
"""Run one AISBench accuracy benchmark and emit its score as JSON."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

EXPECTED_CASES = {"gpqa": 198, "mme": 2374}


def latest(paths: list[Path]) -> Path:
    if not paths:
        raise RuntimeError("AISBench produced no result files")
    return max(paths, key=lambda path: path.stat().st_mtime)


def gpqa_score(work_dir: Path) -> dict[str, float]:
    path = latest(list(work_dir.rglob("summary/*.csv")))
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if "gpqa" in str(row.get("dataset", "")).lower() and row.get("metric") == "accuracy":
            for key, value in reversed(list(row.items())):
                if key in ("dataset", "version", "metric", "mode"):
                    continue
                return {"score": float(value)}
    raise RuntimeError(f"no GPQA accuracy row in {path}")


def mme_score(work_dir: Path) -> dict[str, float]:
    path = latest(list(work_dir.rglob("mme_results/mme_metrics.json")))
    data = json.loads(path.read_text(encoding="utf-8"))
    perception = float(data["Perception"]["total_score"])
    cognition = float(data["Cognition"]["total_score"])
    if perception == cognition == 0.0:
        responses = []
        for result_file in path.parent.glob("*.txt"):
            with result_file.open(encoding="utf-8") as stream:
                responses.extend(line.rsplit("\t", 1)[-1].strip().lower() for line in stream)
        if not any("yes" in response[:4] or "no" in response[:4] for response in responses):
            raise RuntimeError("MME returned zero with no gradeable yes/no predictions; verify the chat template settings")
    return {"score": perception + cognition, "perception": perception, "cognition": cognition}


def prediction_count(work_dir: Path, benchmark: str) -> int:
    files = work_dir.glob(f"*/predictions/rsi-qwen38-{benchmark}/*.jsonl")
    count = 0
    for path in files:
        if path.stem.endswith(("_details", "_failed")):
            continue
        with path.open(encoding="utf-8") as stream:
            count += sum(bool(line.strip()) for line in stream)
    if count != EXPECTED_CASES[benchmark]:
        raise RuntimeError(f"{benchmark} produced {count}/{EXPECTED_CASES[benchmark]} successful predictions in {work_dir}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=("gpqa", "mme"), required=True)
    parser.add_argument("--repo", default="/data/rsi-ascend/aisbench")
    parser.add_argument("--out-dir", default=os.environ.get("RSI_ACCURACY_OUT_DIR"))
    args = parser.parse_args()
    if not args.out_dir:
        raise SystemExit("RSI_ACCURACY_OUT_DIR or --out-dir is required")
    out_dir = Path(args.out_dir) / args.benchmark
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="attempt-", dir=out_dir))
    run_dir.chmod(0o755)
    executable = os.environ.get("AISBENCH_BIN", "/data/rsi-ascend/aisbench-venv/bin/ais_bench")
    dataset = "gpqa_gen_0_shot_str" if args.benchmark == "gpqa" else "rsi_mme_gen_base64"
    command = [
        executable,
        "--models", f"rsi_qwen38_{args.benchmark}",
        "--datasets", dataset,
        "--mode", "all",
        "--dump-eval-details",
        "--merge-ds",
        "-w", str(run_dir),
    ]
    with (run_dir / "aisbench.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=args.repo, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode != 0:
        raise SystemExit(f"AISBench exited with {completed.returncode}. See {run_dir / 'aisbench.log'}")
    count = prediction_count(run_dir, args.benchmark)
    result = gpqa_score(run_dir) if args.benchmark == "gpqa" else mme_score(run_dir)
    result["cases"] = count
    (run_dir / "score.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
