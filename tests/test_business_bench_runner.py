"""Coordinator adapter for the exact HTTP-image business benchmark."""

import json

import pytest

from rsi_ascend.bench import BusinessMmBenchRunner, make_bench_runner
from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult
from rsi_ascend.measurement import BenchError


class FakeExecutor:
    def __init__(self, document):
        self.document = document
        self.commands = []

    def run(self, command, **kwargs):
        self.commands.append(command)
        return CommandResult("business-mm", 0, json.dumps(self.document), "", 1.0)

    def read_text(self, path, **kwargs):
        return json.dumps(self.document)


@pytest.mark.parametrize("output_length", [700, 699])
def test_business_mm_runner_uses_prepared_requests_and_parses_metrics(output_length):
    document = {
        "num_prompts": 2,
        "completed": 2,
        "input_lens": [12000, 12000],
        "output_lens": [700, output_length],
        "duration": 4.0,
        "request_throughput": 0.5,
        "output_throughput": 350.0,
        "mean_ttft_ms": 500.0,
        "median_ttft_ms": 450.0,
        "mean_tpot_ms": 8.0,
        "median_tpot_ms": 7.5,
    }
    cfg = Config({
        "model": {"path": "m"},
        "executor": {"kind": "ssh"},
        "server": {"port": 25570},
        "workload": {"input_len": 12000, "output_len": 700, "num_prompts": 2, "max_concurrency": 16, "request_rate": 2.15},
        "bench": {"kind": "business-mm", "business_mm_requests": "/data/business/requests.json", "business_mm_stage_metrics": True},
    })
    executor = FakeExecutor(document)
    runner = make_bench_runner(cfg, executor)
    assert isinstance(runner, BusinessMmBenchRunner)
    if output_length != 700:
        with pytest.raises(BenchError, match="expected 700 tokens per request in output_lens"):
            runner.run_round("baseline-r1", stack_fingerprint="fp", out_dir="/data/out")
        return
    metrics = runner.run_round("baseline-r1", stack_fingerprint="fp", out_dir="/data/out")
    command = executor.commands[0]
    assert command[command.index("--output-tokens") + 1] == "700"
    assert command[command.index("--max-concurrency") + 1] == "16"
    assert command[command.index("--request-rate") + 1] == "2.15"
    assert command[command.index("--url") + 1] == "http://127.0.0.1:25570"
    assert command[command.index("--output") + 1] == "/data/out/baseline-r1.json"
    assert command[command.index("--details") + 1] == "/data/out/baseline-r1-details.json"
    assert command[command.index("--pd-stage-profile") + 1] == "/data/out/baseline-r1-pd-stages.json"
    assert metrics.request_tps == 0.5
    assert metrics.ttft_p50_ms == 450.0
    assert metrics.tpot_avg_ms == 8.0
