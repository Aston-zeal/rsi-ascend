"""Tests for ``rsi_ascend.bench``: pytest, the standard library and a fake executor only."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import pytest

from rsi_ascend.bench import (
    AisBenchRunner,
    MockBenchRunner,
    VllmBenchServeRunner,
    make_bench_runner,
    parse_vllm_bench_serve,
    render_vllm_bench_command,
)
from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult, ExecError, Executor, join_command
from rsi_ascend.measurement import BenchError, BenchMetrics
from rsi_ascend.util import deep_merge


class FakeExecutor(Executor):
    """Scripted stand-in: answers ``run`` from a queue instead of starting any process."""

    kind = "fake"

    def __init__(self, results: Sequence[CommandResult | Exception] = ()) -> None:
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    def run(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, timeout_s: float | None = None) -> CommandResult:
        self.calls.append({"command": command, "cwd": cwd, "env": env, "timeout_s": timeout_s})
        outcome = self.results.pop(0) if self.results else CommandResult(join_command(command), 0, "", "", 0.25)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def start_background(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, log_path: str) -> dict[str, Any]:
        raise AssertionError("a benchmark must not start a server")

    def stop_background(self, handle: dict[str, Any], *, grace_s: float = 15.0) -> None:
        raise AssertionError("a benchmark must not stop a server")

    def http_get(self, url: str, *, timeout_s: float = 5.0) -> tuple[int, str]:
        raise AssertionError("a benchmark must not poll the server")


def make_cfg(**overrides: Any) -> Config:
    return Config(deep_merge({"session": {"work_dir": "work"}, "model": {"path": "Qwen/Qwen2.5-7B-Instruct"}}, overrides))


def value_after(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


SAMPLE: dict[str, Any] = {
    "date": "2025-01-01T00:00:00",
    "backend": "vllm",
    "model_id": "Qwen/Qwen2.5-7B-Instruct",
    "tokenizer_id": "Qwen/Qwen2.5-7B-Instruct",
    "num_prompts": 200,
    "request_rate": "inf",
    "burstiness": 1.0,
    "max_concurrency": None,
    "duration": 38.5,
    "completed": 190,
    "total_input_tokens": 204800,
    "total_output_tokens": 48640,
    "request_throughput": 4.94,
    "request_goodput": 4.6,
    "output_throughput": 1263.38,
    "total_token_throughput": 6588.9,
    "input_lens": [1024, 1024],
    "output_lens": [256, 250],
    "ttfts": [0.04, 0.12],
    "itls": [[0.012, 0.013], [0.012, 0.011]],
    "generated_texts": ["a", "b"],
    "errors": ["timeout"],
    "mean_ttft_ms": 45.1,
    "median_ttft_ms": 40.2,
    "std_ttft_ms": 12.3,
    "p95_ttft_ms": 70.4,
    "p99_ttft_ms": 118.9,
    "mean_tpot_ms": 12.0,
    "median_tpot_ms": 11.9,
    "std_tpot_ms": 1.1,
    "p95_tpot_ms": 14.0,
    "p99_tpot_ms": 15.2,
    "mean_itl_ms": 11.9,
    "median_itl_ms": 11.8,
    "std_itl_ms": 1.0,
    "p95_itl_ms": 14.1,
    "p99_itl_ms": 15.5,
    "mean_e2el_ms": 3100.0,
    "median_e2el_ms": 3050.0,
    "std_e2el_ms": 120.0,
    "p95_e2el_ms": 3180.2,
    "p99_e2el_ms": 3200.1,
}


# --- render_vllm_bench_command -------------------------------------------------------


def test_render_default_shape() -> None:
    command = render_vllm_bench_command(make_cfg(), label="base-r1", out_dir="out/bench")
    assert command[:7] == ["vllm", "bench", "serve", "--backend", "vllm", "--model", "Qwen/Qwen2.5-7B-Instruct"]
    assert command.count("serve") == 1  # the default prefix already ends in the sub-command
    assert (value_after(command, "--host"), value_after(command, "--port")) == ("127.0.0.1", "8000")
    assert value_after(command, "--dataset-name") == "random"
    assert (value_after(command, "--random-input-len"), value_after(command, "--random-output-len")) == ("1024", "256")
    assert "--random-prefix-len" not in command  # prefix_len is 0
    assert (value_after(command, "--num-prompts"), value_after(command, "--request-rate")) == ("200", "inf")
    assert "--max-concurrency" not in command
    assert "--ignore-eos" in command
    assert value_after(command, "--percentile-metrics") == "ttft,tpot,itl"
    assert value_after(command, "--save-result").startswith("--")  # a bare flag
    assert (value_after(command, "--result-dir"), value_after(command, "--result-filename")) == ("out/bench", "base-r1.json")
    assert "--goodput" not in command  # no SLO limit is set


def test_render_random_dataset_fields_follow_the_workload() -> None:
    cfg = make_cfg(workload={"input_len": 512, "output_len": 64, "prefix_len": 50, "num_prompts": 32, "request_rate": "2.5", "max_concurrency": 7})
    command = render_vllm_bench_command(cfg, label="x", out_dir="o")
    assert (value_after(command, "--random-input-len"), value_after(command, "--random-output-len")) == ("512", "64")
    assert value_after(command, "--random-prefix-len") == "50"
    assert (value_after(command, "--num-prompts"), value_after(command, "--request-rate")) == ("32", "2.5")
    assert value_after(command, "--max-concurrency") == "7"


def test_render_non_random_dataset_has_no_random_lengths() -> None:
    command = render_vllm_bench_command(make_cfg(workload={"dataset": "sharegpt", "prefix_len": 40}), label="x", out_dir="o")
    assert value_after(command, "--dataset-name") == "sharegpt"
    assert not any(flag.startswith("--random-") for flag in command)


@pytest.mark.parametrize(
    ("slo", "spec"),
    [
        ({"ttft_p99_ms": 500, "tpot_p99_ms": 20}, "ttft:500,tpot:20"),
        ({"e2el_p99_ms": 1000.0}, "e2el:1000"),
        ({"ttft_p99_ms": 412.5}, "ttft:412.5"),
        ({"ttft_p99_ms": 500, "tpot_p99_ms": 20, "e2el_p99_ms": 900}, "ttft:500,tpot:20,e2el:900"),
        ({"ttft_p99_ms": None, "tpot_p99_ms": None, "e2el_p99_ms": None}, None),
    ],
)
def test_render_goodput_only_when_an_slo_is_set(slo: dict[str, Any], spec: str | None) -> None:
    command = render_vllm_bench_command(make_cfg(slo=slo), label="x", out_dir="o")
    if spec is None:
        assert "--goodput" not in command
    else:
        assert value_after(command, "--goodput") == spec


def test_render_prefix_comes_from_config_and_ends_in_serve() -> None:
    short = render_vllm_bench_command(make_cfg(bench={"vllm_bench": "uv run vllm bench"}), label="x", out_dir="o")
    assert short[:5] == ["uv", "run", "vllm", "bench", "serve"]
    full = render_vllm_bench_command(make_cfg(bench={"vllm_bench": "uv run vllm bench serve"}), label="x", out_dir="o")
    assert full[:5] == ["uv", "run", "vllm", "bench", "serve"]


# --- parse_vllm_bench_serve ----------------------------------------------------------


def test_parse_sample_document() -> None:
    metrics = parse_vllm_bench_serve(json.dumps(SAMPLE))
    assert metrics == BenchMetrics(
        output_tps=1263.38,
        request_tps=4.94,
        request_goodput=4.6,
        ttft_p99_ms=118.9,
        tpot_p99_ms=15.2,
        ttft_avg_ms=45.1,
        ttft_p50_ms=40.2,
        tpot_avg_ms=12.0,
        tpot_p50_ms=11.9,
        itl_p99_ms=15.5,
        e2el_p99_ms=3200.1,
        success_rate=0.95,  # 190 of 200 prompts completed
        completed=190,
        duration_s=38.5,
    )


def test_parse_null_goodput_and_absent_e2el_are_none() -> None:
    document = {key: value for key, value in SAMPLE.items() if not key.startswith("p99_e2el") and key != "duration"}
    document["request_goodput"] = None
    metrics = parse_vllm_bench_serve(json.dumps(document))
    assert (metrics.request_goodput, metrics.e2el_p99_ms, metrics.duration_s) == (None, None, 0.0)
    assert metrics.output_tps == 1263.38


def test_parse_nan_percentile_is_none() -> None:
    document = {**SAMPLE, "p99_tpot_ms": float("nan"), "p99_itl_ms": float("nan")}
    assert "NaN" in json.dumps(document)  # what vllm bench serve writes for an empty percentile
    metrics = parse_vllm_bench_serve(json.dumps(document))
    assert (metrics.tpot_p99_ms, metrics.itl_p99_ms) == (None, None)
    assert metrics.ttft_p99_ms == 118.9


def test_parse_success_rate_needs_a_requested_count() -> None:
    no_count = {key: value for key, value in SAMPLE.items() if key != "num_prompts"}
    assert parse_vllm_bench_serve(json.dumps(no_count)).success_rate is None
    total_style = {"request_throughput": 1.0, "output_throughput": 2.0, "total": 100, "completed": 50}
    metrics = parse_vllm_bench_serve(json.dumps(total_style))
    assert (metrics.success_rate, metrics.completed) == (0.5, 50)
    no_completed = {"request_throughput": 1.0, "output_throughput": 2.0, "num_prompts": 10}
    metrics = parse_vllm_bench_serve(json.dumps(no_completed))
    assert (metrics.success_rate, metrics.completed) == (None, None)


def test_parse_accepts_a_document_embedded_in_other_output() -> None:
    text = "WARNING: something harmless\n" + json.dumps(SAMPLE) + "\nSaved results to out/base-r1.json\n"
    assert parse_vllm_bench_serve(text).output_tps == 1263.38


@pytest.mark.parametrize("text", ["", "   ", "hello world", "[]", '{"foo": 1}', '{"request_throughput": 1.0}', "[1, 2]"])
def test_parse_garbage_raises_bench_error(text: str) -> None:
    with pytest.raises(BenchError):
        parse_vllm_bench_serve(text)


def test_parse_missing_throughput_names_the_missing_fields() -> None:
    with pytest.raises(BenchError, match="request_throughput and output_throughput"):
        parse_vllm_bench_serve(json.dumps({"completed": 3, "total": 4, "total_token_throughput": 99.0}))


# --- VllmBenchServeRunner -------------------------------------------------------------


def test_vllm_runner_reads_the_saved_result_file(tmp_path) -> None:  # type: ignore[no-untyped-def]
    (tmp_path / "base-r1.json").write_text(json.dumps(SAMPLE), encoding="utf-8")
    executor = FakeExecutor([CommandResult("vllm bench serve", 0, "Serving Benchmark Result\n...table...", "", 39.0)])
    runner = VllmBenchServeRunner(make_cfg(), executor)

    metrics = runner.run_round("base-r1", stack_fingerprint="f" * 16, out_dir=str(tmp_path))

    assert metrics == parse_vllm_bench_serve(json.dumps(SAMPLE))
    call = executor.calls[0]
    assert isinstance(call["command"], list) and call["command"][:3] == ["vllm", "bench", "serve"]
    assert call["timeout_s"] == 3600.0


def test_vllm_runner_falls_back_to_stdout(tmp_path) -> None:  # type: ignore[no-untyped-def]
    document = {key: value for key, value in SAMPLE.items() if key != "duration"}
    executor = FakeExecutor([CommandResult("vllm bench serve", 0, json.dumps(document), "", 41.5)])
    metrics = VllmBenchServeRunner(make_cfg(bench={"timeout_s": 120}), executor).run_round("r1", stack_fingerprint="f" * 16, out_dir=str(tmp_path))
    assert metrics.output_tps == 1263.38
    assert metrics.duration_s == 41.5  # the document has no duration: the command's wall time is used
    assert executor.calls[0]["timeout_s"] == 120.0


def test_vllm_runner_nonzero_exit_is_a_bench_error_with_stderr_tail(tmp_path) -> None:  # type: ignore[no-untyped-def]
    stderr = "x" * 3000 + "\nboom"
    executor = FakeExecutor([CommandResult("vllm bench serve", 1, "", stderr, 1.0)])
    with pytest.raises(BenchError) as caught:
        VllmBenchServeRunner(make_cfg(), executor).run_round("r1", stack_fingerprint="f" * 16, out_dir=str(tmp_path))
    message = str(caught.value)
    assert "status 1" in message and message.endswith("boom")
    assert message.endswith(stderr[-2000:])  # the last 2000 characters only, not the first ones
    assert "x" * 2001 not in message


def test_vllm_runner_unparsable_output_is_a_bench_error(tmp_path) -> None:  # type: ignore[no-untyped-def]
    executor = FakeExecutor([CommandResult("vllm bench serve", 0, "just a table", "", 1.0)])
    with pytest.raises(BenchError, match="stdout"):
        VllmBenchServeRunner(make_cfg(), executor).run_round("r1", stack_fingerprint="f" * 16, out_dir=str(tmp_path))


def test_vllm_runner_broken_result_file_is_a_bench_error(tmp_path) -> None:  # type: ignore[no-untyped-def]
    (tmp_path / "r1.json").write_text("{not json", encoding="utf-8")
    executor = FakeExecutor([CommandResult("vllm bench serve", 0, json.dumps(SAMPLE), "", 1.0)])
    with pytest.raises(BenchError, match="result file"):
        VllmBenchServeRunner(make_cfg(), executor).run_round("r1", stack_fingerprint="f" * 16, out_dir=str(tmp_path))


def test_vllm_runner_command_that_cannot_run_is_a_bench_error(tmp_path) -> None:  # type: ignore[no-untyped-def]
    executor = FakeExecutor([ExecError("could not run `vllm bench serve`: No such file or directory")])
    with pytest.raises(BenchError, match="could not run"):
        VllmBenchServeRunner(make_cfg(), executor).run_round("r1", stack_fingerprint="f" * 16, out_dir=str(tmp_path))


def test_bench_command_replaces_the_rendered_prefix(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = make_cfg(bench={"command": 'uv run vllm bench serve --trust-remote-code'})
    executor = FakeExecutor([CommandResult("x", 0, json.dumps(SAMPLE), "", 1.0)])
    runner = VllmBenchServeRunner(cfg, executor)

    runner.run_round("r1", stack_fingerprint="f" * 16, out_dir=str(tmp_path))

    command = executor.calls[0]["command"]
    assert command[:7] == ["uv", "run", "vllm", "bench", "serve", "--trust-remote-code", "--backend"]
    assert value_after(command, "--result-filename") == "r1.json"


# --- AisBenchRunner -------------------------------------------------------------------


def test_aisbench_runs_the_documented_command() -> None:
    cfg = make_cfg(server={"host": "10.0.0.9", "port": 9000}, bench={"aisbench_dataset": "ceval"})
    runner = AisBenchRunner(cfg, FakeExecutor())
    assert runner.command() == [
        "ais_bench", "--models", "vllm_api_general_chat", "--dataset-path", "ceval",
        "--summarizer", "default_perf", "--mode", "perf", "--host", "http://10.0.0.9:9000",
    ]
    assert AisBenchRunner(make_cfg(), FakeExecutor()).command()[4] == "openqa"  # the default dataset


def test_aisbench_parses_a_json_result() -> None:
    executor = FakeExecutor([CommandResult("ais_bench", 0, "AIBench...\n" + json.dumps(SAMPLE), "", 2.0)])
    metrics = AisBenchRunner(make_cfg(), executor).run_round("r1", stack_fingerprint="f" * 16, out_dir="o")
    assert (metrics.output_tps, metrics.success_rate) == (1263.38, 0.95)
    assert executor.calls[0]["timeout_s"] == 3600.0


def test_aisbench_rejects_unrecognized_output() -> None:
    table = "Performance\n  Average latency(s): 12.3\n  Request throughput: 4.94\n"
    executor = FakeExecutor([CommandResult("ais_bench", 0, table, "", 2.0)])
    with pytest.raises(BenchError, match="AISBench output was not recognized"):
        AisBenchRunner(make_cfg(), executor).run_round("r1", stack_fingerprint="f" * 16, out_dir="o")


def test_aisbench_nonzero_exit_is_a_bench_error() -> None:
    executor = FakeExecutor([CommandResult("ais_bench", 2, "", "bad dataset", 1.0)])
    with pytest.raises(BenchError, match="bad dataset"):
        AisBenchRunner(make_cfg(), executor).run_round("r1", stack_fingerprint="f" * 16, out_dir="o")


# --- MockBenchRunner ------------------------------------------------------------------


def mock_env(monkeypatch: pytest.MonkeyPatch, **values: str | None) -> None:
    """Set the mock controls to exactly ``values`` (``None`` unsets)."""
    for name in ("RSI_MOCK_OFFSET", "RSI_MOCK_NOISE_PCT", "RSI_MOCK_BENCH_FAIL_FPS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        if value is not None:
            monkeypatch.setenv(name, value)


def test_mock_is_deterministic_for_a_fingerprint_and_label(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_env(monkeypatch)
    runner = MockBenchRunner(make_cfg(workload={"output_len": 200, "num_prompts": 50}))
    first = runner.run_round("base-r1", stack_fingerprint="0123456789abcdef", out_dir="o")
    second = runner.run_round("base-r1", stack_fingerprint="0123456789abcdef", out_dir="o")
    assert first == second
    assert first.output_tps == 1000 + (int("01234567", 16) % 400)
    assert first.request_tps == first.output_tps / 200
    assert first.request_goodput == first.request_tps
    assert (first.ttft_p99_ms, first.tpot_p99_ms, first.itl_p99_ms, first.e2el_p99_ms) == (120.0, 15.0, 15.0, None)
    assert (first.ttft_avg_ms, first.ttft_p50_ms, first.tpot_avg_ms, first.tpot_p50_ms) == (100.0, 110.0, 12.0, 13.0)
    assert (first.success_rate, first.completed, first.duration_s) == (1.0, 50, 0.01)


def test_mock_differs_between_fingerprints(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_env(monkeypatch)
    runner = MockBenchRunner(make_cfg())
    values = {runner.run_round("r", stack_fingerprint=f"{index:08x}" + "0" * 8, out_dir="o").output_tps for index in range(8)}
    assert values == {1000.0 + index for index in range(8)}  # the first eight hex digits pick the base value
    same_prefix = {runner.run_round("r", stack_fingerprint=f"{index:016x}", out_dir="o").output_tps for index in range(4)}
    assert same_prefix == {1000.0}  # ... so fingerprints that differ only later measure the same


def test_mock_offset_and_noise(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_env(monkeypatch)
    plain = MockBenchRunner(make_cfg()).run_round("r", stack_fingerprint="0" * 16, out_dir="o").output_tps
    mock_env(monkeypatch, RSI_MOCK_OFFSET="250")
    shifted = MockBenchRunner(make_cfg()).run_round("r", stack_fingerprint="0" * 16, out_dir="o").output_tps
    assert shifted == plain + 250

    mock_env(monkeypatch, RSI_MOCK_NOISE_PCT="10")
    runner = MockBenchRunner(make_cfg())
    draws = [runner.run_round(f"r{index}", stack_fingerprint="0" * 16, out_dir="o").output_tps for index in range(12)]
    assert all(plain <= value <= plain * 1.10 for value in draws)  # up to ten percent of noise
    assert len(set(draws)) > 1  # the label seeds the draw ...
    assert draws[:4] == [runner.run_round(f"r{index}", stack_fingerprint="0" * 16, out_dir="o").output_tps for index in range(4)]


def test_mock_failure_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_env(monkeypatch, RSI_MOCK_BENCH_FAIL_FPS="0123456789abcdef, ffffffffffffffff")
    runner = MockBenchRunner(make_cfg())
    with pytest.raises(BenchError, match="^mock bench failure$"):
        runner.run_round("r", stack_fingerprint="0123456789abcdef", out_dir="o")
    with pytest.raises(BenchError, match="^mock bench failure$"):
        runner.run_round("other-label", stack_fingerprint="ffffffffffffffff", out_dir="o")
    assert runner.run_round("r", stack_fingerprint="0000000000000000", out_dir="o").output_tps == 1000.0


# --- make_bench_runner ----------------------------------------------------------------


def test_make_bench_runner_selects_by_kind() -> None:
    executor = FakeExecutor()
    assert isinstance(make_bench_runner(make_cfg(bench={"kind": "vllm-bench-serve"}), executor), VllmBenchServeRunner)
    assert isinstance(make_bench_runner(make_cfg(bench={"kind": "aisbench"}), executor), AisBenchRunner)
    assert isinstance(make_bench_runner(make_cfg(bench={"kind": "mock"}), executor), MockBenchRunner)
    assert isinstance(make_bench_runner(make_cfg(), executor), VllmBenchServeRunner)  # the default kind
    with pytest.raises(ValueError):
        make_bench_runner(Config({"bench": {"kind": "mlperf"}}), executor)
