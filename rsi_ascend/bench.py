"""Benchmark adapters: ``vllm bench serve``, AISBench and an offline mock.

``vllm bench serve`` (vLLM's online-serving benchmark) is the reference tool.
The command rendered here uses only its flags, and the numbers of a round are
read from the JSON document it saves with ``--save-result``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shlex
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

from .config import Config
from .executor import CommandResult, ExecError, Executor
from .measurement import BenchError, BenchMetrics

#: Characters of stderr kept in the message of a failed round.
ERROR_TAIL_CHARS = 2000

# ``vllm bench serve`` goodput criteria, in output order, with the SLO limit that feeds each one.
GOODPUT_CRITERIA: tuple[tuple[str, str], ...] = (
    ("ttft", "slo.ttft_p99_ms"),
    ("tpot", "slo.tpot_p99_ms"),
    ("e2el", "slo.e2el_p99_ms"),
)

# Result fields that may hold the number of requested prompts.
REQUESTED_FIELDS: tuple[str, ...] = ("num_prompts", "num_requests", "total_requests", "requested", "total")


# ----- small helpers -------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _plain(value: float) -> str:
    """``500.0`` -> ``500``, ``12.5`` -> ``12.5``."""
    return str(int(value)) if value.is_integer() else str(value)


def _tail(text: str, limit: int = ERROR_TAIL_CHARS) -> str:
    return text[-limit:]


def _env_number(name: str, default: float) -> float:
    """A finite float from an environment variable; ``default`` when unset or not a number."""
    try:
        number = float(os.environ.get(name, "") or default)
    except ValueError:
        return default
    return number if math.isfinite(number) else default


def _env_lists(name: str, needle: str) -> bool:
    """Whether ``needle`` is one of the comma-separated values of environment variable ``name``."""
    return needle in [part.strip() for part in os.environ.get(name, "").split(",") if part.strip()]


def _fingerprint_number(stack_fingerprint: str) -> int:
    try:
        return int(stack_fingerprint[:8], 16)
    except ValueError:  # not produced by util.fingerprint; stay deterministic anyway
        return int(hashlib.sha256(stack_fingerprint.encode("utf-8")).hexdigest()[:8], 16)


def _json_objects(text: str) -> Iterator[dict[str, Any]]:
    """Yield every JSON object that starts at a ``{`` in ``text``, outermost ones first."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            start = text.find("{", start + 1)
            continue
        if isinstance(value, dict):
            yield value
        start = text.find("{", end)


def _result_document(text: str) -> dict[str, Any]:
    """The first JSON object in ``text`` that carries the throughput fields; ``BenchError`` when there is none."""
    try:
        whole = json.loads(text)
    except ValueError:
        whole = None
    candidates: Iterator[dict[str, Any]] = iter([whole]) if isinstance(whole, dict) else _json_objects(text)
    for document in candidates:
        if _is_number(document.get("request_throughput")) and _is_number(document.get("output_throughput")):
            return document
    tail = " ".join(text.split())[-300:]
    detail = f" (output tail: {tail})" if tail else ""
    raise BenchError(
        "benchmark output is not a vllm bench serve result: "
        f"no JSON object with request_throughput and output_throughput was found{detail}"
    )


# ----- command rendering ----------------------------------------------------------------


def goodput_spec(cfg: Config) -> str:
    """The ``--goodput`` value for every SLO limit that is set, for example ``ttft:500,tpot:20``; else ``""``."""
    criteria = []
    for criterion, path in GOODPUT_CRITERIA:
        limit = cfg.get(path)
        if _is_number(limit):
            criteria.append(f"{criterion}:{_plain(float(limit))}")
    return ",".join(criteria)


def _bench_prefix(cfg: Config) -> list[str]:
    """The words of ``bench.vllm_bench`` (default ``vllm bench serve``), ending in the ``serve`` sub-command."""
    words = shlex.split(str(cfg.get("bench.vllm_bench") or "vllm bench serve"))
    if not words or words[-1] != "serve":
        words = words + ["serve"]
    return words


def render_vllm_bench_command(cfg: Config, *, label: str, out_dir: str) -> list[str]:
    """Argv of one ``vllm bench serve`` round; the result is saved to ``<out_dir>/<label>.json``.

    The flags follow ``vllm bench serve`` (see its ``--help``):

    * ``serve --backend vllm --model M --host H --port P``: the OpenAI-compatible server under test.
    * ``--dataset-name`` with ``--random-input-len``/``--random-output-len`` (and
      ``--random-prefix-len`` for a shared prompt prefix) describe the traffic.
    * ``--num-prompts``, ``--request-rate`` and ``--max-concurrency`` control the load.
    * ``--ignore-eos`` keeps every answer at the requested length; ``--percentile-metrics ttft,tpot,itl``
      selects the latency percentiles that are reported.
    * ``--save-result --result-dir DIR --result-filename NAME.json`` writes the JSON result document.
    * ``--goodput ttft:MS,tpot:MS,e2el:MS`` is added only when the target file sets an SLO limit.
    """
    command = [
        *_bench_prefix(cfg),
        "--backend", "vllm",
        "--model", str(cfg.require("model.path")),
        "--host", str(cfg.get("server.host", "127.0.0.1")),
        "--port", str(cfg.get("server.port", 8000)),
        "--dataset-name", str(cfg.get("workload.dataset", "random")),
    ]
    if command[-1] == "random":
        command += [
            "--random-input-len", str(cfg.get("workload.input_len", 1024)),
            "--random-output-len", str(cfg.get("workload.output_len", 256)),
        ]
        prefix_len = int(cfg.get("workload.prefix_len") or 0)
        if prefix_len > 0:
            command += ["--random-prefix-len", str(prefix_len)]
    command += [
        "--num-prompts", str(cfg.get("workload.num_prompts", 200)),
        "--request-rate", str(cfg.get("workload.request_rate", "inf")),
    ]
    if cfg.get("workload.max_concurrency") is not None:
        command += ["--max-concurrency", str(cfg.get("workload.max_concurrency"))]
    command += [
        "--ignore-eos",
        "--percentile-metrics", "ttft,tpot,itl",
        "--save-result",
        "--result-dir", str(out_dir),
        "--result-filename", f"{label}.json",
    ]
    spec = goodput_spec(cfg)
    if spec:
        command += ["--goodput", spec]
    return command


# ----- result parsing -------------------------------------------------------------------


def parse_vllm_bench_serve(text: str) -> BenchMetrics:
    """Parse the JSON result document of ``vllm bench serve``.

    The document may stand alone or be embedded in other output. A ``null`` or
    missing (or ``NaN``) field becomes ``None``; ``success_rate`` is ``completed``
    divided by the number of requested prompts when the document states it.
    """
    data = _result_document(text)

    def optional(key: str) -> float | None:
        value = data.get(key)
        return float(value) if _is_number(value) else None

    completed_value = optional("completed")
    completed = int(completed_value) if completed_value is not None else None
    requested = next((count for count in map(optional, REQUESTED_FIELDS) if count and count > 0), None)
    success_rate = completed / requested if completed is not None and requested else None
    duration = optional("duration")
    return BenchMetrics(
        output_tps=optional("output_throughput"),
        request_tps=optional("request_throughput"),
        request_goodput=optional("request_goodput"),
        ttft_p99_ms=optional("p99_ttft_ms"),
        tpot_p99_ms=optional("p99_tpot_ms"),
        ttft_avg_ms=optional("mean_ttft_ms"),
        ttft_p50_ms=optional("median_ttft_ms"),
        tpot_avg_ms=optional("mean_tpot_ms"),
        tpot_p50_ms=optional("median_tpot_ms"),
        itl_p99_ms=optional("p99_itl_ms"),
        e2el_p99_ms=optional("p99_e2el_ms"),
        success_rate=success_rate,
        completed=completed,
        duration_s=duration or 0.0,
    )


# ----- runners --------------------------------------------------------------------------


class BenchRunner:
    """Base class: runs one benchmark round against a server that is already up."""

    def run_round(self, label: str, *, stack_fingerprint: str, out_dir: str) -> BenchMetrics:
        """Measure the server and name the round ``label``; raise ``BenchError`` when the round fails."""
        raise NotImplementedError


def _run_benchmark(executor: Executor, command: list[str] | str, timeout_s: float, what: str) -> CommandResult:
    """Run ``command``; a command that cannot run or exits non-zero becomes a ``BenchError``."""
    try:
        result = executor.run(command, timeout_s=timeout_s)
    except ExecError as exc:
        raise BenchError(f"{what} could not run: {exc}") from exc
    if not result.ok:
        raise BenchError(f"{what} exited with status {result.returncode}: {_tail(result.stderr)}")
    return result


class VllmBenchServeRunner(BenchRunner):
    """Runs ``vllm bench serve`` and reads the JSON document it saves (or its stdout)."""

    def __init__(self, cfg: Config, executor: Executor) -> None:
        self.cfg = cfg
        self.executor = executor
        # An explicit bench.command replaces the words of bench.vllm_bench (and the serve sub-command).
        self.prefix = shlex.split(str(cfg.get("bench.command"))) if cfg.get("bench.command") else None

    def command(self, label: str, out_dir: str) -> list[str]:
        """The argv of one round, with ``bench.command`` substituted for the prefix when it is set."""
        command = render_vllm_bench_command(self.cfg, label=label, out_dir=out_dir)
        if self.prefix is not None:
            command = [*self.prefix, *command[len(_bench_prefix(self.cfg)):]]
        return command

    def run_round(self, label: str, *, stack_fingerprint: str, out_dir: str) -> BenchMetrics:
        command = self.command(label, out_dir)
        result = _run_benchmark(self.executor, command, float(self.cfg.get("bench.timeout_s", 3600)), "vllm bench serve")
        path = Path(out_dir) / f"{label}.json"
        text = None
        try:
            text = self.executor.read_text(str(path))
        except (OSError, ExecError):
            text = None
        source = f"result file {path}" if text is not None else "stdout"
        try:
            metrics = parse_vllm_bench_serve(text if text is not None else result.stdout)
        except BenchError as exc:
            raise BenchError(f"{exc} (looked at {source})") from exc
        if metrics.duration_s <= 0.0:
            metrics = replace(metrics, duration_s=result.duration_s)
        return metrics


class BusinessMmBenchRunner(BenchRunner):
    """Run the exact HTTP-image business workload and read its vLLM-compatible JSON."""

    def __init__(self, cfg: Config, executor: Executor) -> None:
        self.cfg = cfg
        self.executor = executor

    def _result_path(self, out_dir: str, filename: str) -> str:
        path_type = PurePosixPath if self.cfg.get("executor.kind") == "ssh" else Path
        return str(path_type(out_dir) / filename)

    def command(self, label: str, out_dir: str) -> list[str]:
        script = str(self.cfg.get("bench.business_mm_script"))
        requests = self.cfg.require("bench.business_mm_requests")
        host = str(self.cfg.get("server.host", "127.0.0.1"))
        port = int(self.cfg.get("server.port", 8000))
        command = [
            "python3", script,
            "--requests", str(requests),
            "--url", f"http://{host}:{port}",
            "--output-tokens", str(self.cfg.get("workload.output_len", 700)),
            "--num-requests", str(self.cfg.get("workload.num_prompts", 100)),
            "--output", self._result_path(out_dir, f"{label}.json"),
            "--details", self._result_path(out_dir, f"{label}-details.json"),
        ]
        concurrency = self.cfg.get("workload.max_concurrency")
        if concurrency is not None:
            command += ["--max-concurrency", str(concurrency)]
        rate = self.cfg.get("workload.request_rate", "inf")
        if str(rate).lower() != "inf":
            command += ["--request-rate", str(rate)]
        if self.cfg.get("bench.business_mm_stage_metrics") or self.cfg.get("profile.decode_replay_decision"):
            command += ["--pd-stage-profile", self._result_path(out_dir, f"{label}-pd-stages.json")]
            for endpoint in self.cfg.get("server.readiness") or []:
                name = endpoint["name"]
                if name.startswith(("prefill", "decode")):
                    command += ["--pd-role-url", name, endpoint["url"]]
        return command

    def run_round(self, label: str, *, stack_fingerprint: str, out_dir: str) -> BenchMetrics:
        command = self.command(label, out_dir)
        result = _run_benchmark(self.executor, command, float(self.cfg.get("bench.timeout_s", 7200)), "business multimodal benchmark")
        path = self._result_path(out_dir, f"{label}.json")
        try:
            text = self.executor.read_text(path)
        except (OSError, ExecError):
            text = result.stdout
        document = _result_document(text)
        requested = int(self.cfg.get("workload.num_prompts", 100))
        completed = document.get("completed")
        if document.get("num_prompts") != requested or completed != requested:
            raise BenchError(f"business multimodal benchmark completed {completed}/{requested} requests; see {path}")
        for field, setting, default in (("input_lens", "input_len", 12000), ("output_lens", "output_len", 700)):
            lengths = document.get(field)
            expected = int(self.cfg.get(f"workload.{setting}", default))
            if not isinstance(lengths, list) or len(lengths) != completed or any(length != expected for length in lengths):
                raise BenchError(f"business multimodal benchmark expected {expected} tokens per request in {field}; see {path}")
        metrics = parse_vllm_bench_serve(text)
        if self.cfg.get("bench.business_mm_stage_metrics") or self.cfg.get("profile.decode_replay_decision"):
            stage_path = self._result_path(out_dir, f"{label}-pd-stages.json")
            try:
                stage = json.loads(self.executor.read_text(stage_path))
                if isinstance(stage, dict) and isinstance(stage.get("roles"), dict):
                    metrics = replace(metrics, pd_stages=stage["roles"])
            except (OSError, ExecError, ValueError):
                pass  # Device counters are optional. Timed business metrics remain valid.
        return metrics


class AisBenchRunner(BenchRunner):
    """Runs AISBench (``ais_bench``) in performance mode against the server.

    Limitation: AISBench's human-readable ``default_perf`` summariser table is
    not interpreted. A round only succeeds when the output contains a JSON
    object with the ``vllm bench serve`` throughput fields
    (``request_throughput``, ``output_throughput``, ...); anything else raises
    ``BenchError`` instead of reporting guessed numbers.
    """

    def __init__(self, cfg: Config, executor: Executor) -> None:
        self.cfg = cfg
        self.executor = executor

    def command(self) -> list[str]:
        host = str(self.cfg.get("server.host", "127.0.0.1"))
        port = str(self.cfg.get("server.port", 8000))
        dataset = str(self.cfg.get("bench.aisbench_dataset") or "openqa")
        return [
            "ais_bench",
            "--models", "vllm_api_general_chat",
            "--dataset-path", dataset,
            "--summarizer", "default_perf",
            "--mode", "perf",
            "--host", f"http://{host}:{port}",
        ]

    def run_round(self, label: str, *, stack_fingerprint: str, out_dir: str) -> BenchMetrics:
        result = _run_benchmark(self.executor, self.command(), float(self.cfg.get("bench.timeout_s", 3600)), "ais_bench")
        try:
            return parse_vllm_bench_serve(result.stdout)
        except BenchError as exc:
            raise BenchError(f"AISBench output was not recognized: {exc}") from exc


class MockBenchRunner(BenchRunner):
    """Offline stand-in: deterministic pseudo-metrics derived from the stack fingerprint (no subprocess)."""

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg

    def run_round(self, label: str, *, stack_fingerprint: str, out_dir: str) -> BenchMetrics:
        if _env_lists("RSI_MOCK_BENCH_FAIL_FPS", stack_fingerprint):
            raise BenchError("mock bench failure")
        cfg = self.cfg
        base = (
            1000.0
            + (_fingerprint_number(stack_fingerprint) % 400)
            + _env_number("RSI_MOCK_OFFSET", 0.0)
        )
        noise_pct = max(0.0, _env_number("RSI_MOCK_NOISE_PCT", 0.0))
        base *= 1.0 + random.Random(f"{stack_fingerprint}:{label}").uniform(0.0, noise_pct) / 100.0
        output_len = int(cfg.get("workload.output_len", 256)) if cfg else 256
        num_prompts = int(cfg.get("workload.num_prompts", 200)) if cfg else 200
        request_tps = base / max(1, output_len)
        return BenchMetrics(
            output_tps=base,
            request_tps=request_tps,
            request_goodput=request_tps,
            ttft_p99_ms=120.0,
            tpot_p99_ms=15.0,
            ttft_avg_ms=100.0,
            ttft_p50_ms=110.0,
            tpot_avg_ms=12.0,
            tpot_p50_ms=13.0,
            itl_p99_ms=15.0,
            e2el_p99_ms=None,
            success_rate=1.0,
            completed=num_prompts,
            duration_s=0.01,
        )


def make_bench_runner(cfg: Config, executor: Executor) -> BenchRunner:
    """The bench runner named by ``bench.kind``."""
    kind = cfg.get("bench.kind", "vllm-bench-serve")
    if kind == "vllm-bench-serve":
        return VllmBenchServeRunner(cfg, executor)
    if kind == "aisbench":
        return AisBenchRunner(cfg, executor)
    if kind == "business-mm":
        return BusinessMmBenchRunner(cfg, executor)
    if kind == "mock":
        return MockBenchRunner(cfg)
    raise ValueError(f"bench.kind must be one of vllm-bench-serve, aisbench, business-mm, mock; got {kind!r}")
