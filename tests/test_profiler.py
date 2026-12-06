"""Tests for ``rsi_ascend.profiler``: pytest, the standard library and a fake executor only."""

from __future__ import annotations

import csv
import io
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult, Executor, join_command
from rsi_ascend.profiler import (
    KERNEL_DETAILS,
    MockProfiler,
    Profiler,
    TorchNpuProfiler,
    make_profiler,
    read_kernel_details,
    summarize_kernels,
)
from rsi_ascend.util import deep_merge

ROWS: list[dict[str, str]] = [
    {"Name": "aclnnFlashAttention", "Type": "AI_CORE", "Total Time (us)": "4500.5", "Count": "1200"},
    {"Name": "aclnnMatmul", "Type": "AI_CORE", "Total Time (us)": "3000.0", "Count": "600"},
    {"Name": "aclnnRmsNorm", "Type": "AI_VECTOR", "Total Time (us)": "1000.0", "Count": "2400"},
    {"Name": "aclnnAdd", "Type": "AI_VECTOR", "Total Time (us)": "400.0", "Count": "800"},
    {"Name": "aclnnTransData", "Type": "AI_CPU", "Total Time (us)": "99.5", "Count": "150"},
]
TOTAL_US = 9000.0


class FakeExecutor(Executor):
    """Scripted stand-in: every ``run`` goes through ``on_run``, which may answer or create files."""

    kind = "fake"

    def __init__(self, on_run: Callable[[list[str] | str], CommandResult | None] | None = None) -> None:
        self.on_run = on_run
        self.calls: list[dict[str, Any]] = []

    def run(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, timeout_s: float | None = None) -> CommandResult:
        self.calls.append({"command": command, "timeout_s": timeout_s})
        result = self.on_run(command) if self.on_run is not None else None
        return result if result is not None else CommandResult(join_command(command), 0, "", "", 0.01)

    def start_background(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, log_path: str) -> dict[str, Any]:
        raise AssertionError("profiling must not start a server")

    def stop_background(self, handle: dict[str, Any], *, grace_s: float = 15.0) -> None:
        raise AssertionError("profiling must not stop a server")

    def http_get(self, url: str, *, timeout_s: float = 5.0) -> tuple[int, str]:
        raise AssertionError("profiling must not poll the server")


def make_cfg(**overrides: Any) -> Config:
    return Config(deep_merge({"session": {"work_dir": "work"}, "model": {"path": "m"}}, overrides))


def csv_text(rows: list[dict[str, Any]]) -> str:
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def write_profile(out_dir: Path, name: str, rows: list[dict[str, Any]] | None = None, *, extras: bool = False) -> Path:
    """Create ``out_dir/<name>``; with ``rows`` the analysed ``kernel_details.csv`` is written inside it."""
    directory = out_dir / name
    inner = directory / "ASCEND_PROFILER_OUTPUT"
    inner.mkdir(parents=True)
    if rows is not None:
        (inner / KERNEL_DETAILS).write_text(csv_text(rows), encoding="utf-8")
    if extras:
        (inner / "op_statistic.csv").write_text("OP Type\n", encoding="utf-8")
    return directory


def post_url(command: list[str] | str) -> str | None:
    """The URL of ``command`` when it is the curl POST of the profiler, else ``None``."""
    if isinstance(command, list) and command[:5] == ["curl", "-sS", "-X", "POST", "-w"]:
        return str(command[-1])
    return None


def ok(command: list[str] | str, body: str = "") -> CommandResult:
    return CommandResult(join_command(command), 0, f"{body}\n200", "", 0.01)


# --- summarize_kernels -----------------------------------------------------------------


def test_summarize_orders_by_time_and_limits_to_top_k() -> None:
    shuffled = [ROWS[3], ROWS[0], ROWS[4], ROWS[2], ROWS[1]]
    summary = summarize_kernels(shuffled, top_k=3, head_pct=100.0)
    assert summary["total_time_us"] == TOTAL_US
    assert [kernel["name"] for kernel in summary["top_kernels"]] == ["aclnnFlashAttention", "aclnnMatmul", "aclnnRmsNorm"]
    assert summary["top_kernels"][0] == {
        "name": "aclnnFlashAttention", "total_time_us": 4500.5, "pct": pytest.approx(50.0056), "count": 1200,
    }
    assert list(summary["top_kernels"][0]) == ["name", "total_time_us", "pct", "count"]
    assert summarize_kernels(ROWS, top_k=15, head_pct=100.0)["top_kernels"][4]["pct"] == pytest.approx(99.5 / TOTAL_US * 100)
    assert summarize_kernels(ROWS, top_k=0, head_pct=100.0)["top_kernels"] == []
    assert summary["heads"] == []


def test_summarize_heads_and_priority() -> None:
    summary = summarize_kernels(ROWS, top_k=1, head_pct=5.0)
    heads = summary["heads"]
    assert [head["name"] for head in heads] == ["aclnnFlashAttention", "aclnnMatmul", "aclnnRmsNorm"]  # not limited by top_k
    speedup_share = 1 - 1 / 1.3
    for head in heads:
        assert head["priority"] == round(head["pct"] * speedup_share, 2)
    assert [head["priority"] for head in heads] == pytest.approx([11.54, 7.69, 2.56])
    assert heads[0] == {**summary["top_kernels"][0], "priority": heads[0]["priority"]}
    assert [head["name"] for head in summarize_kernels(ROWS, top_k=15, head_pct=40.0)["heads"]] == ["aclnnFlashAttention"]
    assert len(summarize_kernels(ROWS, top_k=15, head_pct=0.0)["heads"]) == 5
    assert [head["name"] for head in summarize_kernels(ROWS, top_k=15, head_pct=12.0)["heads"]] == ["aclnnFlashAttention", "aclnnMatmul"]


def test_summarize_percentages_add_up() -> None:
    summary = summarize_kernels(ROWS, top_k=15, head_pct=5.0)
    assert sum(kernel["pct"] for kernel in summary["top_kernels"]) == pytest.approx(100.0)
    assert sum(kernel["total_time_us"] for kernel in summary["top_kernels"]) == pytest.approx(TOTAL_US)


def test_summarize_empty_input() -> None:
    assert summarize_kernels([], top_k=15, head_pct=5.0) == {"total_time_us": 0.0, "top_kernels": [], "heads": []}


@pytest.mark.parametrize(
    ("rows", "counts"),
    [
        # another table's spelling: "Name" may carry a prefix, "Call Count" counts
        (
            [{"Kernel Name": "a", "Total Time(us)": "10", "Call Count": "3"}, {"Kernel Name": "b", "Total Time(us)": "30", "Call Count": "1"}],
            [3, 1],
        ),
        ([{"Name": "a", "Total Time (us)": 10.0, "Count": 3}, {"Name": "b", "Total Time (us)": 30, "Count": 1}], [3, 1]),
        ([{"Name": "a", "Duration (us)": "10"}, {"Name": "b", "Duration (us)": "30"}], [None, None]),  # per-event rows have no count
    ],
)
def test_summarize_accepts_column_spellings(rows: list[dict[str, Any]], counts: list[int | None]) -> None:
    summary = summarize_kernels(rows, top_k=15, head_pct=5.0)
    assert summary["total_time_us"] == 40.0
    assert [(k["name"], k["pct"], k["count"]) for k in summary["top_kernels"]] == [("b", 75.0, counts[1]), ("a", 25.0, counts[0])]


def test_summarize_rejects_rows_without_the_columns() -> None:
    with pytest.raises(ValueError, match="total time"):
        summarize_kernels([{"OP Type": "a", "Ratio": "1"}], top_k=15, head_pct=5.0)


def test_summarize_skips_rows_without_a_usable_time() -> None:
    rows = [*ROWS, {"Name": "broken", "Total Time (us)": "", "Count": "1"}, {"Name": "worse", "Total Time (us)": "n/a"}]
    summary = summarize_kernels(rows, top_k=15, head_pct=5.0)
    assert summary["total_time_us"] == TOTAL_US
    assert "broken" not in [kernel["name"] for kernel in summary["top_kernels"]]
    zeros = summarize_kernels([{"Name": "a", "Total Time (us)": "0"}, {"Name": "b", "Total Time (us)": "0"}], top_k=15, head_pct=0.0)
    assert zeros["total_time_us"] == 0.0 and zeros["top_kernels"][0]["pct"] == 0.0 and zeros["heads"] == []


def test_read_kernel_details_round_trips_a_csv(tmp_path: Path) -> None:
    path = tmp_path / KERNEL_DETAILS
    path.write_text(csv_text(ROWS), encoding="utf-8")
    rows = read_kernel_details(path)
    assert rows[0] == ROWS[0] and len(rows) == 5
    assert summarize_kernels(rows, top_k=15, head_pct=5.0)["total_time_us"] == TOTAL_US
    path.write_text("", encoding="utf-8")
    assert read_kernel_details(path) == []


# --- MockProfiler ----------------------------------------------------------------------


def test_mock_profiler_shape() -> None:
    summary = MockProfiler(make_cfg(profile={"top_k": 2})).capture(url_base="http://h:1", out_dir="out", workload_command=["x"])
    assert set(summary) == {"total_time_us", "top_kernels", "heads", "source", "artifacts"}
    assert (summary["source"], summary["artifacts"]) == ("mock", [])
    assert summary["total_time_us"] == 10000.0
    assert [kernel["name"] for kernel in summary["top_kernels"]] == ["aclnnFlashAttention", "matmul all reduce"]  # top_k limits
    assert [kernel["pct"] for kernel in summary["top_kernels"]] == [45.0, 30.0]
    full = MockProfiler().capture(url_base="", out_dir="", workload_command=None)
    assert [kernel["pct"] for kernel in full["top_kernels"]] == [45.0, 30.0, 15.0, 10.0]
    assert [head["priority"] for head in full["heads"]] == pytest.approx([10.38, 6.92, 3.46, 2.31])
    assert isinstance(full, dict) and isinstance(MockProfiler(), Profiler)


# --- TorchNpuProfiler ------------------------------------------------------------------


def test_capture_posts_runs_the_workload_and_reads_the_new_profile(tmp_path: Path) -> None:
    def on_run(command: list[str] | str) -> CommandResult | None:
        if post_url(command) == "http://127.0.0.1:8000/stop_profile":
            write_profile(tmp_path, "PERF1735689600000000_ascend_pt", ROWS, extras=True)
        return ok(command) if post_url(command) else None

    executor = FakeExecutor(on_run)
    profiler = TorchNpuProfiler(make_cfg(profile={"top_k": 2}), executor, poll_interval_s=0)
    workload = ["vllm", "bench", "serve", "--num-prompts", "8"]

    summary = profiler.capture(url_base="http://127.0.0.1:8000", out_dir=str(tmp_path), workload_command=workload)

    assert [post_url(call["command"]) or call["command"] for call in executor.calls] == [
        "http://127.0.0.1:8000/start_profile", workload, "http://127.0.0.1:8000/stop_profile",
    ]
    assert executor.calls[0]["command"][:6] == ["curl", "-sS", "-X", "POST", "-w", "\n%{http_code}"]
    assert executor.calls[0]["timeout_s"] == 1800.0
    directory = tmp_path / "PERF1735689600000000_ascend_pt"
    csv_path = directory / "ASCEND_PROFILER_OUTPUT" / KERNEL_DETAILS
    assert summary.pop("artifacts") == [str(directory), str(csv_path), str(directory / "ASCEND_PROFILER_OUTPUT" / "op_statistic.csv")]
    assert summary.pop("source") == "torch-npu"
    assert summary == summarize_kernels(ROWS, top_k=2, head_pct=5.0)


def test_capture_without_a_workload_only_posts(tmp_path: Path) -> None:
    def on_run(command: list[str] | str) -> CommandResult | None:
        url = post_url(command)
        if url == "http://h/stop_profile":
            write_profile(tmp_path, "PERF1_ascend_pt", ROWS)
        return ok(command) if url else None

    executor = FakeExecutor(on_run)
    profiler = TorchNpuProfiler(make_cfg(), executor, poll_interval_s=0)

    summary = profiler.capture(url_base="http://h", out_dir=str(tmp_path), workload_command=None)

    assert [post_url(call["command"]) for call in executor.calls] == ["http://h/start_profile", "http://h/stop_profile"]
    assert summary["total_time_us"] == TOTAL_US and summary["top_kernels"][0]["count"] == 1200


def test_capture_ignores_profiles_that_existed_before(tmp_path: Path) -> None:
    write_profile(tmp_path, "PERF0_ascend_pt", [{"Name": "stale", "Total Time (us)": "1"}])
    time.sleep(0.02)

    def on_run(command: list[str] | str) -> CommandResult | None:
        url = post_url(command)
        if url == "http://h/stop_profile":
            write_profile(tmp_path, "PERF1_ascend_pt", ROWS)
        return ok(command) if url else None

    profiler = TorchNpuProfiler(make_cfg(), FakeExecutor(on_run), poll_interval_s=0)
    summary = profiler.capture(url_base="http://h", out_dir=str(tmp_path), workload_command=None)
    assert summary["total_time_us"] == TOTAL_US
    assert summary["artifacts"][1].startswith(str(tmp_path / "PERF1_ascend_pt"))


def test_capture_falls_back_to_the_configured_profiler_directory(tmp_path: Path) -> None:
    # vLLM-Ascend writes into torch_profiler_dir, which is not necessarily the harness's out_dir
    profiler_dir = tmp_path / "vllm_profile"
    config = json.dumps({"profiler": "torch", "torch_profiler_dir": str(profiler_dir)})
    cfg = make_cfg(server={"profiler_config": config})
    out_dir = tmp_path / "harness-profile"

    def on_run(command: list[str] | str) -> CommandResult | None:
        url = post_url(command)
        if url == "http://h/stop_profile":
            write_profile(profiler_dir, "PERF9_ascend_pt", ROWS)
        return ok(command) if url else None

    profiler = TorchNpuProfiler(cfg, FakeExecutor(on_run), poll_interval_s=0)

    summary = profiler.capture(url_base="http://h", out_dir=str(out_dir), workload_command=None)

    assert summary["total_time_us"] == TOTAL_US and not out_dir.exists()
    assert summary["artifacts"][0] == str(profiler_dir / "PERF9_ascend_pt")
    assert profiler._search_dirs(str(profiler_dir)) == [str(profiler_dir)]  # no duplicate when both are the same
    assert TorchNpuProfiler(make_cfg(server={"profiler_config": "{not json"}), FakeExecutor())._search_dirs("o") == ["o"]


def test_capture_analyses_a_raw_profile_directory_once(tmp_path: Path) -> None:
    def on_run(command: list[str] | str) -> CommandResult | None:
        url = post_url(command)
        if url == "http://h/stop_profile":
            write_profile(tmp_path, "PERF2_ascend_pt")  # raw: no kernel_details.csv yet
            return ok(command)
        if isinstance(command, list) and command[:2] == ["python", "-c"]:
            (tmp_path / "PERF2_ascend_pt" / "ASCEND_PROFILER_OUTPUT" / KERNEL_DETAILS).write_text(csv_text(ROWS), encoding="utf-8")
        return ok(command)

    executor = FakeExecutor(on_run)
    profiler = TorchNpuProfiler(make_cfg(profile={"analyse_timeout_s": 0.05}), executor, poll_interval_s=0.01)

    summary = profiler.capture(url_base="http://h", out_dir=str(tmp_path), workload_command=None)

    analyse_calls = [call["command"] for call in executor.calls if isinstance(call["command"], list) and call["command"][:2] == ["python", "-c"]]
    (analyse,) = analyse_calls  # exactly once, and only after the first wait expired
    assert "import torch_npu.profiler.profiler as p; p.analyse(" in analyse[2]
    assert repr(str(tmp_path / "PERF2_ascend_pt")) in analyse[2]
    assert summary["total_time_us"] == TOTAL_US and summary["source"] == "torch-npu"


def test_capture_raises_when_no_profile_appears(tmp_path: Path) -> None:
    executor = FakeExecutor(lambda command: ok(command) if post_url(command) else None)
    profiler = TorchNpuProfiler(make_cfg(profile={"analyse_timeout_s": 0.05}), executor, poll_interval_s=0.01)

    with pytest.raises(RuntimeError, match="no kernel_details.csv appeared"):
        profiler.capture(url_base="http://h", out_dir=str(tmp_path), workload_command=None)
    assert len(executor.calls) == 2  # nothing to analyse: the raw directory never appeared either

    def raw_only(command: list[str] | str) -> CommandResult | None:
        if post_url(command) == "http://h/stop_profile":
            write_profile(tmp_path, "PERF3_ascend_pt")
        return ok(command) if post_url(command) else None

    executor = FakeExecutor(raw_only)
    profiler = TorchNpuProfiler(make_cfg(profile={"analyse_timeout_s": 0.05}), executor, poll_interval_s=0.01)
    with pytest.raises(RuntimeError, match="no kernel_details.csv appeared"):
        profiler.capture(url_base="http://h", out_dir=str(tmp_path), workload_command=None)
    analyse_calls = [call for call in executor.calls if isinstance(call["command"], list) and call["command"][:2] == ["python", "-c"]]
    assert len(analyse_calls) == 1 and analyse_calls[0]["timeout_s"] == 0.05


def test_capture_reports_failed_requests_and_workloads(tmp_path: Path) -> None:
    def failing_start(command: list[str] | str) -> CommandResult | None:
        return CommandResult("curl", 7, "", "curl: (7) Failed to connect", 0.0) if post_url(command) else None

    profiler = TorchNpuProfiler(make_cfg(), FakeExecutor(failing_start), poll_interval_s=0)
    with pytest.raises(RuntimeError, match="start_profile"):
        profiler.capture(url_base="http://h", out_dir=str(tmp_path), workload_command=None)

    def failing_workload(command: list[str] | str) -> CommandResult | None:
        if post_url(command):
            return ok(command)
        return CommandResult("workload", 1, "", "server rejected the request", 0.0)

    executor = FakeExecutor(failing_workload)
    profiler = TorchNpuProfiler(make_cfg(), executor, poll_interval_s=0)
    with pytest.raises(RuntimeError, match="workload exited with status 1.*server rejected the request"):
        profiler.capture(url_base="http://h", out_dir=str(tmp_path), workload_command=["bench"])
    # start, the workload, stop: the profiler is stopped even though the workload failed
    assert [post_url(call["command"]) for call in executor.calls] == ["http://h/start_profile", None, "http://h/stop_profile"]

    def failing_stop(command: list[str] | str) -> CommandResult | None:
        url = post_url(command)
        return CommandResult("curl", 0, "profiler not started\n500", "", 0.0) if url == "http://h/stop_profile" else ok(command)

    profiler = TorchNpuProfiler(make_cfg(), FakeExecutor(failing_stop), poll_interval_s=0)
    with pytest.raises(RuntimeError, match="stop_profile.*did not return HTTP 200.*profiler not started"):
        profiler.capture(url_base="http://h", out_dir=str(tmp_path), workload_command=None)


# --- make_profiler ---------------------------------------------------------------------


def test_make_profiler_selects_by_kind() -> None:
    executor = FakeExecutor()
    assert make_profiler(make_cfg(profile={"enabled": False}), executor) is None
    assert isinstance(make_profiler(make_cfg(profile={"kind": "torch-npu"}), executor), TorchNpuProfiler)
    assert isinstance(make_profiler(make_cfg(profile={"kind": "mock"}), executor), MockProfiler)
    assert isinstance(make_profiler(make_cfg(), executor), TorchNpuProfiler)  # the default kind
    with pytest.raises(ValueError):
        make_profiler(Config({"profile": {"kind": "nsys"}}), executor)
