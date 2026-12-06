"""Tests for remote torch_npu capture with an in-memory remote filesystem."""

from __future__ import annotations

import csv
import io
import json
import shlex
from pathlib import PurePosixPath
from typing import Any

import pytest

from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult, ExecError, SshExecutor, join_command
from rsi_ascend.profiler import KERNEL_DETAILS, summarize_kernels
from rsi_ascend.remote_profiler import RemoteTorchNpuProfiler

ROWS: list[dict[str, Any]] = [
    {"Name": "aclnnMatmul,fused", "Total Time (us)": "6,000.0", "Count": "4"},
    {"Name": "aclnnRmsNorm", "Total Time (us)": "3000.0", "Count": "2"},
    {"Name": "aclnnAdd", "Total Time (us)": "1000.0", "Count": "1"},
]
BASE = "http://ascend:8000"


def csv_text(rows: list[dict[str, Any]]) -> str:
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def make_cfg(
    *, top_k: int = 15, head_pct: float = 5.0, timeout_s: float = 0.001, profiler_dir: str | None = None
) -> Config:
    profiler_config = {"torch_profiler_dir": profiler_dir} if profiler_dir else {}
    return Config(
        {
            "server": {"profiler_config": json.dumps(profiler_config)},
            "profile": {"top_k": top_k, "head_pct": head_pct, "analyse_timeout_s": timeout_s},
        }
    )


def result(
    command: list[str] | str, returncode: int = 0, stdout: str = "", stderr: str = ""
) -> CommandResult:
    return CommandResult(join_command(command), returncode, stdout, stderr, 0.0)


class FakeRemoteExecutor(SshExecutor):
    """An SshExecutor stand-in whose commands operate only on Python objects."""

    kind = "fake-ssh"

    def __init__(self) -> None:
        super().__init__("unused")
        self.directories: set[str] = set()
        self.files: dict[str, str] = {}
        self.calls: list[dict[str, Any]] = []
        self.events: list[str] = []
        self.reads: list[str] = []
        self.stop_hook: Any = None
        self.analyse_hook: Any = None
        self.post_results: dict[str, CommandResult] = {}
        self.workload_result: CommandResult | None = None
        self.analyse_result: CommandResult | None = None

    def add_dir(self, path: str) -> None:
        directory = PurePosixPath(path)
        self.directories.add(str(directory))
        self.directories.update(str(parent) for parent in directory.parents)

    def add_file(self, path: str, text: str) -> None:
        file_path = PurePosixPath(path)
        self.add_dir(str(file_path.parent))
        self.files[str(file_path)] = text

    def add_profile(self, directory: str, rows: list[dict[str, Any]] | None = ROWS) -> str:
        output_dir = f"{directory}/ASCEND_PROFILER_OUTPUT"
        self.add_dir(output_dir)
        details = f"{output_dir}/{KERNEL_DETAILS}"
        if rows is not None:
            self.add_file(details, csv_text(rows))
        return details

    def run(
        self,
        command: list[str] | str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> CommandResult:
        self.calls.append(
            {"command": command, "cwd": cwd, "env": env, "timeout_s": timeout_s}
        )
        if isinstance(command, str) and command.startswith("find "):
            return self._find(command)
        if isinstance(command, list) and command[:5] == ["curl", "-sS", "-X", "POST", "-w"]:
            endpoint = command[-1].rsplit("/", 1)[-1]
            self.events.append(endpoint)
            if endpoint in self.post_results:
                return self.post_results[endpoint]
            if endpoint == "stop_profile" and self.stop_hook is not None:
                self.stop_hook()
            return result(command, stdout="\n200")
        if isinstance(command, list) and command[:2] == ["python", "-c"]:
            self.events.append("analyse")
            if self.analyse_hook is not None:
                self.analyse_hook()
            return self.analyse_result or result(command)
        if isinstance(command, list):
            self.events.append("workload")
            return self.workload_result or result(command)
        raise AssertionError(f"unexpected remote command: {command!r}")

    def read_text(self, path: str, *, timeout_s: float = 60.0) -> str:
        self.reads.append(path)
        try:
            return self.files[path]
        except KeyError as exc:
            raise ExecError(f"remote file does not exist: {path}") from exc

    @staticmethod
    def _within(path: str, root: str) -> bool:
        candidate_path = PurePosixPath(path)
        root_path = PurePosixPath(root)
        return candidate_path == root_path or root_path in candidate_path.parents

    def _find(self, command: str) -> CommandResult:
        parts = shlex.split(command)
        root = parts[1]
        if root not in self.directories:
            return result(command, 1, stderr=f"find: {root}: No such file or directory")
        if "-type" in parts:
            found = [
                path
                for path in self.directories
                if self._within(path, root) and PurePosixPath(path).name.endswith("_ascend_pt")
            ]
        else:
            found = [
                path
                for path in self.files
                if self._within(path, root) and PurePosixPath(path).name == KERNEL_DETAILS
            ]
        stdout = "".join(f"{path}\n" for path in sorted(found, reverse=True))
        if "|" in parts:
            stdout = "".join(stdout.splitlines(keepends=True)[:1])
        return result(command, stdout=stdout)


def capture(
    executor: FakeRemoteExecutor, cfg: Config | None = None, workload: list[str] | None = None
) -> dict[str, Any]:
    profiler = RemoteTorchNpuProfiler(cfg or make_cfg(), executor, poll_interval_s=0)
    return profiler.capture(url_base=BASE, out_dir="/profiles", workload_command=workload)


def test_capture_orders_remote_work_and_summarises_new_csv() -> None:
    executor = FakeRemoteExecutor()
    executor.add_dir("/profiles")
    stale_details = executor.add_profile(
        "/profiles/PERF0_ascend_pt", [{"Name": "stale", "Total Time (us)": "999"}]
    )
    new_details = "/profiles/PERF1_ascend_pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv"
    executor.stop_hook = lambda: executor.add_profile("/profiles/PERF1_ascend_pt")
    workload = ["vllm", "bench", "serve", "--num-prompts", "2"]

    summary = capture(executor, make_cfg(top_k=2), workload)

    assert executor.events[:3] == ["start_profile", "workload", "stop_profile"]
    assert executor.reads == [new_details]
    assert stale_details not in executor.reads
    assert set(summary) == {"total_time_us", "top_kernels", "heads", "source", "artifacts", "analysis"}
    assert summary["source"] == "torch-npu-ssh"
    assert summary["analysis"] == "local"
    assert summary["artifacts"] == ["/profiles/PERF1_ascend_pt", new_details]
    expected = summarize_kernels(ROWS, top_k=2, head_pct=5.0)
    assert summary["total_time_us"] == expected["total_time_us"]
    assert summary["top_kernels"] == expected["top_kernels"]
    assert summary["heads"] == expected["heads"]
    assert summary["top_kernels"][0]["name"] == "aclnnMatmul,fused"


def test_workload_failure_still_posts_stop_and_reports_output() -> None:
    executor = FakeRemoteExecutor()
    executor.add_dir("/profiles")
    executor.workload_result = result("bench", 9, "partial stdout", "bad workload")

    with pytest.raises(RuntimeError, match="workload exited with status 9.*bad workload"):
        capture(executor, workload=["bench"])

    assert executor.events == ["start_profile", "workload", "stop_profile"]
    assert executor.reads == []


def test_raw_profile_is_analysed_remotely_once_then_read() -> None:
    executor = FakeRemoteExecutor()
    executor.add_dir("/profiles")
    directory = "/profiles/PERF2_ascend_pt"
    executor.stop_hook = lambda: executor.add_profile(directory, rows=None)
    executor.analyse_hook = lambda: executor.add_profile(directory)

    summary = capture(executor)

    assert executor.events == ["start_profile", "stop_profile", "analyse"]
    analyse_calls = [
        call for call in executor.calls
        if isinstance(call["command"], list) and call["command"][:2] == ["python", "-c"]
    ]
    assert len(analyse_calls) == 1
    code = analyse_calls[0]["command"][2]
    assert code == f"import torch_npu.profiler.profiler as p; p.analyse({directory!r})"
    assert summary["total_time_us"] == 10000.0
    assert summary["analysis"] == "local"


def test_configured_profiler_root_is_used_and_missing_out_dir_is_ignored() -> None:
    executor = FakeRemoteExecutor()
    executor.add_dir("/configured")
    directory = "/configured/PERF3_ascend_pt"
    executor.stop_hook = lambda: executor.add_profile(directory)

    profiler = RemoteTorchNpuProfiler(
        make_cfg(profiler_dir="/configured"), executor, poll_interval_s=0
    )
    summary = profiler.capture(url_base=BASE, out_dir="/missing", workload_command=None)

    assert summary["artifacts"][0] == directory
    assert summary["total_time_us"] == 10000.0


def test_missing_new_profile_times_out_without_analyse() -> None:
    executor = FakeRemoteExecutor()
    executor.add_dir("/profiles")

    with pytest.raises(RuntimeError, match="no kernel_details.csv appeared.*0.001 s"):
        capture(executor)

    assert executor.events == ["start_profile", "stop_profile"]
    assert "analyse" not in executor.events
    find_calls = [call for call in executor.calls if str(call["command"]).startswith("find ")]
    assert find_calls
    assert all(call["timeout_s"] == 0.001 for call in find_calls)


@pytest.mark.parametrize("endpoint", ["start_profile", "stop_profile"])
def test_post_http_errors_are_clear(endpoint: str) -> None:
    executor = FakeRemoteExecutor()
    executor.add_dir("/profiles")
    executor.post_results[endpoint] = result(
        "curl", stdout="profiler unavailable\n503", stderr="curl warning"
    )

    with pytest.raises(RuntimeError, match=rf"{endpoint}.*HTTP 200.*503.*profiler unavailable"):
        capture(executor)

    expected_events = ["start_profile"] if endpoint == "start_profile" else ["start_profile", "stop_profile"]
    assert executor.events == expected_events


def test_analysis_failure_contains_bounded_remote_output() -> None:
    executor = FakeRemoteExecutor()
    executor.add_dir("/profiles")
    executor.stop_hook = lambda: executor.add_profile("/profiles/PERF4_ascend_pt", rows=None)
    executor.analyse_result = result("python", 2, "x" * 3000, "analysis broke")

    with pytest.raises(RuntimeError) as caught:
        capture(executor)

    message = str(caught.value)
    assert "analysing remote profile /profiles/PERF4_ascend_pt" in message
    assert "analysis broke" in message
    assert len(message) < 2300
    assert executor.events.count("analyse") == 1
