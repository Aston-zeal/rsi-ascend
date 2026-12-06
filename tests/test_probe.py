"""Tests for ``rsi_ascend.probe``: pytest, the standard library and a fake executor only."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult, ExecError, Executor, join_command
from rsi_ascend.probe import (
    CANN_QUERY,
    PACKAGES,
    PACKAGE_QUERY,
    PROBE_KEYS,
    PROBE_TIMEOUT_S,
    cann_version_in,
    model_info_in,
    parse_npu_smi,
    probe_host,
)
from rsi_ascend.util import deep_merge

NPU_SMI = """
+--------------------------------------------------------------------------------------------------+
| npu-smi 24.1.rc2                 Version: 24.1.rc2                                              |
+---------------------------+---------------+----------------------------------------------------+
| NPU     Name              | Health        | Power(W)     Temp(C)           Hugepages-Usage(page) |
| Chip    Device            | Bus-Id        | AICore(%)    HBM-Usage(MB)            HBM-Usage(%)  |
===========================+===============+====================================================|
|   0     910B4             | OK            | 101.0        42                  0    / 0         |
|   0     0                 | 0000:C1:00.0  | 0            0  / 0                 0    / 0        |
+===========================+===============+====================================================+
|   1     910B4             | OK            | 100.5        43                  0    / 0         |
|   1     0                 | 0000:C2:00.0  | 0            0  / 0                 0    / 0        |
+===========================+===============+====================================================+
|   2     910B4             | Warning       | 99.0         85                  0    / 0         |
|   2     0                 | 0000:C3:00.0  | 0            0  / 0                 0    / 0        |
+===========================+===============+====================================================+
"""

# What the one-liner prints: versions keyed by distribution name, null for a package that is missing.
PACKAGES_JSON = json.dumps({"torch-npu": "7.3.1", "vllm-ascend": "0.9.2", "vllm": "0.10.2"})


class FakeExecutor(Executor):
    """Scripted stand-in: answers ``run`` from a queue instead of starting any process."""

    kind = "fake"

    def __init__(self, results: Sequence[CommandResult | Exception] = ()) -> None:
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    def run(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, timeout_s: float | None = None) -> CommandResult:
        self.calls.append({"command": command, "cwd": cwd, "env": env, "timeout_s": timeout_s})
        outcome = self.results.pop(0) if self.results else CommandResult(join_command(command), 1, "", "", 0.1)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def start_background(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, log_path: str) -> dict[str, Any]:
        raise AssertionError("probing must not start a server")

    def stop_background(self, handle: dict[str, Any], *, grace_s: float = 15.0) -> None:
        raise AssertionError("probing must not stop a server")

    def http_get(self, url: str, *, timeout_s: float = 5.0) -> tuple[int, str]:
        raise AssertionError("probing must not poll the server")


def make_cfg(**overrides: Any) -> Config:
    return Config(deep_merge({"session": {"work_dir": "work"}, "model": {"path": "Qwen/Qwen2.5-7B-Instruct"}}, overrides))


def ok(command: str, stdout: str) -> CommandResult:
    return CommandResult(command, 0, stdout, "", 0.1)


# --- mock and short-circuited probes -------------------------------------------------


def test_mock_probe_returns_the_documented_keys_without_running_commands() -> None:
    executor = FakeExecutor()
    cfg = make_cfg(probe={"kind": "mock"}, hardware={"npus": 4})

    result = probe_host(cfg, executor)

    assert list(result) == list(PROBE_KEYS)
    assert result == {
        "hardware_type": "mock",
        "soc": None,
        "cann_version": None,
        "torch_npu_version": None,
        "vllm_ascend_version": None,
        "vllm_version": None,
        "npu_count": 4,
        "model_type": None,
        "architecture": None,
        "raw": {},
    }
    assert executor.calls == []


def test_configured_hardware_type_skips_the_hardware_commands() -> None:
    executor = FakeExecutor()
    cfg = make_cfg(hardware={"type": "Ascend910B4", "npus": 8})  # probe.kind stays "auto"

    result = probe_host(cfg, executor)

    assert result["hardware_type"] == "Ascend910B4" and result["npu_count"] == 8
    assert result["cann_version"] is None and result["raw"] == {}
    assert executor.calls == []


# --- automatic probe -------------------------------------------------------------------


def test_auto_probe_runs_three_commands_and_fills_the_fields(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}), encoding="utf-8")
    executor = FakeExecutor([ok("npu-smi info", NPU_SMI), ok("cat", "version=8.0.RC2\n"), ok("python -c", PACKAGES_JSON + "\n")])
    cfg = make_cfg(model={"path": str(tmp_path)})

    result = probe_host(cfg, executor)

    assert result == {
        "hardware_type": "Ascend910B4",
        "soc": "Ascend910B4",
        "cann_version": "8.0.RC2",
        "torch_npu_version": "7.3.1",
        "vllm_ascend_version": "0.9.2",
        "vllm_version": "0.10.2",
        "npu_count": 3,
        "model_type": "qwen2",
        "architecture": "Qwen2ForCausalLM",
        "raw": {"npu_smi": NPU_SMI, "cann": "version=8.0.RC2\n", "packages": PACKAGES_JSON + "\n"},
    }
    commands = [call["command"] for call in executor.calls]
    assert commands[0] == ["npu-smi", "info"]
    assert isinstance(commands[1], str) and "ascend-toolkit/latest/" in commands[1] and commands[1] == CANN_QUERY
    assert commands[2] == ["python", "-c", PACKAGE_QUERY]
    assert all(call["timeout_s"] == PROBE_TIMEOUT_S for call in executor.calls)


def test_auto_probe_failing_commands_leave_their_fields_none(tmp_path: Path) -> None:
    executor = FakeExecutor(
        [
            ExecError("could not run `npu-smi info`: [WinError 2] The system cannot find the file specified."),
            CommandResult(CANN_QUERY, 2, "", "grep: No such file or directory", 0.1),
            ok("python -c", "Traceback ... ModuleNotFoundError"),
        ]
    )
    cfg = make_cfg(model={"path": str(tmp_path / "missing-model")})

    result = probe_host(cfg, executor)

    assert result["hardware_type"] is None and result["soc"] is None and result["npu_count"] is None
    assert result["cann_version"] is None
    assert (result["torch_npu_version"], result["vllm_ascend_version"], result["vllm_version"]) == (None, None, None)
    assert (result["model_type"], result["architecture"]) == (None, None)
    assert set(result["raw"]) == {"npu_smi", "cann", "packages"}
    assert "npu-smi info" in result["raw"]["npu_smi"] and "grep" in result["raw"]["cann"] and "Traceback" in result["raw"]["packages"]


def test_auto_probe_reports_missing_packages_as_none(tmp_path: Path) -> None:
    versions = json.dumps({"torch-npu": None, "vllm-ascend": "0.9.2", "vllm": None})
    executor = FakeExecutor([CommandResult("npu-smi info", 1, "", "npu-smi: command not found", 0.1), ok("x", ""), ok("python -c", versions)])
    result = probe_host(make_cfg(model={"path": str(tmp_path)}), executor)  # no config.json in the model directory
    assert (result["torch_npu_version"], result["vllm_ascend_version"], result["vllm_version"]) == (None, "0.9.2", None)
    assert result["npu_count"] is None and result["cann_version"] is None


def test_raw_outputs_are_truncated_to_2000_characters() -> None:
    long_output = "z" * 5000
    executor = FakeExecutor([ok("npu-smi info", long_output), ok("x", ""), ok("python -c", "not json")])
    result = probe_host(make_cfg(), executor)
    assert result["raw"]["npu_smi"] == "z" * 2000
    assert result["hardware_type"] is None  # the long output names no SoC


# --- parsers ---------------------------------------------------------------------------


def test_parse_npu_smi_counts_npu_lines_and_normalises_the_name() -> None:
    assert parse_npu_smi(NPU_SMI) == ("Ascend910B4", 3)
    prefixed = NPU_SMI.replace("910B4", "Ascend910B4")
    assert parse_npu_smi(prefixed) == ("Ascend910B4", 3)
    single = (
        "| NPU     Name              | Health        | Power(W)     Temp(C)           |\n"
        "| Chip    Device            | Bus-Id        | AICore(%)    HBM-Usage(MB)     |\n"
        "|   0     310P3             | OK            | 0            40                |\n"
        "|   0     0                 | 0000:C1:00.0  | 0            0                 |\n"
    )
    assert parse_npu_smi(single) == ("Ascend310P3", 1)


def test_parse_npu_smi_falls_back_to_a_name_search() -> None:
    unusual = "accelerator: Ascend910B3\ncards: 4\n"
    assert parse_npu_smi(unusual) == ("Ascend910B3", None)  # no table to count
    assert parse_npu_smi("nothing recognisable\n") == (None, None)
    assert parse_npu_smi("") == (None, None)


def test_cann_version_in_reads_the_first_version_line() -> None:
    assert cann_version_in("[Package]\nname=ascend-toolkit\nversion=8.0.RC2\nbase_version=8.0.RC2\n") == "8.0.RC2"
    assert cann_version_in('Version : "7.0.0"\n') == "7.0.0"
    assert cann_version_in("no version here") is None
    assert cann_version_in("") is None


def test_model_info_in_reads_a_local_config_json(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}), encoding="utf-8")
    assert model_info_in(str(tmp_path)) == ("llama", "LlamaForCausalLM")
    assert model_info_in(str(tmp_path / "config.json")) == (None, None)  # a file, not the model directory
    assert model_info_in(str(tmp_path / "elsewhere")) == (None, None)
    assert model_info_in("Qwen/Qwen2.5-7B-Instruct") == (None, None)  # a repository id, not a local directory
    assert model_info_in(None) == (None, None)
    (tmp_path / "config.json").write_text("{broken", encoding="utf-8")
    assert model_info_in(str(tmp_path)) == (None, None)
    (tmp_path / "config.json").write_text(json.dumps({"architectures": []}), encoding="utf-8")
    assert model_info_in(str(tmp_path)) == (None, None)


def test_package_query_is_valid_python_and_names_every_package() -> None:
    compile(PACKAGE_QUERY, "<package-query>", "exec")  # one line, no statements that need a newline
    assert "\n" not in PACKAGE_QUERY
    for key, name in PACKAGES:
        assert key in PROBE_KEYS and f"'{name}'" in PACKAGE_QUERY
