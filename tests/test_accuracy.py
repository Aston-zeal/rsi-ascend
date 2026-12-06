"""Tests for ``rsi_ascend.accuracy``: pytest, the standard library and a fake executor only."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from rsi_ascend.accuracy import (
    SCORE_KEYS,
    AccuracyRunner,
    CommandAccuracyRunner,
    MockAccuracyRunner,
    make_accuracy_runner,
    score_in,
)
from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult, ExecError, Executor, join_command
from rsi_ascend.measurement import AccuracyError
from rsi_ascend.util import deep_merge


class FakeExecutor(Executor):
    """Scripted stand-in: answers ``run`` from a queue instead of starting any process."""

    kind = "fake"

    def __init__(self, results: Sequence[CommandResult | Exception] = ()) -> None:
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    def run(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, timeout_s: float | None = None) -> CommandResult:
        self.calls.append({"command": command, "cwd": cwd, "env": env, "timeout_s": timeout_s})
        outcome = self.results.pop(0) if self.results else CommandResult(join_command(command), 0, "", "", 0.5)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def start_background(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, log_path: str) -> dict[str, Any]:
        raise AssertionError("the accuracy gate must not start a server")

    def stop_background(self, handle: dict[str, Any], *, grace_s: float = 15.0) -> None:
        raise AssertionError("the accuracy gate must not stop a server")

    def http_get(self, url: str, *, timeout_s: float = 5.0) -> tuple[int, str]:
        raise AssertionError("the accuracy gate must not poll the server")


def make_cfg(tmp_path: Path, **overrides: Any) -> Config:
    base = {
        "session": {"work_dir": str(tmp_path / "work")},
        "model": {"path": "Qwen/Qwen2.5-7B-Instruct"},
        "objective": {"accuracy": {"kind": "command", "command": "python eval.py --model Qwen/Qwen2.5-7B-Instruct"}},
    }
    return Config(deep_merge(base, overrides))


# --- score_in -------------------------------------------------------------------------


@pytest.mark.parametrize("key", SCORE_KEYS)
def test_score_in_prefers_a_json_key_over_the_last_number(key: str) -> None:
    assert score_in(json.dumps({key: 0.7, "samples": 100})) == 0.7
    assert score_in(f"loading weights ...\n{{\"{key}\": 0.91}}\nfinished in 3 s") == 0.91


@pytest.mark.parametrize(
    ("stdout", "score"),
    [
        ("Loading model...\nSamples: 200\nAccuracy: 0.8123\n", 0.8123),
        ("42", 42.0),
        ("rate 1e-2", 0.01),
        ("delta -0.5", -0.5),
        ("85%", 85.0),
        ('{"score": "0.66"}', 0.66),
        ('{"score": 0.5, "acc": 0.25}', 0.5),  # keys are tried in the documented order
        ("", None),
        ("no number here", None),
        ('{"score": "high"}', None),
        ('{"score": NaN}', None),
    ],
)
def test_score_in_finds_the_last_number_or_nothing(stdout: str, score: float | None) -> None:
    assert score_in(stdout) == score


# --- CommandAccuracyRunner --------------------------------------------------------------


def test_command_runner_reports_the_last_number(tmp_path: Path) -> None:
    executor = FakeExecutor([CommandResult("python eval.py", 0, "Samples: 200\nAccuracy: 0.8123\n", "", 12.5)])
    cfg = make_cfg(tmp_path)

    score = CommandAccuracyRunner(cfg, executor).run(stack_fingerprint="f" * 16, out_dir=str(tmp_path))

    assert score == 0.8123
    (call,) = executor.calls
    assert call["command"] == "python eval.py --model Qwen/Qwen2.5-7B-Instruct"
    assert call["cwd"] == str(cfg.work_dir()) and call["timeout_s"] == 3600.0


def test_command_runner_accepts_a_list_command(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path, objective={"accuracy": {"command": ["python", "eval.py", "--json"]}})
    executor = FakeExecutor([CommandResult("x", 0, json.dumps({"exact_match": 0.93, "n": 500}), "", 1.0)])
    assert CommandAccuracyRunner(cfg, executor).run(stack_fingerprint="f" * 16, out_dir="o") == 0.93
    assert executor.calls[0]["command"] == ["python", "eval.py", "--json"]


def test_command_runner_nonzero_exit_is_an_accuracy_error(tmp_path: Path) -> None:
    executor = FakeExecutor([CommandResult("python eval.py", 3, "Accuracy: 0.9", "y" * 2500 + "OOM", 1.0)])
    with pytest.raises(AccuracyError) as caught:
        CommandAccuracyRunner(make_cfg(tmp_path), executor).run(stack_fingerprint="f" * 16, out_dir="o")
    assert "status 3" in str(caught.value) and str(caught.value).endswith("OOM")
    assert "y" * 2001 not in str(caught.value)  # only the last 2000 characters of stderr


def test_command_runner_output_without_a_score_is_an_accuracy_error(tmp_path: Path) -> None:
    executor = FakeExecutor([CommandResult("python eval.py", 0, "evaluation finished", "", 1.0)])
    with pytest.raises(AccuracyError, match="printed no score"):
        CommandAccuracyRunner(make_cfg(tmp_path), executor).run(stack_fingerprint="f" * 16, out_dir="o")


def test_command_runner_command_that_cannot_run_is_an_accuracy_error(tmp_path: Path) -> None:
    executor = FakeExecutor([ExecError("could not run `python eval.py`: No such file or directory")])
    with pytest.raises(AccuracyError, match="could not run"):
        CommandAccuracyRunner(make_cfg(tmp_path), executor).run(stack_fingerprint="f" * 16, out_dir="o")


@pytest.mark.parametrize("command", ["", "   ", None])
def test_command_runner_with_an_empty_command_raises_value_error(tmp_path: Path, command: Any) -> None:
    cfg = make_cfg(tmp_path, objective={"accuracy": {"command": command}})
    with pytest.raises(ValueError, match="objective.accuracy.command"):
        CommandAccuracyRunner(cfg, FakeExecutor())


# --- MockAccuracyRunner ----------------------------------------------------------------


def mock_env(monkeypatch: pytest.MonkeyPatch, **values: str | None) -> None:
    monkeypatch.delenv("RSI_MOCK_ACCURACY", raising=False)
    monkeypatch.delenv("RSI_MOCK_ACCURACY_DROP_FPS", raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def test_mock_runner_defaults_to_0_80(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_env(monkeypatch)
    assert MockAccuracyRunner().run(stack_fingerprint="f" * 16, out_dir="o") == 0.80


def test_mock_runner_reads_the_env_and_drops_for_listed_fingerprints(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_env(monkeypatch, RSI_MOCK_ACCURACY="0.91", RSI_MOCK_ACCURACY_DROP_FPS="0123456789abcdef, ffffffffffffffff")
    runner = MockAccuracyRunner(make_cfg(Path(".")))
    assert runner.run(stack_fingerprint="0123456789abcdef", out_dir="o") == pytest.approx(0.81)
    assert runner.run(stack_fingerprint="ffffffffffffffff", out_dir="o") == pytest.approx(0.81)
    assert runner.run(stack_fingerprint="0000000000000000", out_dir="o") == 0.91


# --- make_accuracy_runner --------------------------------------------------------------


def test_make_accuracy_runner_returns_none_when_disabled(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path, objective={"accuracy": {"enabled": False, "kind": "command", "command": ""}})
    assert make_accuracy_runner(cfg, FakeExecutor()) is None  # not even the empty command is validated


def test_make_accuracy_runner_returns_none_without_a_kind(tmp_path: Path) -> None:
    assert make_accuracy_runner(Config({}), FakeExecutor()) is None  # the default: enabled, but no kind


def test_make_accuracy_runner_selects_by_kind(tmp_path: Path) -> None:
    assert isinstance(make_accuracy_runner(make_cfg(tmp_path), FakeExecutor()), CommandAccuracyRunner)
    cfg = make_cfg(tmp_path, objective={"accuracy": {"kind": "mock"}})
    assert isinstance(make_accuracy_runner(cfg, FakeExecutor()), MockAccuracyRunner)
    assert isinstance(make_accuracy_runner(cfg, FakeExecutor()), AccuracyRunner)
    with pytest.raises(ValueError):
        make_accuracy_runner(make_cfg(tmp_path, objective={"accuracy": {"kind": "lm_eval"}}), FakeExecutor())
