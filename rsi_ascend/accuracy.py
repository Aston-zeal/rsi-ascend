"""Accuracy gate adapters: an external command and an offline mock."""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any

from .config import Config
from .executor import ExecError, Executor
from .measurement import AccuracyError

#: Timeout of the legacy single accuracy command, in seconds.
COMMAND_TIMEOUT_S = 3600.0
#: Default timeout of each command in an accuracy suite, in seconds.
COMMAND_SUITE_TIMEOUT_S = 7200.0
#: Characters of stderr kept in an ``AccuracyError`` message.
ERROR_TAIL_CHARS = 2000
#: Keys of a JSON result that hold the score.
SCORE_KEYS: tuple[str, ...] = ("score", "accuracy", "acc", "exact_match")

_NUMBER_TEXT = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
_NUMBER = re.compile(_NUMBER_TEXT)
# ``"score": 0.85`` (any of SCORE_KEYS) anywhere in the output, for tools that print logs before their result.
_SCORE_PAIR = re.compile(r'"(?:' + "|".join(SCORE_KEYS) + r')"\s*:\s*(' + _NUMBER_TEXT + r")")


def _to_float(value: Any) -> float | None:
    """``value`` as a finite float (numbers and numeric strings); ``None`` for anything else."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
    if not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def score_in(text: str) -> float | None:
    """The score in a command's output: a documented key of a JSON object, else the last number; ``None`` when absent.

    When the whole output is a JSON object with one of ``SCORE_KEYS``, that value
    wins. Otherwise the last ``"key": number`` pair with such a key is used, and
    failing that the last number anywhere in the output.
    """
    try:
        whole = json.loads(text)
    except ValueError:
        whole = None
    if isinstance(whole, dict):
        for key in SCORE_KEYS:
            if key in whole:
                score = _to_float(whole[key])
                if score is not None:
                    return score
    pairs = _SCORE_PAIR.findall(text)
    if pairs:
        return float(pairs[-1])
    numbers = _NUMBER.findall(text)
    return float(numbers[-1]) if numbers else None


class AccuracyRunner:
    """Base class: evaluates the accuracy gate against a server that is already up."""

    def run(self, *, stack_fingerprint: str, out_dir: str) -> float | dict[str, float]:
        """Return one accuracy score or a benchmark-to-score mapping; raise ``AccuracyError`` when it cannot."""
        raise NotImplementedError


class CommandAccuracyRunner(AccuracyRunner):
    """Runs ``objective.accuracy.command`` in the work directory.

    The command must exit with status 0 and print the score: either a JSON object
    with a ``score``, ``accuracy``, ``acc`` or ``exact_match`` key, or the score
    as the last number on stdout.
    """

    def __init__(self, cfg: Config, executor: Executor) -> None:
        command = cfg.get("objective.accuracy.command")
        if not command or not str(command).strip():
            raise ValueError("objective.accuracy.command is empty; set it or choose another objective.accuracy.kind")
        self.cfg = cfg
        self.executor = executor
        self.command = command

    def run(self, *, stack_fingerprint: str, out_dir: str) -> float:
        try:
            result = self.executor.run(
                self.command,
                cwd=self.executor.execution_dir(str(self.cfg.work_dir())),
                timeout_s=COMMAND_TIMEOUT_S,
            )
        except ExecError as exc:
            raise AccuracyError(f"accuracy command could not run: {exc}") from exc
        if not result.ok:
            raise AccuracyError(
                f"accuracy command exited with status {result.returncode}: {result.stderr[-ERROR_TAIL_CHARS:]}"
            )
        score = score_in(result.stdout)
        if score is None:
            detail = f" (stdout tail: {' '.join(result.stdout.split())[-300:]})" if result.stdout.strip() else ""
            raise AccuracyError(
                "accuracy command printed no score: expected a JSON object with a "
                f"{', '.join(SCORE_KEYS)} key or a number on stdout{detail}"
            )
        return score


class CommandSuiteAccuracyRunner(AccuracyRunner):
    """Run each configured accuracy benchmark sequentially and return its score by name."""

    def __init__(self, cfg: Config, executor: Executor) -> None:
        commands = cfg.get("objective.accuracy.commands")
        if not isinstance(commands, dict) or not commands:
            raise ValueError("objective.accuracy.commands must be a non-empty mapping for kind command-suite")
        for benchmark, command in commands.items():
            if not str(benchmark).strip():
                raise ValueError("objective.accuracy.commands contains an empty benchmark name")
            if not command or (isinstance(command, str) and not command.strip()):
                raise ValueError(f"objective.accuracy.commands.{benchmark} is empty")
        self.cfg = cfg
        self.executor = executor
        self.commands = dict(commands)
        self.timeout_s = float(cfg.get("objective.accuracy.timeout_s", COMMAND_SUITE_TIMEOUT_S))

    def run(self, *, stack_fingerprint: str, out_dir: str) -> dict[str, float]:
        scores: dict[str, float] = {}
        cwd = self.executor.execution_dir(str(self.cfg.work_dir()))
        env = {
            "RSI_ACCURACY_OUT_DIR": str(out_dir),
            "RSI_STACK_FINGERPRINT": str(stack_fingerprint),
        }
        for benchmark, command in self.commands.items():
            name = str(benchmark)
            try:
                result = self.executor.run(
                    command,
                    cwd=cwd,
                    env=env,
                    timeout_s=self.timeout_s,
                )
            except ExecError as exc:
                raise AccuracyError(f"accuracy benchmark {name!r} could not run: {exc}") from exc
            if not result.ok:
                raise AccuracyError(
                    f"accuracy benchmark {name!r} exited with status {result.returncode}: "
                    f"{result.stderr[-ERROR_TAIL_CHARS:]}"
                )
            score = score_in(result.stdout)
            if score is None:
                detail = f" (stdout tail: {' '.join(result.stdout.split())[-300:]})" if result.stdout.strip() else ""
                raise AccuracyError(
                    f"accuracy benchmark {name!r} printed no score: expected a JSON object with a "
                    f"{', '.join(SCORE_KEYS)} key or a number on stdout{detail}"
                )
            scores[name] = score
        return scores


class MockAccuracyRunner(AccuracyRunner):
    """Offline stand-in: ``RSI_MOCK_ACCURACY`` (default 0.80), minus 0.10 for the fingerprints in ``RSI_MOCK_ACCURACY_DROP_FPS``."""

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg

    def run(self, *, stack_fingerprint: str, out_dir: str) -> float:
        score = _to_float(os.environ.get("RSI_MOCK_ACCURACY") or "0.80")
        drop = os.environ.get("RSI_MOCK_ACCURACY_DROP_FPS")
        if drop and stack_fingerprint in [part for part in re.split(r"[,;\s]+", drop) if part]:
            score = (score or 0.0) - 0.10
        return score if score is not None else 0.80


def make_accuracy_runner(cfg: Config, executor: Executor) -> AccuracyRunner | None:
    """The accuracy runner named by ``objective.accuracy.kind``; ``None`` when the gate is disabled or has no kind."""
    if not cfg.get("objective.accuracy.enabled", True):
        return None
    kind = cfg.get("objective.accuracy.kind")
    if kind is None:
        return None
    if kind == "command":
        return CommandAccuracyRunner(cfg, executor)
    if kind == "command-suite":
        return CommandSuiteAccuracyRunner(cfg, executor)
    if kind == "mock":
        return MockAccuracyRunner(cfg)
    raise ValueError(f"objective.accuracy.kind must be one of command, command-suite, mock; got {kind!r}")
