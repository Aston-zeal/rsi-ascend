"""Local evidence artifacts and required-log gates tested with a fake executor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rsi_ascend.config import Config
from rsi_ascend.evidence import LogCollector
from rsi_ascend.executor import ExecError, Executor


class FakeExecutor(Executor):
    """An in-memory execution-host filesystem with unused HTTP methods."""

    def __init__(self, files: dict[str, str | Exception]) -> None:
        self.files = dict(files)
        self.read_calls: list[str] = []

    def http_get(self, url: str, *, timeout_s: float = 5.0) -> tuple[int, str]:
        raise AssertionError("log collection must not make HTTP GET requests")

    def http_post_json(
        self, url: str, payload: dict[str, Any], *, timeout_s: float = 30.0
    ) -> tuple[int, str]:
        raise AssertionError("log collection must not make HTTP POST requests")

    def read_text(self, path: str, *, timeout_s: float = 60.0) -> str:
        self.read_calls.append(path)
        outcome = self.files.get(path, ExecError(f"unreadable log: {path}"))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_collects_bounded_log_tails_and_writes_matching_index(tmp_path: Path) -> None:
    executor = FakeExecutor(
        {
            "/srv/prefill.log": "0123456789",
            "/srv/decode.log": "abc",
        }
    )
    cfg = Config(
        {
            "evidence": {
                "log_paths": ["/srv/decode.log"],
                "max_bytes_per_log": 5,
            }
        }
    )

    summary = LogCollector(cfg, executor).collect(
        local_dir=tmp_path, primary_log="/srv/prefill.log"
    )

    assert summary["collected"] == 2 and summary["failed"] == 0
    assert executor.read_calls == ["/srv/prefill.log", "/srv/decode.log"]
    prefill, decode = summary["entries"]
    assert prefill == {
        "source": "/srv/prefill.log",
        "local_path": str(tmp_path / "logs" / "prefill.log"),
        "bytes": 5,
        "error": None,
    }
    assert Path(prefill["local_path"]).read_bytes() == b"56789"
    assert Path(decode["local_path"]).read_bytes() == b"abc"
    assert decode["bytes"] == 3
    index_path = tmp_path / "logs" / "index.json"
    assert json.loads(index_path.read_text(encoding="utf-8")) == summary


def test_unreadable_optional_log_is_indexed_without_raising(tmp_path: Path) -> None:
    executor = FakeExecutor({"/srv/decode.log": "ready\n"})
    cfg = Config({"evidence": {"log_paths": ["/srv/missing.log"]}})

    summary = LogCollector(cfg, executor).collect(
        local_dir=tmp_path, primary_log="/srv/decode.log"
    )

    assert summary["collected"] == 1 and summary["failed"] == 1
    failed = summary["entries"][1]
    assert failed["source"] == "/srv/missing.log"
    assert failed["local_path"] is None and failed["bytes"] == 0
    assert "unreadable log" in failed["error"]
    indexed = json.loads((tmp_path / "logs" / "index.json").read_text(encoding="utf-8"))
    assert indexed == summary


def test_required_log_failure_raises_only_after_all_logs_and_index_are_written(
    tmp_path: Path,
) -> None:
    executor = FakeExecutor({"/srv/router.log": "route ready\n"})
    cfg = Config(
        {
            "evidence": {
                "required": True,
                "log_paths": ["/srv/missing.log", "/srv/router.log"],
            }
        }
    )

    with pytest.raises(RuntimeError) as caught:
        LogCollector(cfg, executor).collect(local_dir=tmp_path, primary_log=None)

    assert "/srv/missing.log" in str(caught.value)
    assert "index.json" in str(caught.value)
    assert (tmp_path / "logs" / "router.log").read_text(encoding="utf-8") == "route ready\n"
    index = json.loads((tmp_path / "logs" / "index.json").read_text(encoding="utf-8"))
    assert index["collected"] == 1 and index["failed"] == 1
    assert [entry["source"] for entry in index["entries"]] == [
        "/srv/missing.log",
        "/srv/router.log",
    ]


def test_safe_names_prevent_traversal_and_disambiguate_duplicate_basenames(
    tmp_path: Path,
) -> None:
    executor = FakeExecutor(
        {
            "/prefill/component.log": "prefill",
            "/decode/component.log": "decode",
            "../../strange name.log": "safe",
        }
    )
    cfg = Config(
        {
            "evidence": {
                "log_paths": ["/decode/component.log", "../../strange name.log"],
            }
        }
    )

    summary = LogCollector(cfg, executor).collect(
        local_dir=tmp_path, primary_log="/prefill/component.log"
    )

    names = [Path(entry["local_path"]).name for entry in summary["entries"]]
    assert names == ["component.log", "component-2.log", "strange_name.log"]
    assert summary["collected"] == 3
    assert all(Path(entry["local_path"]).parent == tmp_path / "logs" for entry in summary["entries"])


def test_no_configured_logs_still_writes_an_empty_json_index(tmp_path: Path) -> None:
    executor = FakeExecutor({})
    summary = LogCollector(Config({}), executor).collect(local_dir=tmp_path, primary_log=None)
    assert summary == {"collected": 0, "failed": 0, "entries": []}
    assert json.loads((tmp_path / "logs" / "index.json").read_text(encoding="utf-8")) == summary
    assert executor.read_calls == []
