"""Every module of the package must import cleanly.

The offline session tests only exercise the mock backend, so a syntax error in
a real adapter would otherwise go unnoticed until it is used on a machine.
"""

import importlib
import pkgutil

import pytest

import rsi_ascend


def all_modules() -> list[str]:
    return sorted(
        module.name
        for module in pkgutil.walk_packages(rsi_ascend.__path__, "rsi_ascend.")
        if not module.name.endswith("__main__")
    )


def test_package_has_modules():
    assert len(all_modules()) >= 20


@pytest.mark.parametrize("name", all_modules())
def test_module_imports(name):
    assert importlib.import_module(name) is not None


def test_cli_backends_build_argv_without_running_anything():
    from rsi_ascend.agents.cli_backends import ClaudeCodeBackend, CodexBackend, DshBackend

    dsh = DshBackend(command=None, model="m", turn_timeout_s=60)
    argv = dsh.planner_argv("SYSTEM", "USER", __import__("pathlib").Path(__import__("tempfile").mkdtemp()))
    assert argv[1:4] == ["--profile", "headless", "--patch"] and argv[-3:] == ["--", "--", "USER"]
    env = dsh.planner_env(__import__("pathlib").Path("."))
    assert env["DSH_PERMISSION_MODE"] == "read-only" and env["DSH_TELEMETRY_MODE"] == "DISABLED"
    assert env["DSH_HOME"].endswith(".dsh-home")

    claude = ClaudeCodeBackend(command=None, model=None, turn_timeout_s=60)
    assert claude.planner_argv("S", "U", __import__("pathlib").Path("."))[-4:-2] == ["--output-format", "json"]
    assert claude.extract_reply('{"result": "hello", "is_error": false}') == "hello"

    codex = CodexBackend(command=None, model=None, turn_timeout_s=60)
    events = '{"type":"item.completed","item":{"type":"agent_message","text":"first"}}\n{"type":"item.completed","item":{"type":"agent_message","text":"last"}}'
    assert codex.extract_reply(events) == "last"


def test_real_backends_report_a_missing_executable():
    from rsi_ascend.agents.cli_backends import DshBackend

    backend = DshBackend(command="definitely-not-a-real-binary-xyz", model=None, turn_timeout_s=5)
    assert backend.check() and "not found" in backend.check()[0]
