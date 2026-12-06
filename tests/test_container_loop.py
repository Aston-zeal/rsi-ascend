"""Coordinator integration: the whole measurement stack switches into the container."""

from pathlib import Path

import rsi_ascend.container as container_module
from rsi_ascend.agents.mock import MockBackend
from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult
from rsi_ascend.loop import Coordinator


class FakeExecutor:
    def __init__(self, kind="ssh", remote_root="/work/host"):
        self.kind = kind
        self.remote_root = remote_root
        self.commands = []

    def run(self, command, **kwargs):
        self.commands.append(command)
        return CommandResult(str(command), 0, "", "", 0.01)

    def execution_dir(self, path):
        return path


def test_coordinator_switches_measurements_into_the_configured_container(tmp_path, monkeypatch):
    host = FakeExecutor()
    container = FakeExecutor(remote_root="/tmp/rsi-ascend")
    monkeypatch.setattr(container_module, "make_executor", lambda cfg: container)
    cfg = Config({
        "session": {"name": "container-loop", "work_dir": str(tmp_path / "run"), "budget_minutes": 30},
        "model": {"path": "m"},
        "executor": {"kind": "ssh", "ssh": {"host": "ascend", "remote_work_dir": "/work/host"}},
        "container": {
            "enabled": True,
            "name": "rsi-test",
            "create_command": "create-container",
            "ready_command": "wait-ready",
            "ssh": {"port": 2222, "password_env": "RSI_CONTAINER_SSH_PASSWORD"},
            "work_dir": "/tmp/rsi-ascend",
        },
        "probe": {"kind": "mock"},
        "server": {"kind": "mock"},
        "bench": {"kind": "mock"},
        "profile": {"enabled": False},
        "objective": {"accuracy": {"enabled": True, "kind": "mock"}},
        "agent": {"backend": "mock"},
        "levers": {"source_patch": False, "kernel": False},
    })
    coordinator = Coordinator(cfg, backend=MockBackend([]), executor=host)
    state = coordinator.run()
    assert coordinator.executor is container
    assert state.host["container"]["name"] == "rsi-test"
    assert state.host["container"]["port"] == 2222
    assert host.commands == ["create-container", "wait-ready"]
    assert container.commands == ["true"]
    assert state.phase == "CLOSE"
