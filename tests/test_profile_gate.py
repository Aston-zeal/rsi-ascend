"""Profiling must both write back kernel heads and archive component logs."""

from pathlib import Path

from rsi_ascend.agents.mock import MockBackend
from rsi_ascend.config import Config
from rsi_ascend.loop import Coordinator


class Handle:
    url_base = "http://127.0.0.1:8000"
    details = {}

    def __init__(self, log_path: Path):
        self.log_path = str(log_path)
        self.stopped = False

    def stop(self):
        self.stopped = True


class Launcher:
    def __init__(self, handle):
        self.handle = handle

    def start(self, stack_config, *, log_dir):
        return self.handle


class Profiler:
    def capture(self, *, url_base, out_dir, workload_command):
        return {
            "source": "mock",
            "heads": [{"name": "attention", "pct": 45.0, "priority": 10.4}],
            "top_kernels": [{"name": "attention", "pct": 45.0}],
        }


def test_profile_writes_state_and_log_index(tmp_path):
    cfg = Config({
        "session": {"work_dir": str(tmp_path)},
        "model": {"path": "m"},
        "profile": {"enabled": True},
        "agent": {"backend": "mock"},
    })
    handle = Handle(tmp_path / "server.log")
    coordinator = Coordinator(cfg, backend=MockBackend([]), components={"launcher": Launcher(handle), "profiler": Profiler()})
    coordinator._components()
    coordinator._profile()
    assert coordinator.state.profile["heads"][0]["name"] == "attention"
    assert handle.stopped
    assert (tmp_path / "measurements/profile/logs/index.json").is_file()
