"""Tests for ``rsi_ascend.server``: pytest, the standard library and a fake executor only."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult, ExecError, Executor
from rsi_ascend.measurement import ServerLaunchError
from rsi_ascend.server import (
    MockServerLauncher,
    ServerHandle,
    VllmServerLauncher,
    log_tail,
    make_server_launcher,
    render_serve_command,
)
from rsi_ascend.util import deep_merge, fingerprint

DEFAULT_PROFILER_CONFIG = '{"profiler":"torch","torch_profiler_dir":"./vllm_profile"}'

STACK: dict[str, Any] = {
    "serve_args": {
        "max-num-seqs": 64,
        "enable-prefix-caching": True,
        "disable-log-requests": False,
        "dtype": ["b", "a"],
        "gpu-memory-utilization": 0.9,
    },
    "additional_config": {"b": 1, "a": {"d": 4, "c": 3}},
    "env": {"VLLM_USE_V1": True, "CUSTOM": "x"},
}


class FakeExecutor(Executor):
    """Scripted stand-in: health answers come from a queue and starting a server only records the call."""

    kind = "fake"

    def __init__(
        self,
        *,
        statuses: Sequence[int] = (),
        start_error: Exception | None = None,
        on_start: Callable[[str], None] | None = None,
    ) -> None:
        self.statuses = list(statuses)  # popped one by one; the last one repeats
        self.start_error = start_error
        self.on_start = on_start
        self.started: list[dict[str, Any]] = []
        self.stopped: list[dict[str, Any]] = []
        self.http_calls: list[str] = []

    def run(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, timeout_s: float | None = None) -> CommandResult:
        raise AssertionError("launching a server must not run a foreground command")

    def start_background(self, command: list[str] | str, *, cwd: str | None = None, env: dict[str, str] | None = None, log_path: str) -> dict[str, Any]:
        if self.start_error is not None:
            raise self.start_error
        self.started.append({"command": command, "env": env, "log_path": log_path, "cwd": cwd})
        if self.on_start is not None:
            self.on_start(log_path)
        return {"pid": 4242, "log_path": log_path}

    def stop_background(self, handle: dict[str, Any], *, grace_s: float = 15.0) -> None:
        self.stopped.append(handle)

    def http_get(self, url: str, *, timeout_s: float = 5.0) -> tuple[int, str]:
        self.http_calls.append(url)
        if not self.statuses:
            return 0, ""
        return (self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]), ""


def make_cfg(**overrides: Any) -> Config:
    return Config(deep_merge({"session": {"work_dir": "work"}, "model": {"path": "Qwen/Qwen2.5-7B-Instruct"}, "warmup": {"enabled": False}}, overrides))


def value_after(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_fresh_launch_rejects_an_existing_health_endpoint(tmp_path: Path) -> None:
    executor = FakeExecutor(statuses=[200])
    cfg = make_cfg(server={"ready_log_marker": "PD service ready:"})
    launcher = VllmServerLauncher(cfg, executor, poll_interval_s=0)
    with pytest.raises(ServerLaunchError, match="already answers"):
        launcher.start(STACK, log_dir=str(tmp_path))
    assert executor.started == []


def test_fresh_launch_requires_its_own_ready_log(tmp_path: Path) -> None:
    executor = FakeExecutor(statuses=[0, 200], on_start=write_log("Another PD launcher holds the lock."))
    cfg = make_cfg(server={"ready_log_marker": "PD service ready:", "launch_timeout_s": 0})
    launcher = VllmServerLauncher(cfg, executor, poll_interval_s=0)
    with pytest.raises(ServerLaunchError, match="did not become healthy") as failure:
        launcher.start(STACK, log_dir=str(tmp_path))
    assert "Another PD launcher" in failure.value.log_tail
    assert len(executor.stopped) == 1


def write_log(text: str) -> Callable[[str], None]:
    """An ``on_start`` hook that writes ``text`` to the server log, as a real server would."""

    def write(log_path: str) -> None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(text, encoding="utf-8")

    return write


# --- render_serve_command --------------------------------------------------------------


def test_render_serve_command_values() -> None:
    argv, env = render_serve_command(make_cfg(), STACK)
    assert argv[:3] == ["vllm", "serve", "Qwen/Qwen2.5-7B-Instruct"]
    assert value_after(argv, "--max-num-seqs") == "64"  # numbers become text
    assert value_after(argv, "--gpu-memory-utilization") == "0.9"
    assert argv[argv.index("--enable-prefix-caching") + 1].startswith("--")  # True: a bare flag
    assert "--disable-log-requests" not in argv  # False: omitted
    index = argv.index("--dtype")
    assert argv[index + 1 : index + 3] == ["b", "a"]  # a list becomes several values
    assert (value_after(argv, "--host"), value_after(argv, "--port")) == ("127.0.0.1", "8000")
    assert value_after(argv, "--additional-config") == '{"a":{"c":3,"d":4},"b":1}'  # canonical JSON
    assert value_after(argv, "--profiler-config") == DEFAULT_PROFILER_CONFIG
    assert "--tensor-parallel-size" not in argv
    assert env == {"VLLM_USE_V1": "1", "CUSTOM": "x"}


def test_render_serve_command_omits_none_and_empty_lists() -> None:
    argv, _ = render_serve_command(make_cfg(), {"serve_args": {"a": None, "b": [], "c": 0, "d": ""}})
    assert "--a" not in argv and "--b" not in argv
    assert (value_after(argv, "--c"), value_after(argv, "--d")) == ("0", "")


def test_render_serve_command_visible_devices() -> None:
    argv, env = render_serve_command(make_cfg(hardware={"visible_devices": "4,5"}), STACK)
    assert "--visible-devices" not in argv
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == "4,5"
    assert "ASCEND_RT_VISIBLE_DEVICES" not in render_serve_command(make_cfg(), STACK)[1]
    (argv, env) = render_serve_command(make_cfg(hardware={"visible_devices": 2}), {"env": {"ASCEND_RT_VISIBLE_DEVICES": "7"}})
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == "2"  # the target file wins over the stack


def test_render_serve_command_tensor_parallel_size() -> None:
    single = render_serve_command(make_cfg(model={"tensor_parallel": 1}), STACK)[0]
    assert "--tensor-parallel-size" not in single
    double = render_serve_command(make_cfg(model={"tensor_parallel": 2}), STACK)[0]
    assert value_after(double, "--tensor-parallel-size") == "2"
    explicit = render_serve_command(make_cfg(model={"tensor_parallel": 2}), {"serve_args": {"tensor_parallel_size": 4}})
    assert explicit[0].count("--tensor-parallel-size") == 1 and value_after(explicit[0], "--tensor-parallel-size") == "4"


def test_render_serve_command_profiler_config() -> None:
    disabled = render_serve_command(make_cfg(profile={"enabled": False}), STACK)[0]
    assert "--profiler-config" not in disabled
    own = {"serve_args": {"profiler-config": '{"profiler":"none"}'}}
    argv = render_serve_command(make_cfg(), own)[0]
    assert argv.count("--profiler-config") == 1 and value_after(argv, "--profiler-config") == '{"profiler":"none"}'
    custom = render_serve_command(make_cfg(server={"profiler_config": '{"profiler":"torch"}'}), {})[0]
    assert value_after(custom, "--profiler-config") == '{"profiler":"torch"}'


def test_render_serve_command_prefix_and_endpoints() -> None:
    cfg = make_cfg(server={"command": "python -m vllm.entrypoints.openai.api_server", "host": "0.0.0.0", "port": 9000})
    argv, _ = render_serve_command(cfg, {})
    assert argv[:4] == ["python", "-m", "vllm.entrypoints.openai.api_server", "Qwen/Qwen2.5-7B-Instruct"]
    assert (value_after(argv, "--host"), value_after(argv, "--port")) == ("0.0.0.0", "9000")
    assert value_after(argv, "--additional-config") == "{}"  # always present, even when empty


# --- MockServerLauncher ----------------------------------------------------------------


def test_mock_launcher_hands_out_a_handle_without_launching() -> None:
    executor = FakeExecutor()
    launcher = MockServerLauncher(make_cfg(server={"port": 8123}))
    stack = {"serve_args": {"max-num-seqs": 32}}

    handle = launcher.start(stack, log_dir="logs")

    assert isinstance(handle, ServerHandle)
    assert handle.fingerprint == fingerprint(stack)
    assert (handle.url_base, handle.port, handle.log_path, handle.handle, handle.launcher) == (
        "http://127.0.0.1:8123", 8123, "", {}, launcher,
    )
    assert executor.started == [] and executor.http_calls == []
    handle.stop()
    handle.stop()  # repeating is harmless
    launcher.stop_all()


def test_mock_launcher_crash_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RSI_MOCK_SERVER_CRASH_FPS", f"{fingerprint({'x': 1})}, ffffffffffffffff")
    launcher = MockServerLauncher(make_cfg())
    with pytest.raises(ServerLaunchError, match="^mock server crash$"):
        launcher.start({"x": 1}, log_dir="logs")
    assert launcher.start({"x": 2}, log_dir="logs").fingerprint == fingerprint({"x": 2})


# --- VllmServerLauncher ----------------------------------------------------------------


def test_vllm_launcher_waits_for_health(tmp_path: Path) -> None:
    executor = FakeExecutor(statuses=[0, 503, 200])
    launcher = VllmServerLauncher(make_cfg(server={"port": 9000, "health_path": "/health"}), executor, poll_interval_s=0)
    log_dir = str(tmp_path / "logs")

    handle = launcher.start(STACK, log_dir=log_dir)

    assert executor.http_calls == ["http://127.0.0.1:9000/health"] * 3
    assert (handle.fingerprint, handle.url_base, handle.port) == (fingerprint(STACK), "http://127.0.0.1:9000", 9000)
    assert handle.log_path == f"{log_dir}/server-{fingerprint(STACK)}.log"
    assert handle.handle == {"pid": 4242, "log_path": handle.log_path} and handle.launcher is launcher
    (started,) = executor.started
    assert started["command"] == render_serve_command(make_cfg(server={"port": 9000}), STACK)[0]
    assert started["env"] == render_serve_command(make_cfg(server={"port": 9000}), STACK)[1]
    assert started["log_path"] == handle.log_path


def test_vllm_launcher_stop_all_stops_every_running_server(tmp_path: Path) -> None:
    launcher = VllmServerLauncher(make_cfg(), FakeExecutor(statuses=[200]), poll_interval_s=0)
    first = launcher.start({"a": 1}, log_dir=str(tmp_path))
    second = launcher.start({"a": 2}, log_dir=str(tmp_path))
    assert first.fingerprint != second.fingerprint

    first.stop()
    first.stop()  # no longer running: nothing happens
    launcher.stop_all()
    launcher.stop_all()

    assert launcher._running == []
    assert [(call["log_path"]) for call in launcher.executor.stopped] == [first.log_path, second.log_path]


def test_vllm_launcher_timeout_is_a_server_launch_error_with_log_tail(tmp_path: Path) -> None:
    log_text = "INFO: boot\n" * 300 + "ERROR: NPU busy\n"
    executor = FakeExecutor(statuses=[503], on_start=write_log(log_text))
    launcher = VllmServerLauncher(make_cfg(server={"launch_timeout_s": 0}), executor, poll_interval_s=0)

    with pytest.raises(ServerLaunchError) as caught:
        launcher.start(STACK, log_dir=str(tmp_path / "logs"))

    assert str(caught.value) == "server did not become healthy within 0 s"
    assert caught.value.log_tail == log_text[-2000:]
    assert caught.value.log_tail.endswith("ERROR: NPU busy\n")
    assert len(executor.http_calls) == 1  # a zero timeout means one health check, no sleeping
    assert [call["log_path"] for call in executor.stopped] == [executor.started[0]["log_path"]]  # the server is cleaned up
    launcher.stop_all()
    assert len(executor.stopped) == 1


def test_vllm_launcher_unreadable_log_gives_an_empty_tail(tmp_path: Path) -> None:
    executor = FakeExecutor(statuses=[0])  # nothing writes the log file
    launcher = VllmServerLauncher(make_cfg(server={"launch_timeout_s": 0}), executor, poll_interval_s=0)
    with pytest.raises(ServerLaunchError) as caught:
        launcher.start(STACK, log_dir=str(tmp_path / "missing"))
    assert caught.value.log_tail == ""
    assert log_tail(str(tmp_path / "missing" / "none.log")) == ""


def test_vllm_launcher_start_failure_is_a_server_launch_error(tmp_path: Path) -> None:
    executor = FakeExecutor(start_error=ExecError("could not run `vllm serve`: No such file or directory"))
    launcher = VllmServerLauncher(make_cfg(), executor, poll_interval_s=0)
    with pytest.raises(ServerLaunchError, match="could not start the server") as caught:
        launcher.start(STACK, log_dir=str(tmp_path))
    assert caught.value.log_tail == ""
    assert executor.http_calls == [] and executor.stopped == []


def test_vllm_launcher_failing_health_check_is_a_server_launch_error(tmp_path: Path) -> None:
    class UnreachableExecutor(FakeExecutor):
        def http_get(self, url: str, *, timeout_s: float = 5.0) -> tuple[int, str]:
            raise ExecError("ssh: connect to host failed")

    executor = UnreachableExecutor()
    launcher = VllmServerLauncher(make_cfg(server={"launch_timeout_s": 0}), executor, poll_interval_s=0)
    with pytest.raises(ServerLaunchError, match="could not check the server health"):
        launcher.start(STACK, log_dir=str(tmp_path))
    assert len(executor.stopped) == 1


# --- make_server_launcher --------------------------------------------------------------


def test_make_server_launcher_selects_by_kind() -> None:
    executor = FakeExecutor()
    assert isinstance(make_server_launcher(make_cfg(server={"kind": "vllm"}), executor), VllmServerLauncher)
    assert isinstance(make_server_launcher(make_cfg(server={"kind": "mock"}), executor), MockServerLauncher)
    assert isinstance(make_server_launcher(make_cfg(), executor), VllmServerLauncher)  # the default kind
    with pytest.raises(ValueError):
        make_server_launcher(Config({"server": {"kind": "sglang"}}), executor)


# --- the coordinator driving the mock adapters -------------------------------------------


def test_measurer_drives_the_mock_adapters(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from rsi_ascend.accuracy import MockAccuracyRunner
    from rsi_ascend.bench import MockBenchRunner
    from rsi_ascend.measurement import Measurer

    monkeypatch.delenv("RSI_MOCK_SERVER_CRASH_FPS", raising=False)
    monkeypatch.delenv("RSI_MOCK_ACCURACY", raising=False)
    monkeypatch.delenv("RSI_MOCK_ACCURACY_DROP_FPS", raising=False)
    cfg = make_cfg(measurement={"warmup_rounds": 1, "repeats": 2}, objective={"accuracy": {"enabled": True}})
    launcher = MockServerLauncher(cfg)
    measurer = Measurer(cfg, FakeExecutor(), bench=MockBenchRunner(cfg), accuracy=MockAccuracyRunner(cfg), launcher=launcher)
    stack = {"serve_args": {"max-num-seqs": 8}}

    record = measurer.measure(stack, "base", needs_accuracy=True, out_dir=str(tmp_path))

    assert record.error is None
    assert len(record.rounds) == 2 and record.median["output_tps"] == MockBenchRunner(cfg).run_round("base-r1", stack_fingerprint=record.stack_fingerprint, out_dir="o").output_tps
    assert record.accuracy == 0.80 and record.slo_ok is None
    assert launcher._running == []  # the coordinator's finally block stopped the handle

    monkeypatch.setenv("RSI_MOCK_SERVER_CRASH_FPS", record.stack_fingerprint)
    failed = measurer.measure(stack, "crash", needs_accuracy=False, out_dir=str(tmp_path))
    assert failed.error == "launch failed: mock server crash" and failed.rounds == []
