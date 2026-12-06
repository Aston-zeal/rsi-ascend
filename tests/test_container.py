"""Container lifecycle tests using only fake host and container executors."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import rsi_ascend.container as container_module
from rsi_ascend.config import Config, ConfigError
from rsi_ascend.container import ContainerInfo, ContainerManager
from rsi_ascend.executor import CommandResult, ExecError, Executor


@dataclass(frozen=True)
class Call:
    command: str | list[str]
    cwd: str | None
    env: dict[str, str] | None
    timeout_s: float | None


class FakeExecutor(Executor):
    def __init__(self, responses: dict[str, CommandResult | ExecError] | None = None) -> None:
        self.responses = responses or {}
        self.calls: list[Call] = []

    @property
    def commands(self) -> list[str | list[str]]:
        return [call.command for call in self.calls]

    def run(
        self,
        command: str | list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> CommandResult:
        self.calls.append(Call(command, cwd, env, timeout_s))
        rendered = command if isinstance(command, str) else " ".join(command)
        response = self.responses.get(rendered)
        if isinstance(response, ExecError):
            raise response
        if response is not None:
            return response
        return CommandResult(rendered, 0, "", "", 0.01)


class FakeExecutorFactory:
    def __init__(self, executor: Executor) -> None:
        self.executor = executor
        self.configs: list[Config] = []

    def __call__(self, cfg: Config) -> Executor:
        self.configs.append(cfg)
        return self.executor


def command_result(command: str, returncode: int = 0, stderr: str = "") -> CommandResult:
    return CommandResult(command, returncode, "", stderr, 0.01)


def enabled_settings() -> dict[str, Any]:
    return {
        "enabled": True,
        "name": "rsi-test",
        "create_command": "create-configured-container",
        "ready_command": "wait-configured-ready",
        "start_timeout_s": 12.5,
        "ssh": {"port": 2222},
    }


def make_config(tmp_path: Path, container: dict[str, Any] | None = None) -> Config:
    data: dict[str, Any] = {
        "session": {"name": "container-test", "work_dir": str(tmp_path)},
        "model": {"path": "/models/preserved"},
        "agent": {"backend": "mock", "model": "preserved-agent-model"},
        "executor": {
            "kind": "ssh",
            "ssh": {
                "host": "ascend.example",
                "user": "host-user",
                "port": 22,
                "key": "/host/private-key",
                "remote_work_dir": "/host/work",
            },
        },
    }
    if container is not None:
        data["container"] = container
    return Config(data, source=tmp_path / "target.json")


def set_path(data: dict[str, Any], path: str, value: Any) -> None:
    node = data
    parts = path.split(".")
    for part in parts[:-1]:
        child = node.setdefault(part, {})
        assert isinstance(child, dict)
        node = child
    node[parts[-1]] = value


def test_disabled_passthrough_has_no_side_effects(tmp_path: Path) -> None:
    host = FakeExecutor()
    factory = FakeExecutorFactory(FakeExecutor())
    manager = ContainerManager(make_config(tmp_path), host, executor_factory=factory)

    assert not manager.enabled
    executor, info = manager.start()
    assert executor is host
    assert info is None
    assert host.calls == []
    assert factory.configs == []
    with pytest.raises(ExecError, match="container info"):
        _ = manager.info
    manager.stop()
    assert host.calls == []


def test_create_then_ready_with_configured_timeout(tmp_path: Path) -> None:
    host = FakeExecutor()
    container_executor = FakeExecutor()
    factory = FakeExecutorFactory(container_executor)
    manager = ContainerManager(make_config(tmp_path, enabled_settings()), host, executor_factory=factory)

    executor, info = manager.start()

    assert executor is container_executor
    assert host.commands == ["create-configured-container", "wait-configured-ready"]
    assert [call.timeout_s for call in host.calls] == [12.5, 12.5]
    assert container_executor.commands == ["true"]
    assert container_executor.calls[0].timeout_s == 12.5
    assert info == ContainerInfo("rsi-test", "ascend.example", 2222, "root", "/tmp/rsi-ascend")
    assert manager.info is info


def test_reuse_skips_create_but_still_checks_readiness(tmp_path: Path) -> None:
    settings = enabled_settings()
    settings["exists_command"] = "configured-exists"
    host = FakeExecutor({"configured-exists": command_result("configured-exists")})
    factory = FakeExecutorFactory(FakeExecutor())

    _, info = ContainerManager(make_config(tmp_path, settings), host, executor_factory=factory).start()

    assert info is not None
    assert host.commands == ["configured-exists", "wait-configured-ready"]
    assert "create-configured-container" not in host.commands


def test_missing_container_runs_create_after_existence_check(tmp_path: Path) -> None:
    settings = enabled_settings()
    settings["exists_command"] = "configured-exists"
    host = FakeExecutor({"configured-exists": command_result("configured-exists", returncode=1)})

    ContainerManager(make_config(tmp_path, settings), host, executor_factory=FakeExecutorFactory(FakeExecutor())).start()

    assert host.commands == ["configured-exists", "create-configured-container", "wait-configured-ready"]


def test_reuse_false_skips_existence_check_and_creates(tmp_path: Path) -> None:
    settings = enabled_settings()
    settings["exists_command"] = "configured-exists"
    settings["reuse"] = False
    host = FakeExecutor()

    ContainerManager(make_config(tmp_path, settings), host, executor_factory=FakeExecutorFactory(FakeExecutor())).start()

    assert host.commands == ["create-configured-container", "wait-configured-ready"]


def test_container_config_mapping_preserves_unrelated_settings(tmp_path: Path) -> None:
    settings = enabled_settings()
    set_path(settings, "ssh.host", "container.example")
    set_path(settings, "ssh.port", 2022)
    set_path(settings, "ssh.user", "container-user")
    set_path(settings, "ssh.password_env", "MY_CONTAINER_PASSWORD")
    set_path(settings, "ssh.host_key_check", True)
    settings["work_dir"] = "/work/inside-container"
    cfg = make_config(tmp_path, settings)
    original = copy.deepcopy(cfg.data)
    factory = FakeExecutorFactory(FakeExecutor())

    _, info = ContainerManager(cfg, FakeExecutor(), executor_factory=factory).start()

    mapped = factory.configs[0]
    assert mapped is not cfg
    assert mapped.source == cfg.source
    assert mapped.get("model.path") == "/models/preserved"
    assert mapped.get("session.name") == "container-test"
    assert mapped.get("agent.model") == "preserved-agent-model"
    assert mapped.get("executor.kind") == "ssh"
    assert mapped.section("executor")["ssh"] == {
        "host": "container.example",
        "port": 2022,
        "user": "container-user",
        "password_env": "MY_CONTAINER_PASSWORD",
        "host_key_check": True,
        "remote_work_dir": "/work/inside-container",
        "key": None,
    }
    assert cfg.data == original
    assert info == ContainerInfo("rsi-test", "container.example", 2022, "container-user", "/work/inside-container")


def test_default_executor_factory_is_make_executor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    container_executor = FakeExecutor()
    configs: list[Config] = []

    def fake_make_executor(cfg: Config) -> Executor:
        configs.append(cfg)
        return container_executor

    monkeypatch.setattr(container_module, "make_executor", fake_make_executor)
    executor, info = ContainerManager(make_config(tmp_path, enabled_settings()), FakeExecutor()).start()

    assert executor is container_executor
    assert info is not None
    assert len(configs) == 1
    assert container_executor.commands == ["true"]


@pytest.mark.parametrize(
    ("path", "match"),
    [
        ("create_command", "container.create_command"),
        ("ssh.port", "container.ssh.port"),
        ("ssh.password_env", "container.ssh.password_env"),
    ],
)
def test_missing_prerequisites_fail_before_any_command(tmp_path: Path, path: str, match: str) -> None:
    settings = enabled_settings()
    settings["exists_command"] = "must-not-run"
    set_path(settings, path, None)
    host = FakeExecutor()
    factory = FakeExecutorFactory(FakeExecutor())
    manager = ContainerManager(make_config(tmp_path, settings), host, executor_factory=factory)

    with pytest.raises(ConfigError, match=match):
        manager.start()
    assert host.calls == []
    assert factory.configs == []


@pytest.mark.parametrize("password_env", ["lowercase", "NOT-A-NAME"])
def test_password_env_must_be_a_name_not_a_value(tmp_path: Path, password_env: str) -> None:
    settings = enabled_settings()
    set_path(settings, "ssh.password_env", password_env)
    host = FakeExecutor()

    with pytest.raises(ConfigError, match="uppercase environment-variable name"):
        ContainerManager(make_config(tmp_path, settings), host, executor_factory=FakeExecutorFactory(FakeExecutor())).start()
    assert host.calls == []


def test_create_failure_raises_exec_error_with_bounded_stderr(tmp_path: Path) -> None:
    host = FakeExecutor(
        {"create-configured-container": command_result("create-configured-container", 17, "BEGIN-" + "x" * 2500 + "-END")}
    )
    factory = FakeExecutorFactory(FakeExecutor())

    with pytest.raises(ExecError, match="container create command") as caught:
        ContainerManager(make_config(tmp_path, enabled_settings()), host, executor_factory=factory).start()

    message = str(caught.value)
    assert "status 17" in message
    assert "-END" in message
    assert "BEGIN-" not in message
    assert len(message) < 2200
    assert host.commands == ["create-configured-container"]
    assert factory.configs == []


def test_ready_failure_prevents_container_executor_creation(tmp_path: Path) -> None:
    host = FakeExecutor({"wait-configured-ready": command_result("wait-configured-ready", 9, "readiness failed")})
    factory = FakeExecutorFactory(FakeExecutor())

    with pytest.raises(ExecError, match="container ready command") as caught:
        ContainerManager(make_config(tmp_path, enabled_settings()), host, executor_factory=factory).start()

    assert "readiness failed" in str(caught.value)
    assert host.commands == ["create-configured-container", "wait-configured-ready"]
    assert factory.configs == []


def test_connectivity_failure_is_an_exec_error(tmp_path: Path) -> None:
    container_executor = FakeExecutor({"true": command_result("true", 1, "ssh unavailable")})
    factory = FakeExecutorFactory(container_executor)
    manager = ContainerManager(make_config(tmp_path, enabled_settings()), FakeExecutor(), executor_factory=factory)

    with pytest.raises(ExecError, match="container SSH connectivity check") as caught:
        manager.start()

    assert "ssh unavailable" in str(caught.value)
    assert container_executor.commands == ["true"]
    with pytest.raises(ExecError, match="container info"):
        _ = manager.info


def test_auto_remove_runs_only_configured_cleanup(tmp_path: Path) -> None:
    settings = enabled_settings()
    settings["auto_remove"] = True
    settings["cleanup_command"] = "configured-cleanup"
    host = FakeExecutor()
    manager = ContainerManager(make_config(tmp_path, settings), host, executor_factory=FakeExecutorFactory(FakeExecutor()))
    manager.start()

    manager.stop()

    assert host.commands == ["create-configured-container", "wait-configured-ready", "configured-cleanup"]
    assert host.calls[-1].timeout_s == 12.5


def test_default_stop_keeps_container_even_with_cleanup_configured(tmp_path: Path) -> None:
    settings = enabled_settings()
    settings["cleanup_command"] = "configured-cleanup"
    host = FakeExecutor()
    manager = ContainerManager(make_config(tmp_path, settings), host, executor_factory=FakeExecutorFactory(FakeExecutor()))
    manager.start()

    manager.stop()

    assert host.commands == ["create-configured-container", "wait-configured-ready"]
    assert all("cleanup" not in str(call.command) for call in host.calls)


def test_password_value_is_never_read_copied_or_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    password_name = "RSI_CONTAINER_SSH_PASSWORD"
    secret = "never-read-this-container-password"
    monkeypatch.setenv(password_name, secret)
    real_getenv = os.getenv

    def guarded_getenv(key: str, default: str | None = None) -> str | None:
        if key == password_name:
            raise AssertionError("ContainerManager attempted to read the SSH password")
        return real_getenv(key, default)

    monkeypatch.setattr(os, "getenv", guarded_getenv)
    settings = enabled_settings()
    settings["auto_remove"] = True
    settings["cleanup_command"] = "configured-cleanup"
    host = FakeExecutor()
    container_executor = FakeExecutor()
    factory = FakeExecutorFactory(container_executor)

    _, info = ContainerManager(make_config(tmp_path, settings), host, executor_factory=factory).start()

    assert info is not None
    assert factory.configs[0].get("executor.ssh.password_env") == password_name
    observable = repr(host.calls) + repr(container_executor.calls) + repr(factory.configs[0].data) + caplog.text
    assert secret not in observable
