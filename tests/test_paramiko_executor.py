"""Isolated tests for password-only Paramiko SSH execution."""

from __future__ import annotations

import logging
import shlex
import sys
from dataclasses import dataclass
from typing import Any

import pytest

import rsi_ascend.paramiko_executor as paramiko_module
from rsi_ascend.executor import ExecError
from rsi_ascend.paramiko_executor import ParamikoExecutor

PASSWORD_ENV = "RSI_TEST_SSH_PASSWORD"
PASSWORD = "unit-test-password-not-real"


@dataclass
class Reply:
    stdout: bytes = b""
    stderr: bytes = b""
    returncode: int = 0
    hangs: bool = False


class FakeStdin:
    def __init__(self) -> None:
        self.writes: list[str] = []
        self.flush_count = 0

    def write(self, text: str) -> None:
        self.writes.append(text)

    def flush(self) -> None:
        self.flush_count += 1


class FakeStream:
    def __init__(self, channel: FakeChannel) -> None:
        self.channel = channel


class FakeChannel:
    def __init__(self, reply: Reply) -> None:
        self.reply = reply
        self.stdout = bytearray(reply.stdout)
        self.stderr = bytearray(reply.stderr)
        self.shutdown_write_count = 0
        self.closed = False

    def recv_ready(self) -> bool:
        return bool(self.stdout)

    def recv_stderr_ready(self) -> bool:
        return bool(self.stderr)

    def recv(self, size: int) -> bytes:
        chunk = bytes(self.stdout[:size])
        del self.stdout[:size]
        return chunk

    def recv_stderr(self, size: int) -> bytes:
        chunk = bytes(self.stderr[:size])
        del self.stderr[:size]
        return chunk

    def exit_status_ready(self) -> bool:
        return not self.reply.hangs

    def recv_exit_status(self) -> int:
        return self.reply.returncode

    def shutdown_write(self) -> None:
        self.shutdown_write_count += 1

    def close(self) -> None:
        self.closed = True


class FakeClient:
    def __init__(self, reply: Reply) -> None:
        self.reply = reply
        self.connect_kwargs: dict[str, Any] = {}
        self.load_system_host_keys_count = 0
        self.policies: list[Any] = []
        self.exec_commands: list[tuple[str, float | None]] = []
        self.channel = FakeChannel(reply)
        self.stdin = FakeStdin()
        self.closed = False

    def load_system_host_keys(self) -> None:
        self.load_system_host_keys_count += 1

    def set_missing_host_key_policy(self, policy: Any) -> None:
        self.policies.append(policy)

    def connect(self, **kwargs: Any) -> None:
        self.connect_kwargs = kwargs

    def exec_command(
        self, command: str, timeout: float | None = None
    ) -> tuple[FakeStdin, FakeStream, FakeStream]:
        self.exec_commands.append((command, timeout))
        return self.stdin, FakeStream(self.channel), FakeStream(self.channel)

    def close(self) -> None:
        self.closed = True


class FakeParamiko:
    def __init__(self, replies: tuple[Reply, ...]) -> None:
        self.replies = list(replies)
        self.clients: list[FakeClient] = []
        self.RejectPolicy = type("RejectPolicy", (), {})
        self.AutoAddPolicy = type("AutoAddPolicy", (), {})

    def SSHClient(self) -> FakeClient:
        reply = self.replies.pop(0) if self.replies else Reply()
        client = FakeClient(reply)
        self.clients.append(client)
        return client


@pytest.fixture(autouse=True)
def test_password(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PASSWORD_ENV, PASSWORD)


def install_paramiko(
    monkeypatch: pytest.MonkeyPatch, *replies: Reply
) -> FakeParamiko:
    fake = FakeParamiko(replies or (Reply(),))
    monkeypatch.setitem(sys.modules, "paramiko", fake)
    return fake


def make_executor(**kwargs: Any) -> ParamikoExecutor:
    return ParamikoExecutor(
        "ascend.test",
        user="tester",
        port=2222,
        connect_timeout_s=4.5,
        password_env=PASSWORD_ENV,
        **kwargs,
    )


def remote_script(client: FakeClient) -> str:
    return shlex.split(client.exec_commands[0][0])[2]


def test_password_is_required_only_at_connection_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_paramiko(monkeypatch)
    monkeypatch.delenv(PASSWORD_ENV)
    executor = make_executor()

    with pytest.raises(ExecError, match=PASSWORD_ENV):
        executor.run("true")
    assert fake.clients == []


def test_missing_paramiko_has_clear_install_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "paramiko", None)
    with pytest.raises(ExecError, match="pip install paramiko"):
        make_executor().run("true")


def test_password_is_read_from_named_environment_for_each_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_paramiko(monkeypatch, Reply(), Reply())
    executor = make_executor()

    monkeypatch.setenv(PASSWORD_ENV, "first-test-secret")
    executor.run("first")
    monkeypatch.setenv(PASSWORD_ENV, "second-test-secret")
    executor.run("second")

    assert [client.connect_kwargs["password"] for client in fake.clients] == [
        "first-test-secret",
        "second-test-secret",
    ]


def test_secure_host_keys_and_password_only_authentication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_paramiko(monkeypatch)
    make_executor(key="ignored-test-key.pem").run("true")
    client = fake.clients[0]

    assert client.load_system_host_keys_count == 1
    assert isinstance(client.policies[0], fake.RejectPolicy)
    assert client.connect_kwargs == {
        "hostname": "ascend.test",
        "port": 2222,
        "username": "tester",
        "password": PASSWORD,
        "timeout": 4.5,
        "allow_agent": False,
        "look_for_keys": False,
    }


def test_insecure_host_key_policy_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_paramiko(monkeypatch)
    make_executor(host_key_check=False).run("true")
    client = fake.clients[0]

    assert client.load_system_host_keys_count == 0
    assert isinstance(client.policies[0], fake.AutoAddPolicy)


def test_run_preserves_shell_rendering_and_nonzero_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_paramiko(
        monkeypatch, Reply(stdout=b"output", stderr=b"problem", returncode=7)
    )
    result = make_executor().run(
        ["printf", "%s", "a b"],
        cwd="/work/a b",
        env={"Z": "last", "A": "x'y"},
        timeout_s=12.0,
    )

    expected_script = (
        "cd '/work/a b' && A='x'\"'\"'y' Z=last printf %s 'a b'"
    )
    client = fake.clients[0]
    assert client.exec_commands == [
        ("bash -lc " + shlex.quote(expected_script), 12.0)
    ]
    assert result.command == "printf %s 'a b'"
    assert (result.returncode, result.stdout, result.stderr) == (
        7,
        "output",
        "problem",
    )
    assert result.duration_s >= 0
    assert client.channel.shutdown_write_count == 1
    assert client.channel.closed and client.closed


def test_password_never_enters_executor_command_result_or_logs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake = install_paramiko(monkeypatch, Reply(stdout=b"safe", stderr=b"safe"))
    executor = make_executor()
    with caplog.at_level(logging.DEBUG):
        result = executor.run("echo safe", env={"VISIBLE": "safe"})

    rendered = repr((vars(executor), result, caplog.text))
    assert PASSWORD not in rendered
    assert PASSWORD not in fake.clients[0].exec_commands[0][0]


def test_stderr_is_bounded_to_its_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    size = paramiko_module._STDERR_TAIL_BYTES
    stderr = b"0123456789abcdef" * (size // 16 + 1) + b"tail"
    fake = install_paramiko(monkeypatch, Reply(stderr=stderr))

    result = make_executor().run("noisy")
    assert result.stderr.encode("utf-8") == stderr[-size:]
    assert fake.clients[0].channel.closed


def test_background_start_parses_last_pid_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_paramiko(
        monkeypatch, Reply(stdout=b"startup noise\n4321\n")
    )
    handle = make_executor().start_background(
        ["python", "server.py", "--name", "a b"],
        cwd="/work dir",
        env={"TOKEN": "test"},
        log_path="/tmp/rsi server.log",
    )

    assert handle["pid"] == 4321
    assert handle["log_path"] == "/tmp/rsi server.log"
    assert handle["command"] == "python server.py --name 'a b'"
    nested_script = shlex.split(remote_script(fake.clients[0]))[2]
    assert nested_script.startswith("cd '/work dir' && mkdir -p ")
    assert "TOKEN=test setsid nohup python server.py --name 'a b'" in nested_script
    assert "> '/tmp/rsi server.log' 2>&1 < /dev/null & echo $!" in nested_script


def test_background_stop_targets_negative_process_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_paramiko(monkeypatch)
    make_executor().stop_background({"pid": 4321}, grace_s=2.9)

    script = remote_script(fake.clients[0])
    assert "kill -TERM -- -4321" in script
    assert "sleep 2" in script
    assert "kill -KILL -- -4321" in script


def test_http_get_uses_remote_curl_and_parses_multiline_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_paramiko(
        monkeypatch, Reply(stdout=b"hello\nworld\n201\n")
    )
    status, body = make_executor().http_get(
        "http://127.0.0.1:8000/health?x=a b", timeout_s=3.0
    )

    assert (status, body) == (201, "hello\nworld")
    script = remote_script(fake.clients[0])
    assert script.startswith("curl -sS -m 3 ")
    assert "'http://127.0.0.1:8000/health?x=a b'" in script


def test_read_text_uses_remote_cat_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_paramiko(
        monkeypatch, Reply(stdout="metrics\n✓\n".encode("utf-8"))
    )
    text = make_executor().read_text("/work/a b.txt", timeout_s=9.5)

    assert text == "metrics\n✓\n"
    assert remote_script(fake.clients[0]) == "cat '/work/a b.txt'"
    assert fake.clients[0].exec_commands[0][1] == 9.5


def test_read_text_failure_is_exec_error(monkeypatch: pytest.MonkeyPatch) -> None:
    install_paramiko(monkeypatch, Reply(stderr=b"denied", returncode=1))
    with pytest.raises(ExecError, match="could not read remote file"):
        make_executor().read_text("/work/missing")


def test_stdin_is_forwarded_and_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = install_paramiko(monkeypatch, Reply(stdout=b"applied"))
    patch = "diff --git a/a.py b/a.py\n+✓\n"
    result = make_executor().run_stdin(["git", "apply", "-"], patch)

    client = fake.clients[0]
    assert client.stdin.writes == [patch]
    assert client.stdin.flush_count == 1
    assert client.channel.shutdown_write_count == 1
    assert result.stdout == "applied"
    assert result.command == "git apply -"


def test_run_raw_never_decodes_binary_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = bytes(range(256)) + b"\x00\xffarchive"
    install_paramiko(
        monkeypatch, Reply(stdout=archive, stderr=b"warning", returncode=9)
    )

    returncode, stdout, stderr, duration_s = make_executor().run_raw(
        ["git", "archive", "HEAD"]
    )
    assert returncode == 9
    assert stdout == archive and isinstance(stdout, bytes)
    assert stderr == b"warning"
    assert duration_s >= 0


def test_timeout_closes_channel_and_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_paramiko(monkeypatch, Reply(hangs=True))
    with pytest.raises(ExecError, match="timed out"):
        make_executor().run("sleep forever", timeout_s=0.0)

    client = fake.clients[0]
    assert client.channel.closed
    assert client.closed
