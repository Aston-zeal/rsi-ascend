"""HTTP JSON and remote file writes used by warm-up and evidence collection."""

import base64
import json
from pathlib import PurePosixPath

import pytest

from rsi_ascend.executor import LocalExecutor, SshExecutor, CommandResult
from rsi_ascend.paramiko_executor import ParamikoExecutor


class FakeResponse:
    status = 200

    def __init__(self):
        self.seen = None

    def read(self):
        return b'{"choices":[{"message":{"content":"ok"}}]}'

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_local_http_post_json(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["body"] = request.data
        seen["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    status, body = LocalExecutor().http_post_json("http://localhost/v1/chat/completions", {"model": "m"}, timeout_s=3)
    assert status == 200 and json.loads(body)["choices"]
    assert json.loads(seen["body"]) == {"model": "m"}


def test_ssh_write_text_uses_stdin_not_argv(monkeypatch):
    executor = SshExecutor("ascend", remote_root="/work")
    seen = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        seen["input"] = kwargs["input"]
        return type("R", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr("subprocess.run", fake_run)
    executor.write_text("/work/payload.json", "hello 中文")
    assert base64.b64decode(seen["input"]) == "hello 中文".encode("utf-8")
    assert "hello 中文" not in " ".join(seen["argv"])


def test_ssh_http_post_uses_remote_temp_file_and_cleans_it():
    class FakeSsh(SshExecutor):
        def __init__(self):
            super().__init__("ascend", remote_root="/work")
            self.writes = {}
            self.commands = []

        def write_text(self, path, text, **kwargs):
            self.writes[path] = text

        def run(self, command, **kwargs):
            self.commands.append(command)
            if isinstance(command, list) and command and command[0] == "curl":
                return CommandResult("curl", 0, '{"ok":true}\n200', "", 0.1)
            return CommandResult("rm", 0, "", "", 0.01)

    executor = FakeSsh()
    status, body = executor.http_post_json("http://localhost/v1/chat/completions", {"model": "m"})
    assert status == 200 and json.loads(body)["ok"] is True
    assert list(executor.writes)
    assert json.loads(next(iter(executor.writes.values()))) == {"model": "m"}
    assert any(isinstance(command, list) and command[:3] == ["rm", "-f", "--"] for command in executor.commands)


def test_paramiko_write_text_uses_sftp_without_reading_password(monkeypatch):
    monkeypatch.delenv("RSI_CONTAINER_SSH_PASSWORD", raising=False)
    executor = ParamikoExecutor("container", password_env="RSI_CONTAINER_SSH_PASSWORD")
    directories = []
    content = {}

    class File:
        def __init__(self, path):
            self.path = path
        def write(self, text):
            content[self.path] = text
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    class Sftp:
        def mkdir(self, path):
            directories.append(path)
        def open(self, path, mode):
            return File(path)
        def close(self):
            pass

    class Client:
        def open_sftp(self):
            return Sftp()
        def close(self):
            pass

    monkeypatch.setattr(executor, "_connect", lambda: Client())
    executor.write_text("/work/deep/payload.json", "payload")
    assert content["/work/deep/payload.json"] == "payload"
    assert directories == ["/work", "/work/deep"]
