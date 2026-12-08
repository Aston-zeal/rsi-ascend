"""Password-only SSH source mirroring uses git archive, not interactive git clone."""

import io
import tarfile
from pathlib import Path

from rsi_ascend.config import Config
from rsi_ascend.remote_worktree import RemoteWorktreeManager


class ArchiveExecutor:
    kind = "ssh"
    password_env = "RSI_CONTAINER_SSH_PASSWORD"
    remote_root = "/work/rsi"
    host = "ascend"
    user = "root"
    port = 22
    key = None

    def __init__(self) -> None:
        self.commands = []

    def run_raw(self, command):
        self.commands.append(command)
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            payload = b"def layer(x):\n    return x\n"
            member = tarfile.TarInfo("vllm_ascend/ops/layer.py")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
        return 0, buffer.getvalue(), b"", 0.1


def test_password_ssh_mirror_uses_remote_archive_and_creates_local_git_checkout(tmp_path):
    executor = ArchiveExecutor()
    cfg = Config({
        "session": {"work_dir": str(tmp_path)},
        "model": {"path": "m"},
        "framework": {"checkout": "/opt/vllm-ascend"},
    })
    manager = RemoteWorktreeManager(cfg, executor, tmp_path)
    manager._sync_mirror("deadbeef")
    assert executor.commands == [["git", "-C", "/opt/vllm-ascend", "archive", "--format=tar", "deadbeef"]]
    assert (manager.mirror_path / "vllm_ascend/ops/layer.py").read_text(encoding="utf-8") == "def layer(x):\n    return x\n"
    assert (manager.mirror_path / ".git").exists()
    assert manager.local_config().get("framework.checkout") == str(manager.mirror_path)
