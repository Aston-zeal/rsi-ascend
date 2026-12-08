"""SSH execution roots, remote artifact reads, and SSH target validation."""

from pathlib import Path

import pytest

from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult, ExecError, SshExecutor, make_executor


def test_ssh_execution_dir_maps_local_session_paths(tmp_path):
    executor = SshExecutor("ascend", local_root=tmp_path, remote_root="/work/rsi-exec")
    local = tmp_path / "measurements" / "baseline"
    assert executor.execution_dir(str(local)) == "/work/rsi-exec/measurements/baseline"
    assert executor.execution_dir("measurements/baseline") == "/work/rsi-exec/measurements/baseline"
    assert executor.execution_dir("/var/log/vllm.log") == "/var/log/vllm.log"


def test_ssh_execution_requires_a_remote_root(tmp_path):
    executor = SshExecutor("ascend", local_root=tmp_path)
    with pytest.raises(ExecError, match="remote_work_dir"):
        executor.execution_dir(str(tmp_path / "out"))


def test_remote_text_is_read_through_the_executor():
    executor = SshExecutor("ascend", remote_root="/work")
    seen = []

    def fake_run(command, **kwargs):
        seen.append(command)
        return CommandResult("cat", 0, '{"output_throughput": 1234.0}', "", 0.1)

    executor.run = fake_run  # type: ignore[method-assign]
    assert executor.read_text("/work/result.json") == '{"output_throughput": 1234.0}'
    assert seen == [["cat", "/work/result.json"]]


def test_background_log_parent_uses_posix_path_on_windows():
    executor = SshExecutor("ascend", remote_root="/work")
    seen = []

    def fake_run(command, **kwargs):
        seen.append(command)
        return CommandResult("background", 0, "12345\n", "", 0.1)

    executor.run = fake_run  # type: ignore[method-assign]
    handle = executor.start_background("vllm serve m", log_path="/work/rsi/logs/server.log")
    assert handle["pid"] == 12345
    assert "mkdir -p /work/rsi/logs" in seen[0]
    assert "\\\\" not in seen[0]


def test_make_executor_passes_local_and_remote_roots(tmp_path):
    cfg = Config({
        "session": {"work_dir": str(tmp_path)},
        "model": {"path": "m"},
        "executor": {
            "kind": "ssh",
            "ssh": {"host": "ascend", "remote_work_dir": "/work/rsi"},
        },
    })
    executor = make_executor(cfg)
    assert isinstance(executor, SshExecutor)
    assert executor.remote_root == "/work/rsi"
    assert executor.local_root == tmp_path.resolve()


def ssh_cfg(tmp_path, **changes) -> Config:
    data = {
        "session": {"work_dir": str(tmp_path)},
        "model": {"path": "m"},
        "executor": {
            "kind": "ssh",
            "ssh": {"host": "ascend", "remote_work_dir": "/work/rsi"},
        },
        "profile": {"enabled": False},
        "levers": {"source_patch": False, "kernel": False},
    }
    for key, value in changes.items():
        node = data
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return Config(data)


def test_ssh_serving_only_config_is_valid(tmp_path):
    assert ssh_cfg(tmp_path).validate() == []


def test_config_defaults_are_not_shared_between_instances(tmp_path):
    first = Config({"session": {"work_dir": str(tmp_path)}, "model": {"path": "m"}})
    first.data["kg_tools"]["api_key_env"] = "changed-by-one-test"
    second = Config({"session": {"work_dir": str(tmp_path)}, "model": {"path": "m"}})
    assert second.get("kg_tools.api_key_env") == "ASCEND_KG_API_KEY"


def test_ssh_requires_remote_dir(tmp_path):
    cfg = ssh_cfg(tmp_path, **{"executor.ssh.remote_work_dir": None})
    assert any("remote_work_dir" in problem for problem in cfg.validate())


def test_ssh_supports_remote_profiling_and_analysis_local_source_work(tmp_path):
    from rsi_ascend.profiler import make_profiler
    from rsi_ascend.remote_profiler import RemoteTorchNpuProfiler

    cfg = ssh_cfg(
        tmp_path,
        **{
            "profile.enabled": True,
            "levers.source_patch": True,
            "levers.kernel": True,
            "framework.checkout": "/opt/vllm-ascend",
            "cannbot.kernel_backend": "agent",
        },
    )
    assert cfg.validate() == []
    assert isinstance(make_profiler(cfg, SshExecutor("ascend", remote_root="/work")), RemoteTorchNpuProfiler)


def test_ssh_rejects_remote_agent_analysis_for_full_cannbot(tmp_path):
    cfg = ssh_cfg(
        tmp_path,
        **{
            "levers.kernel": True,
            "framework.checkout": "/opt/vllm-ascend",
            "cannbot.kernel_backend": "triton-op-generator",
        },
    )
    assert any("analysis-local SSH" in problem for problem in cfg.validate())
