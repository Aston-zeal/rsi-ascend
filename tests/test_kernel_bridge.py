"""Offline tests for CANNBot, msAgent and kg-tools integration at the kernel layer."""

import subprocess
from pathlib import Path

import pytest

from rsi_ascend.agents.base import TaskResult
from rsi_ascend.cannbot_triton_bridge import CannbotTritonBridge
from rsi_ascend.config import Config
from rsi_ascend.kernel_bridge import (
    AgentKernelBridge,
    CannbotOrchestratorBridge,
    KernelTask,
    MockKernelBridge,
    collect_operator_skills,
    link_operator_skills,
    make_kernel_bridge,
    preserve_kernel_artifacts,
)
from rsi_ascend.state import SessionState
from rsi_ascend.worktree import create_worktree, patch_paths, patch_problems, remove_worktree, worktree_diff


def make_cfg(tmp_path: Path, **override) -> Config:
    data: dict = {
        "session": {"work_dir": str(tmp_path / "run"), "budget_minutes": 60},
        "model": {"path": "Qwen/Qwen3-8B"},
        "cannbot": {"kernel_backend": "triton-op-generator"},
    }
    for key, value in override.items():
        node = data
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return Config(data)


def write_skill(root: Path, relative: str, name: str) -> Path:
    directory = root / relative / name
    (directory / "scripts").mkdir(parents=True)
    (directory / "SKILL.md").write_text(f"---\nname: {name}\n---\n", encoding="utf-8")
    (directory / "scripts" / "helper.sh").write_text("# helper\n", encoding="utf-8")
    return directory


def test_collect_and_link_msagent_cannbot_and_optional_kg(tmp_path: Path):
    cannbot = tmp_path / "cannbot-skills"
    msagent = tmp_path / "msagent"
    kg = tmp_path / "kg-tools"
    write_skill(cannbot, "ops", "triton-latency-optimizer")
    write_skill(msagent, "skills/operator", "ops-performance-tuning")
    write_skill(kg, "skills", "ascend-kg")
    cfg = make_cfg(
        tmp_path,
        **{
            "cannbot.skills_root": str(cannbot),
            "msagent.skills_root": str(msagent),
            "kg_tools.root": str(kg),
            "kg_tools.enabled": False,
        },
    )
    assert set(collect_operator_skills(cfg)) == {"triton-latency-optimizer", "ops-performance-tuning"}
    workspace = tmp_path / "worktree"
    linked = link_operator_skills(cfg, workspace)
    assert linked == ["ops-performance-tuning", "triton-latency-optimizer"]
    assert (workspace / ".agents/skills/ops-performance-tuning/SKILL.md").is_file()
    # The whole skill directory remains available, including its helper scripts.
    assert (workspace / ".claude/skills/ops-performance-tuning/scripts/helper.sh").is_file()
    assert (workspace / ".dsh/skills/ops-performance-tuning/SKILL.md").is_file()
    assert not (workspace / ".agents/skills/ascend-kg").exists()

    cfg.data["kg_tools"]["enabled"] = True
    assert "ascend-kg" in collect_operator_skills(cfg)
    link_operator_skills(cfg, workspace)
    assert (workspace / ".agents/skills/ascend-kg/references").is_dir() or (workspace / ".agents/skills/ascend-kg/SKILL.md").is_file()


class RecordingBackend:
    def __init__(self) -> None:
        self.instructions = ""
        self.prompt = ""

    def run_task(self, *, workspace: str, instructions: str, task_prompt: str, timeout_s: float) -> TaskResult:
        self.instructions = instructions
        self.prompt = task_prompt
        root = Path(workspace)
        (root / "vllm_ascend/ops/triton").mkdir(parents=True, exist_ok=True)
        (root / "vllm_ascend/ops/triton/example.py").write_text("# optimized\n", encoding="utf-8")
        return TaskResult(ok=True, files=["vllm_ascend/ops/triton/example.py"], done={"status": "done"})


def test_agent_kernel_prompt_uses_msagent_and_restricts_kg(tmp_path: Path, monkeypatch):
    kg = tmp_path / "kg-tools"
    write_skill(kg, "skills", "ascend-kg")
    secret = "not-for-logs"
    monkeypatch.setenv("MY_KG_KEY", secret)
    cfg = make_cfg(
        tmp_path,
        **{"kg_tools.enabled": True, "kg_tools.root": str(kg), "kg_tools.api_key_env": "MY_KG_KEY"},
    )
    backend = RecordingBackend()
    bridge = AgentKernelBridge(backend, cfg)
    task = KernelTask("aclnnFlashAttentionScore", "triton-op-generator", "45%", "decode", [], "Ascend910B4")
    result = bridge.run(task, workspace=tmp_path / "kernel", worktree=tmp_path / "wt", timeout_s=10)
    assert result.ok
    assert "ops-performance-tuning" in backend.instructions
    assert "one attributable mechanism" in backend.instructions.lower()
    assert "read-only" in backend.prompt and "/search" in backend.prompt and "/source" in backend.prompt
    assert "MY_KG_KEY" in backend.prompt
    assert "check_update" in backend.instructions or "update checker" in backend.instructions
    assert secret not in backend.instructions + backend.prompt


def test_config_validation_for_operator_integrations(tmp_path: Path):
    cfg = make_cfg(tmp_path, **{"cannbot.kernel_backend": "ops-perf-optimize"})
    assert any("cannbot.root" in p for p in cfg.validate())
    cfg.data["cannbot"]["root"] = str(tmp_path / "cannbot")
    assert not any("cannbot.root" in p for p in cfg.validate())

    cfg.data["kg_tools"]["enabled"] = True
    assert any("kg_tools.root" in p for p in cfg.validate())
    cfg.data["kg_tools"]["root"] = str(tmp_path / "kg-tools")
    assert not any("kg_tools.root" in p for p in cfg.validate())
    cfg.data["kg_tools"]["api_key_env"] = "not-valid-env"
    assert any("api_key_env" in p for p in cfg.validate())


def test_kernel_bridge_factory(tmp_path: Path):
    assert isinstance(make_kernel_bridge(make_cfg(tmp_path, **{"cannbot.kernel_backend": "mock"}), None, None), MockKernelBridge)
    assert isinstance(
        make_kernel_bridge(
            make_cfg(tmp_path, **{"cannbot.kernel_backend": "ops-perf-optimize", "cannbot.root": str(tmp_path / "cannbot")}),
            None,
            object(),
        ),
        CannbotOrchestratorBridge,
    )
    assert isinstance(make_kernel_bridge(make_cfg(tmp_path, **{"cannbot.kernel_backend": "agent"}), object(), object()), AgentKernelBridge)
    assert isinstance(make_kernel_bridge(make_cfg(tmp_path), object(), object()), CannbotTritonBridge)


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=rsi", "-c", "user.email=rsi@example.invalid", *args],
        check=True,
        capture_output=True,
    )


def test_worktree_excludes_skills_and_preserves_tuning_artifacts(tmp_path: Path):
    repo = tmp_path / "vllm-ascend"
    (repo / "vllm_ascend/ops/triton").mkdir(parents=True)
    (repo / "vllm_ascend/ops/triton/example.py").write_text("# baseline\n", encoding="utf-8")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    cfg = make_cfg(tmp_path, **{"framework.checkout": str(repo)})
    state = SessionState("test", created_unix=0.0, budget_minutes=60)
    worktree = create_worktree(cfg, state, attempt_id="c1-001", work_dir=tmp_path / "run")

    write_skill(worktree, ".agents/skills", "ops-performance-tuning")
    (worktree / "tuning_artifacts/example/baseline").mkdir(parents=True)
    (worktree / "tuning_artifacts/example/baseline/result.json").write_text('{"kernel_avg_us": 10}', encoding="utf-8")
    (worktree / "tuning_artifacts/example/comparison.md").write_text("# comparison\n", encoding="utf-8")
    (worktree / "specialist_done.json").write_text('{"status":"done"}', encoding="utf-8")
    (worktree / "AGENTS.md").write_text("instructions", encoding="utf-8")
    (worktree / "vllm_ascend/ops/triton/example.py").write_text("# optimized\n", encoding="utf-8")

    diff = worktree_diff(worktree)
    assert patch_paths(diff) == ["vllm_ascend/ops/triton/example.py"]
    assert ".agents" not in diff and "tuning_artifacts" not in diff and "specialist_done" not in diff

    preserved = preserve_kernel_artifacts(worktree, tmp_path / "run/kernel/c1-001")
    assert "tuning_artifacts/example/comparison.md" in preserved
    assert "specialist_done.json" in preserved
    remove_worktree(cfg, worktree)
    assert not worktree.exists()
    assert (tmp_path / "run/kernel/c1-001/tuning_artifacts/example/comparison.md").is_file()


def test_patch_gate_rejects_harness_content():
    diff = """diff --git a/.agents/skills/x/SKILL.md b/.agents/skills/x/SKILL.md
new file mode 100644
--- /dev/null
+++ b/.agents/skills/x/SKILL.md
@@ -0,0 +1 @@
+remote content
"""
    assert any("harness-only" in problem for problem in patch_problems(diff))
