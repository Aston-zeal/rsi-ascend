"""Kernel delegation: hands one hot operator to a specialist and returns evidence to measure.

The coordinator never trusts a speedup a kernel backend reports. Whatever a
backend produces must become a change inside a worktree of the framework
checkout, which the coordinator then measures end to end.

A specialist may use locally installed CANNBot and msAgent skills. Optional
kg-tools support provides read-only Ascend KG retrieval; it is disabled by
default and never permits automatic updates or remote workflow execution.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .util import sha256_hex, write_json_atomic, write_text_atomic

# cannbot-skills that cover operator profiling and optimization on Ascend.
CANNBOT_KERNEL_SKILLS: tuple[str, ...] = (
    "triton-latency-optimizer",
    "triton-verifier",
    "triton-op-verifier",
    "triton-precision-debug",
    "triton-simulator-optimizer",
    "triton-mfu-analyzer",
    "triton-op-designer",
    "ascendc-perf-optimize",
    "ascendc-performance-best-practice",
    "ascendc-performance-best-practices",
    "ops-profiling",
    "ops-theoretical-performance-estimation",
    "npu-arch",
)
# Backward-compatible name used by the original integration documentation.
KERNEL_SKILLS = CANNBOT_KERNEL_SKILLS

# msAgent 26.2.0 skills used by default. MFU, sanitizer and interactive debug
# skills are opt-in through msagent.extra_skills because they need extra tools
# or device exclusivity.
MSAGENT_KERNEL_SKILLS: tuple[str, ...] = (
    "ops-performance-tuning",
    "msot-msopprof-operator-profiler",
)
MSAGENT_OPTIONAL_SKILLS: tuple[str, ...] = (
    "op-mfu-profiler",
    "op-mfu-calculator",
    "mssanitizer-basic-usage",
    "msdebug-basic-usage",
)
KG_SKILL = "ascend-kg"


@dataclass(frozen=True)
class KernelTask:
    kernel: str
    backend: str | None
    evidence: str | None
    note: str | None
    heads: list[dict[str, Any]]
    soc: str | None
    target_path: str | None = None
    commands: dict[str, Any] = field(default_factory=dict)
    serving_evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class KernelResult:
    ok: bool
    backend: str
    text: str = ""
    error: str | None = None
    files: list[str] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)


class KernelBridge:
    """Base class: prepares a workspace and runs one kernel task."""

    name = "base"

    def prepare(self, workspace: Path) -> list[str]:
        """Link the skills the specialist needs; return the names that were found."""
        return []

    def run(self, task: KernelTask, *, workspace: Path, worktree: Path, timeout_s: float) -> KernelResult:
        raise NotImplementedError

    def task_timeout_s(self, task: KernelTask, default_s: float) -> float:
        """Backend-specific wall-clock limit for one delegation."""
        return default_s


def find_skill_dirs(skills_root: Path, names: tuple[str, ...]) -> dict[str, Path]:
    """Locate ``<name>/SKILL.md`` directories anywhere below ``skills_root``."""
    found: dict[str, Path] = {}
    if not skills_root.is_dir():
        return found
    wanted = set(names)
    for skill_file in skills_root.rglob("SKILL.md"):
        name = skill_file.parent.name
        if name in wanted and name not in found:
            found[name] = skill_file.parent
    return found


def link_skills(skill_dirs: dict[str, Path], workspace: Path) -> list[str]:
    """Expose skills to coding agents through the two conventions they discover."""
    linked: list[str] = []
    for agent_dir in (".agents/skills", ".claude/skills", ".dsh/skills"):
        base = workspace / agent_dir
        base.mkdir(parents=True, exist_ok=True)
        for name, source in skill_dirs.items():
            target = base / name
            if target.exists() or target.is_symlink():
                continue
            try:
                os.symlink(source, target, target_is_directory=True)
            except (OSError, NotImplementedError):
                shutil.copytree(source, target)
            linked.append(name)
    return sorted(set(linked))


def collect_operator_skills(cfg: Any) -> dict[str, Path]:
    """Resolve selected CANNBot, msAgent and optional kg-tools skill directories.

    Only local directories are read. If two sources provide the same skill name,
    the earlier source (CANNBot, then msAgent, then kg-tools) wins.
    """
    selected: dict[str, Path] = {}
    configured_msagent = cfg.get("msagent.skills")
    msagent_default = tuple(str(x) for x in configured_msagent) if configured_msagent else MSAGENT_KERNEL_SKILLS
    msagent_extra = tuple(str(x) for x in (cfg.get("msagent.extra_skills") or []))
    unknown_extra = set(msagent_extra) - set(MSAGENT_OPTIONAL_SKILLS)
    if unknown_extra:
        raise ValueError(f"unsupported msagent.extra_skills: {sorted(unknown_extra)}")
    sources = (
        (cfg.get("cannbot.skills_root"), CANNBOT_KERNEL_SKILLS),
        (cfg.get("msagent.skills_root"), msagent_default + msagent_extra),
    )
    for root, names in sources:
        if root:
            for name, path in find_skill_dirs(Path(str(root)).expanduser(), names).items():
                selected.setdefault(name, path)
    if cfg.get("kg_tools.enabled", False) and cfg.get("kg_tools.root"):
        root = Path(str(cfg.get("kg_tools.root"))).expanduser()
        direct = root / "skills" / KG_SKILL / "SKILL.md"
        if direct.is_file():
            selected.setdefault(KG_SKILL, direct.parent)
        else:
            for name, path in find_skill_dirs(root, (KG_SKILL,)).items():
                selected.setdefault(name, path)
    return selected


def link_operator_skills(cfg: Any, workspace: Path) -> list[str]:
    """Link all configured operator skills into the specialist worktree."""
    return link_skills(collect_operator_skills(cfg), workspace)


def preserve_kernel_artifacts(worktree: Path, workspace: Path) -> list[str]:
    """Copy tuning evidence out of the worktree before a possible REVERT removes it.

    Only harness-known evidence is listed. The workspace may also contain a full
    CANNBot installation and knowledge checkout, which must not be enumerated as
    session evidence.
    """
    workspace.mkdir(parents=True, exist_ok=True)
    preserved: list[str] = []
    artifacts = worktree / "tuning_artifacts"
    if artifacts.is_dir():
        destination = workspace / "tuning_artifacts"
        shutil.copytree(artifacts, destination, dirs_exist_ok=True)
        preserved.extend(path.relative_to(workspace).as_posix() for path in sorted(destination.rglob("*")) if path.is_file())
    done = worktree / "specialist_done.json"
    if done.is_file():
        shutil.copy2(done, workspace / "specialist_done.json")
        preserved.append("specialist_done.json")
    return preserved


class AgentKernelBridge(KernelBridge):
    """A coding agent optimizes one operator, guided by local Ascend expert skills."""

    name = "agent"

    def __init__(self, agent: Any, cfg: Any) -> None:
        self.agent = agent
        self.cfg = cfg

    def prepare(self, workspace: Path) -> list[str]:
        return link_operator_skills(self.cfg, workspace)

    def _kg_directive(self) -> str:
        if not self.cfg.get("kg_tools.enabled", False):
            return ""
        key_env = str(self.cfg.get("kg_tools.api_key_env", "ASCEND_KG_API_KEY"))
        return (
            "\nOptional kg-tools retrieval: if the `ascend-kg` skill is linked, use only its read-only "
            "`/search` and `/source` retrieval for API signatures, error codes and existing lessons. "
            f"Read the API key only from the environment variable named `{key_env}`; never print or persist it. "
            "Do not run installers, update checks, the experimental engine, or dynamically fetched executable skills. "
            "If the key or service is unavailable, continue from local profiling evidence and mark KG-derived claims unverified.\n"
        )

    def run(self, task: KernelTask, *, workspace: Path, worktree: Path, timeout_s: float) -> KernelResult:
        from .prompt import load_prompt

        instructions = load_prompt("specialist_kernel.md")
        heads = json.dumps(task.heads[:12], ensure_ascii=False, indent=1)
        commands = json.dumps(task.commands, ensure_ascii=False, indent=1)
        prompt = (
            f"Optimize this operator of vLLM-Ascend: {task.kernel}\n"
            f"Backend requested: {task.backend or 'auto'}\n"
            f"Evidence from the serving profile: {task.evidence or 'not given'}\n"
            f"Coordinator PD measurements: {json.dumps(task.serving_evidence)}\n"
            f"Notes: {task.note or 'none'}\n"
            f"Target SoC: {task.soc or 'detect with npu-smi info'}\n"
            f"Profile heads (name, share of NPU time, count):\n{heads}\n"
            f"Coordinator-approved direct-operator commands and timing:\n{commands}\n"
            "Use only these commands for direct-operator build, correctness and benchmark execution. "
            "If a required command is null, inspect project documentation read-only and report the missing "
            "input instead of inventing a smoke benchmark. Never install packages, deploy .run packages, "
            "alter global CANN, or start vllm serve.\n"
            f"{self._kg_directive()}\n"
            "Work only inside this worktree. Leave your changes uncommitted and write specialist_done.json."
        )
        result = self.agent.run_task(workspace=str(worktree), instructions=instructions, task_prompt=prompt, timeout_s=timeout_s)
        return KernelResult(
            ok=result.ok,
            backend=task.backend or self.name,
            text=result.text,
            error=result.error,
            files=result.files,
            report=result.done or {},
        )


def write_cannbot_workflow(task: KernelTask, workspace: Path, *, code_dir: str, execution_dir: str) -> tuple[Path, Path]:
    """Serialize the same request for deferred handoff or immediate execution."""
    request = {
        "code_dir": str(code_dir),
        "target_socs": [task.soc] if task.soc else [],
        "operator": task.kernel,
        "evidence": task.evidence,
        "serving_evidence": task.serving_evidence,
        "notes": task.note,
        "commands": task.commands,
    }
    request_path = workspace / "optimization-request.json"
    write_json_atomic(request_path, request)
    workflow = {
        "workflow": f"rsi-kernel-{task.kernel}",
        "nodes": [
            {
                "id": "ops-perf-optimize",
                "title": f"Optimize {task.kernel}",
                "goal": [f"Run the ops-perf-optimize workflow for {task.kernel} using {execution_dir}/optimization-request.json"],
                "acceptance": ["Performance report and verification report exist"],
                "executor": "opencode",
                "verifier": "opencode",
                "max_retries": 0,
                "on_exhaust": "exit",
            }
        ],
    }
    workflow_path = workspace / "workflow.yaml"
    write_text_atomic(workflow_path, json.dumps(workflow, indent=2))
    return request_path, workflow_path


class CannbotOrchestratorBridge(KernelBridge):
    """Runs cannbot's ``ops-perf-optimize`` through its Python workflow orchestrator.

    This path is for AscendC / CANNBot-DSL operator projects (a directory with
    host and kernel sources). It writes the ``optimization-request.json`` the
    plugin expects, starts the orchestrator with the provider configured in the
    target file, and harvests the plugin's report and verification artifacts.
    It needs a checkout of gitcode.com/cann/cannbot on the machine that runs it.
    """

    name = "cannbot-orchestrator"

    def __init__(self, cfg: Any, executor: Any) -> None:
        self.cfg = cfg
        self.executor = executor

    def run(self, task: KernelTask, *, workspace: Path, worktree: Path, timeout_s: float) -> KernelResult:
        root = Path(str(self.cfg.require("cannbot.root"))).expanduser().resolve()
        orchestrator = root / "harness" / "workflow-orchestrator" / "scripts" / "orchestrator.py"
        if not orchestrator.is_file():
            return KernelResult(ok=False, backend=self.name, error=f"cannbot orchestrator not found under {root}")
        workspace.mkdir(parents=True, exist_ok=True)
        request_path, workflow_path = write_cannbot_workflow(task, workspace, code_dir=str(worktree), execution_dir=str(workspace))
        run_dir = workspace / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        provider = str(self.cfg.get("cannbot.provider", "opencode"))
        prompt = f"Run ops-perf-optimize with {request_path}, fully automatic."
        receipt = self._receipt(task, workspace, worktree)
        write_json_atomic(workspace / "delegate-receipt.json", receipt)
        result = self.executor.run(
            ["python3", str(orchestrator), "--yaml", str(workflow_path), "--work-dir", str(run_dir), "--provider", provider, "--prompt", prompt],
            cwd=str(root),
            timeout_s=timeout_s,
        )
        if not result.ok:
            return KernelResult(ok=False, backend=self.name, error=f"orchestrator exited {result.returncode}: {result.stderr[-1500:]}", text=result.stdout)
        return self._poll(workspace, timeout_s)

    def _receipt(self, task, workspace, worktree):
        return {"task_sha256": sha256_hex(asdict(task)), "worktree": str(worktree.resolve()),
                "run_dir": str((workspace / "run").resolve()), "backend": self.name,
                "request_sha256": sha256_hex((workspace / "optimization-request.json").read_text(encoding="utf-8")),
                "workflow_sha256": sha256_hex((workspace / "workflow.yaml").read_text(encoding="utf-8"))}

    def resume(self, task, *, workspace, worktree):
        if json.loads((workspace / "delegate-receipt.json").read_bytes()) != self._receipt(task, workspace, worktree):
            raise ValueError("saved CANNBot run does not match the pending task")
        result = self._poll(workspace, float(self.cfg.get("agent.turn_timeout_s", 900)))
        if not result.ok:
            raise RuntimeError(f"saved CANNBot task has no passing final verdict: {result.error}")
        return result

    def _poll(self, workspace, timeout_s):
        root = Path(str(self.cfg.require("cannbot.root"))).expanduser().resolve()
        poll = root / "harness" / "workflow-orchestrator" / "scripts" / "poll_workflow.py"
        run_dir = workspace / "run"
        status = self.executor.run(["python3", str(poll), "--work-dir", str(run_dir)], cwd=str(root), timeout_s=max(60.0, timeout_s))
        artifacts = sorted(str(path) for path in run_dir.rglob("*") if path.is_file())
        report: dict[str, Any] = {"exit_code": status.returncode, "stdout_tail": status.stdout[-2000:]}
        ok = status.returncode == 0
        return KernelResult(
            ok=ok,
            backend=self.name,
            text=status.stdout[-4000:],
            error=None if ok else f"workflow did not pass (exit {status.returncode})",
            artifacts=artifacts,
            report=report,
        )


class MockKernelBridge(KernelBridge):
    """Offline stand-in: writes a marker kernel file into the worktree."""

    name = "mock"

    def __init__(self) -> None:
        self.tasks: list[KernelTask] = []

    def prepare(self, workspace: Path) -> list[str]:
        return []

    def run(self, task: KernelTask, *, workspace: Path, worktree: Path, timeout_s: float) -> KernelResult:
        self.tasks.append(task)
        if os.environ.get("RSI_MOCK_KERNEL_FAIL"):
            return KernelResult(ok=False, backend=self.name, error="mock kernel backend failure")
        marker = Path(worktree) / "vllm_ascend" / "ops" / "triton" / f"rsi_kernel_{task.kernel.replace('/', '_')}.py"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(f'"""Tuned by the mock kernel backend: {task.kernel}."""\n', encoding="utf-8")
        return KernelResult(ok=True, backend=self.name, text="mock kernel optimized", files=[str(marker.relative_to(Path(worktree)))])


def make_kernel_bridge(cfg: Any, agent: Any, executor: Any) -> KernelBridge:
    """Pick the kernel backend: the target file's choice, with a safe fallback."""
    requested = str(cfg.get("cannbot.kernel_backend", "mock"))
    if requested == "mock":
        return MockKernelBridge()
    if cfg.get("executor.kind") == "ssh":
        # Analysis-local SSH mode: the local agent uses CANNBot/msAgent skills;
        # the remote host only applies changes and runs build/verification.
        return AgentKernelBridge(agent, cfg)
    if requested == "ops-perf-optimize" and cfg.get("cannbot.root"):
        return CannbotOrchestratorBridge(cfg, executor)
    if requested == "triton-op-generator":
        from .cannbot_triton_bridge import CannbotTritonBridge

        return CannbotTritonBridge(cfg, executor)
    return AgentKernelBridge(agent, cfg)
