"""Full CANNBot ``triton-op-generator`` Phase 0-7 plugin integration.

This is deliberately separate from the skills-only ``AgentKernelBridge``. It
installs the real plugin into an isolated project, runs CANNBot's workflow
orchestrator, validates the plugin's own artifacts, and only then synchronizes
the final implementation into the vLLM-Ascend worktree.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from typing import Any

from .kernel_bridge import KernelBridge, KernelResult, KernelTask
from .util import deep_merge, sha256_hex, write_json_atomic, write_text_atomic

PLUGIN_NAME = "triton-op-generator"
TARGET_PREFIX = "vllm_ascend/ops/triton/"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CannbotTritonBridge(KernelBridge):
    """Install, run, validate and harvest the complete CANNBot Triton plugin."""

    name = "cannbot-triton-plugin"

    def __init__(self, cfg: Any, executor: Any) -> None:
        self.cfg = cfg
        self.executor = executor

    def task_timeout_s(self, task: KernelTask, default_s: float) -> float:
        return float(self.cfg.get("cannbot.plugin_timeout_s", 7200))

    # ----- target and prompt -----------------------------------------------------------
    def _target(self, worktree: Path, task: KernelTask) -> tuple[Path, str]:
        if not task.target_path:
            raise ValueError(
                "the full triton-op-generator plugin requires target_path: "
                "the existing NPU Triton kernel relative to the framework checkout"
            )
        relative = PurePosixPath(str(task.target_path).replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"target_path escapes the framework checkout: {task.target_path}")
        normalized = relative.as_posix()
        if not normalized.startswith(TARGET_PREFIX) or not normalized.endswith(".py"):
            raise ValueError(f"target_path must be an existing .py file under {TARGET_PREFIX}")
        root = worktree.resolve()
        target = (root / Path(*relative.parts)).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise ValueError(f"target_path does not name an existing kernel in the worktree: {normalized}")
        return target, normalized

    def _prompt(self, task: KernelTask, *, project: Path, target: Path) -> str:
        single = bool(self.cfg.get("cannbot.single_launch_required", False))
        metric = str(self.cfg.get("cannbot.metric_mode", "speedup"))
        target_value = (
            float(self.cfg.get("cannbot.target_speedup", 1.05))
            if metric == "speedup"
            else float(self.cfg.get("cannbot.target_mfu", 60.0))
        )
        return (
            f"Run the installed CANNBot `{PLUGIN_NAME}` plugin end to end, Phase 0 through Phase 7, "
            f"in this project: {project}.\n"
            f"Coordinator PD measurements: {json.dumps(task.serving_evidence)}\n"
            f"Input mode: Mode C (existing Ascend NPU Triton kernel). Source kernel: {target}.\n"
            "Do not replace the plugin workflow with a skills-only imitation. Execute its real task construction, "
            "design, code generation, full precision verification, Phase 4 performance optimization, final report, "
            "session export and Phase 7 knowledge write-back when the knowledge base is available.\n"
            f"Optimization target: metric_mode={metric}, target={target_value}, "
            f"target_policy={self.cfg.get('cannbot.target_policy', 'each_required_case')}, "
            f"single_launch_required={str(single).lower()}.\n"
            "Use the original NPU kernel as the oracle with golden_device=npu and preserve all real target cases; "
            "do not substitute smoke shapes or invent tolerances. Keep the source kernel read-only: the coordinator "
            "checks its SHA256 after the run and performs the final integration itself.\n"
            f"Write outputs below {project / 'triton_ascend_output'}. Finish with <op>_generated.py, summary.json "
            "and report.md. Single-launch tasks must also pass the script-generated output/launch_path.json final gate. "
            "Do not start vllm serve, do not alter global CANN, and do not git push. If the workflow fails, leave "
            "failure artifacts in place and do not modify the source kernel."
        )

    # ----- installation and execution ----------------------------------------------------
    def _install(self, *, root: Path, project: Path, timeout_s: float) -> tuple[bool, str, str]:
        init = root / "plugins-official" / PLUGIN_NAME / "init.sh"
        if not init.is_file():
            return False, f"CANNBot plugin installer not found: {init}", ""
        provider = str(self.cfg.get("cannbot.provider", "opencode"))
        command = ["bash", str(init), "project", provider, str(project)]
        if self.cfg.get("cannbot.skills_root"):
            command += ["--skills", str(Path(str(self.cfg.get("cannbot.skills_root"))).expanduser().resolve())]
        env: dict[str, str] = {"CANNBOT_VERIFY_GOLDEN_DEVICE": "npu"}
        if self.cfg.get("cannbot.skip_dependency_repos", False):
            env["CANNBOT_SKIP_DEPENDENCY_REPOS"] = "1"
        if self.cfg.get("cannbot.knowledge_root"):
            env["CANNBOT_KNOWLEDGE_ROOT"] = str(Path(str(self.cfg.get("cannbot.knowledge_root"))).expanduser().resolve())
        result = self.executor.run(command, cwd=str(root), env=env, timeout_s=timeout_s)
        log = result.stdout + ("\n" + result.stderr if result.stderr else "")
        if not result.ok:
            return False, f"plugin installation exited {result.returncode}: {result.stderr[-1500:]}", log
        installed = project / ".cannbot" / "plugins" / PLUGIN_NAME / "config.json"
        if not installed.is_file():
            return False, f"plugin installation did not create {installed}", log
        base: dict[str, Any] = {}
        try:
            loaded = json.loads(installed.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                base = loaded
        except ValueError:
            return False, f"installed plugin config is not valid JSON: {installed}", log
        single = bool(self.cfg.get("cannbot.single_launch_required", False))
        overrides = {
            "metric_mode": self.cfg.get("cannbot.metric_mode", "speedup"),
            "target_policy": self.cfg.get("cannbot.target_policy", "each_required_case"),
            "target_speedup": float(self.cfg.get("cannbot.target_speedup", 1.05)),
            "target_mfu": float(self.cfg.get("cannbot.target_mfu", 60.0)),
            "single_launch_required": single,
            "max_kernel_launches": 1 if single else None,
        }
        write_json_atomic(project / "triton_op_generator.config.json", deep_merge(base, overrides))
        return True, "", log

    def run(self, task: KernelTask, *, workspace: Path, worktree: Path, timeout_s: float) -> KernelResult:
        try:
            target, target_relative = self._target(worktree, task)
        except ValueError as exc:
            return KernelResult(ok=False, backend=self.name, error=str(exc))
        root = Path(str(self.cfg.require("cannbot.root"))).expanduser().resolve()
        orchestrator = root / "harness" / "workflow-orchestrator" / "scripts" / "orchestrator.py"
        poll = root / "harness" / "workflow-orchestrator" / "scripts" / "poll_workflow.py"
        if not orchestrator.is_file() or not poll.is_file():
            return KernelResult(ok=False, backend=self.name, error=f"CANNBot workflow orchestrator not found under {root}")
        project = workspace / "project"
        project.mkdir(parents=True, exist_ok=True)
        before_sha = _sha256(target)

        installed, install_error, install_log = self._install(root=root, project=project, timeout_s=min(900.0, timeout_s))
        write_text_atomic(workspace / "install.log", install_log)
        if not installed:
            return KernelResult(ok=False, backend=self.name, error=install_error, artifacts=["install.log"])

        prompt = self._prompt(task, project=project, target=target)
        provider = str(self.cfg.get("cannbot.provider", "opencode"))
        workflow = {
            "workflow": f"rsi-{PLUGIN_NAME}",
            "max_parallel": 1,
            "nodes": [
                {
                    "id": PLUGIN_NAME,
                    "title": f"Full CANNBot Phase 0-7: {task.kernel}",
                    "goal": [prompt],
                    "acceptance": [
                        "summary.json has success=true and opt_iterations>=1",
                        "all required precision cases pass",
                        "the final generated implementation exists",
                    ],
                    "executor": provider,
                    "verifier": provider,
                    "max_retries": 0,
                    "on_exhaust": "exit",
                }
            ],
        }
        workflow_path = workspace / "workflow.yaml"
        write_text_atomic(workflow_path, json.dumps(workflow, indent=2, ensure_ascii=False))
        run_dir = workspace / "orchestrator"
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(workspace / "delegate-receipt.json", {
            "task": sha256_hex(asdict(task)), "target": str(target), "before_sha": before_sha,
            "run_dir": str(run_dir.resolve()), "workflow_sha": _sha256(workflow_path),
        })
        result = self.executor.run(
            [
                "python3",
                str(orchestrator),
                "--yaml",
                str(workflow_path),
                "--work-dir",
                str(run_dir),
                "--provider",
                provider,
                "--prompt",
                prompt,
            ],
            cwd=str(project),
            timeout_s=timeout_s,
        )
        write_text_atomic(workspace / "orchestrator.log", result.stdout + "\n" + result.stderr)
        if not result.ok:
            return KernelResult(
                ok=False,
                backend=self.name,
                error=f"CANNBot orchestrator exited {result.returncode}: {result.stderr[-1500:]}",
                text=result.stdout,
                artifacts=["install.log", "orchestrator.log", "workflow.yaml"],
            )
        return self._collect(workspace, worktree, target, target_relative, before_sha, poll)

    def resume(self, task, *, workspace, worktree):
        target, relative = self._target(worktree, task)
        receipt = json.loads((workspace / "delegate-receipt.json").read_bytes())
        if (receipt["task"] != sha256_hex(asdict(task)) or receipt["target"] != str(target)
                or receipt["run_dir"] != str((workspace / "orchestrator").resolve())
                or receipt["workflow_sha"] != _sha256(workspace / "workflow.yaml")):
            raise ValueError("saved Triton workflow differs from the pending task")
        root = Path(str(self.cfg.require("cannbot.root"))).expanduser().resolve()
        poll = root / "harness/workflow-orchestrator/scripts/poll_workflow.py"
        return self._collect(workspace, worktree, target, relative, receipt["before_sha"], poll, reconnect=True)

    def _collect(self, workspace, worktree, target, target_relative, before_sha, poll, reconnect=False):
        from .cannbot_triton import harvest_triton_artifacts, sync_triton_generated

        project = workspace / "project"
        run_dir = workspace / "orchestrator"
        status = self.executor.run(["python3", str(poll), "--work-dir", str(run_dir)], cwd=str(project), timeout_s=300.0)
        write_text_atomic(workspace / "poll.log", status.stdout + "\n" + status.stderr)
        if reconnect and not status.ok:
            raise RuntimeError(f"saved Triton task has no passing final verdict (exit {status.returncode})")

        artifacts = harvest_triton_artifacts(project, require_single_launch=bool(self.cfg.get("cannbot.single_launch_required", False)))
        base_artifacts = ["install.log", "orchestrator.log", "poll.log", "workflow.yaml"]
        if artifacts is None:
            return KernelResult(
                ok=False,
                backend=self.name,
                error="the full plugin produced no summary.json under triton_ascend_output",
                artifacts=base_artifacts,
            )
        run_relative = artifacts.run_dir.relative_to(workspace).as_posix()
        evidence = base_artifacts + [f"{run_relative}/{name}" for name in artifacts.files]
        report = {
            "run_dir": run_relative,
            "summary": artifacts.summary,
            "launch_path": artifacts.launch_path,
            "plugin": PLUGIN_NAME,
            "full_workflow": True,
        }
        problems = list(artifacts.problems)
        if status.returncode != 0:
            problems.append(f"CANNBot workflow verdict did not pass (exit {status.returncode})")
        if _sha256(target) != before_sha:
            problems.append("the source kernel changed during the plugin run; refusing to integrate")
        if problems:
            return KernelResult(
                ok=False,
                backend=self.name,
                error="; ".join(problems),
                text=status.stdout,
                report=report,
                artifacts=evidence,
            )
        try:
            synced = sync_triton_generated(artifacts, worktree, target_relative)
        except ValueError as exc:
            return KernelResult(ok=False, backend=self.name, error=str(exc), report=report, artifacts=evidence)
        return KernelResult(
            ok=True,
            backend=self.name,
            text=status.stdout,
            files=[synced],
            report=report,
            artifacts=evidence,
        )
