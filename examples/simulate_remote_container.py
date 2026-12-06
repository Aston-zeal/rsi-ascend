"""End-to-end offline simulation of the local-analysis / remote-container workflow.

Run from the repository root:
  uv run --no-sync python examples/simulate_remote_container.py

No SSH server, NPU, model, CANN installation or LLM is contacted. The real
Coordinator, ContainerManager, RemoteTorchNpuProfiler and RemoteOperatorPipeline
run against a deterministic in-memory Ascend host/container.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import faulthandler
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import rsi_ascend.container as container_module
import rsi_ascend.remote_worktree as worktree_module
from rsi_ascend.agents.mock import MockBackend
from rsi_ascend.config import Config
from rsi_ascend.executor import CommandResult
from rsi_ascend.loop import Coordinator
from rsi_ascend.measurement import BenchMetrics
from rsi_ascend.remote_worktree import RemoteWorktree
from rsi_ascend.worktree import create_worktree, remove_worktree

ROOT = Path(__file__).resolve().parent.parent
SIM_ROOT = ROOT / "runs" / "full-remote-simulation"


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=rsi", "-c", "user.email=rsi@example.invalid", *args],
        check=True,
        capture_output=True,
    )


def make_source_repo(root: Path) -> None:
    (root / "vllm_ascend/ops/triton").mkdir(parents=True, exist_ok=True)
    (root / "vllm_ascend/ops/layer.py").write_text("def layer(x):\n    return x\n", encoding="utf-8")
    (root / "vllm_ascend/ops/triton/attention.py").write_text("# baseline attention kernel\n", encoding="utf-8")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "baseline")


def result(command: Any, code: int = 0, stdout: str = "", stderr: str = "") -> CommandResult:
    return CommandResult(str(command), code, stdout, stderr, 0.01)


class FakeHostExecutor:
    """The Ascend host only creates/reuses/checks the container."""

    kind = "ssh"

    def __init__(self, cluster: "Cluster") -> None:
        self.cluster = cluster
        self.commands: list[str] = []

    def run(self, command: Any, **kwargs: Any) -> CommandResult:
        text = str(command)
        self.commands.append(text)
        if "exists" in text:
            self.cluster.events.append(("host", "检查容器是否存在（模拟不存在，准备创建）"))
            return result(command, 1)
        if "create" in text:
            self.cluster.events.append(("host", "创建容器 rsi-vllm，映射 SSH 端口 2222"))
            return result(command)
        if "ready" in text:
            self.cluster.events.append(("host", "等待容器 sshd 与 CANN 环境就绪"))
            return result(command)
        if "cleanup" in text:
            self.cluster.events.append(("host", "清理容器（仅 auto_remove=true 时执行）"))
        return result(command)


class FakeContainerExecutor:
    """In-memory container: deployment, profiling and operator build commands."""

    kind = "ssh"
    host = "ascend-container"
    user = "root"
    port = 2222
    key = None
    password_env = "RSI_CONTAINER_SSH_PASSWORD"  # name only; no password is used
    remote_root = "/work/rsi-exec"

    def __init__(self, cluster: "Cluster") -> None:
        self.cluster = cluster
        self.commands: list[str] = []
        self.profile_stopped = False
        self.profile_analysed = False
        self.profile_dir = "/work/rsi-exec/profile/PERF20260101_ascend_pt"
        self.kernel_csv = (
            "Name,Type,Total Time (us),Count\n"
            "aclnnFlashAttentionScore,AI_CORE,4500,1200\n"
            "matmul_all_reduce,AI_CORE,3000,600\n"
            "rms_norm,AI_VECTOR,1000,2400\n"
            "other,MIX_AIC,1500,5000\n"
        )

    def execution_dir(self, path: str) -> str:
        name = Path(path).name
        return f"{self.remote_root}/{name}"

    def start_background(self, command: Any, *, cwd=None, env=None, log_path: str) -> dict[str, Any]:
        rendered = " ".join(map(str, command)) if isinstance(command, list) else str(command)
        self.commands.append(rendered)
        self.cluster.events.append(("container", f"执行部署脚本并启动候选服务：{rendered[:180]}"))
        self.cluster.current_output_tps = self.cluster.performance_for(self.cluster.current_stack or {})
        if os.environ.get("RSI_SIM_TRACE"):
            with (SIM_ROOT / "trace-stacks.log").open("a", encoding="utf-8") as trace:
                trace.write(json.dumps(self.cluster.current_stack or {}, ensure_ascii=False) + "\n")
        return {"pid": 7001, "log_path": log_path, "command": rendered}

    def stop_background(self, handle: dict[str, Any], *, grace_s: float = 0.0) -> None:
        self.cluster.events.append(("container", f"停止候选服务 pid={handle.get('pid')}"))

    def http_get(self, url: str, *, timeout_s: float = 5.0) -> tuple[int, str]:
        for name, port in (("prefill", 8000), ("decode", 8001), ("routeserver", 8002)):
            if f":{port}" in url and name not in self.cluster.ready_seen:
                self.cluster.ready_seen.add(name)
                self.cluster.events.append(("container", f"{name} readiness 端点返回 HTTP 200"))
        return 200, "ok"

    def http_post_json(self, url: str, payload: dict[str, Any], *, timeout_s: float = 30.0) -> tuple[int, str]:
        messages = payload.get("messages") or []
        multimodal = any(
            isinstance(message, dict) and isinstance(message.get("content"), list)
            and any(isinstance(item, dict) and item.get("type") == "image_url" for item in message["content"])
            for message in messages
        )
        if multimodal:
            self.cluster.warmup_mm += 1
            if self.cluster.warmup_mm == 1:
                self.cluster.events.append(("local → container", "多模态 warm-up：本机图片构造 image_url 请求并发送"))
        else:
            self.cluster.warmup_text += 1
            if self.cluster.warmup_text == 1:
                self.cluster.events.append(("container", "文本 warm-up 请求返回 HTTP 200"))
        return 200, json.dumps({"choices": [{"message": {"content": "warmup ok"}}]})

    def read_text(self, path: str, *, timeout_s: float = 60.0) -> str:
        if path.endswith("config.json"):
            return json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]})
        if path.endswith("kernel_details.csv"):
            self.cluster.events.append(("container → local", "kernel_details.csv 通过 SSH 读回本机"))
            return self.kernel_csv
        for component in ("prefill", "decode", "routeserver"):
            if path.endswith(f"{component}.log") and component not in self.cluster.logs_seen:
                self.cluster.logs_seen.add(component)
                self.cluster.events.append(("container → local", f"采集 {component} 日志并写入本地证据目录"))
                return f"simulated {component} log\n"
        return "simulated server log\n"

    def run(self, command: Any, **kwargs: Any) -> CommandResult:
        text = " ".join(map(str, command)) if isinstance(command, list) else str(command)
        self.commands.append(text)
        if os.environ.get("RSI_SIM_TRACE"):
            print(f"[trace container] {text[:180]}", flush=True)
            with (SIM_ROOT / "trace-commands.log").open("a", encoding="utf-8") as trace:
                trace.write(text + "\n")
        if text == "true":
            self.cluster.events.append(("container", "密码 SSH 连通性检查 true 通过"))
            return result(command)
        if "npu-smi info" in text:
            return result(command, stdout="| 0 910B4 | OK |\n")
        if "ascend_toolkit_install.info" in text:
            return result(command, stdout="version=9.2.1\n")
        if "import json, importlib.metadata" in text:
            return result(command, stdout=json.dumps({"torch-npu": "2.10.0.post7", "vllm-ascend": "0.30.0", "vllm": "0.30.0"}))
        if "/start_profile" in text:
            self.profile_stopped = False
            self.profile_analysed = False
            self.cluster.events.append(("container", "POST /start_profile，开始采集 torch_npu profiling"))
            return result(command, stdout="\n200")
        if "/stop_profile" in text:
            self.profile_stopped = True
            self.cluster.events.append(("container", "POST /stop_profile，写入原始 profile 目录"))
            return result(command, stdout="\n200")
        if text.startswith("find ") and "-type d" in text and "_ascend_pt" in text:
            return result(command, stdout=f"{self.profile_dir}\n" if self.profile_stopped else "")
        if text.startswith("find ") and "kernel_details.csv" in text:
            details = f"{self.profile_dir}/ASCEND_PROFILER_OUTPUT/kernel_details.csv"
            return result(command, stdout=f"{details}\n" if self.profile_analysed else "")
        if "torch_npu.profiler.profiler" in text and "analyse" in text:
            self.profile_analysed = True
            self.cluster.events.append(("container", "远端执行 torch_npu analyse，生成 kernel_details.csv"))
            return result(command)
        if "vllm bench serve" in text:
            return result(command, stdout="simulated profiling workload")
        if text == "bash build.sh":
            self.cluster.events.append(("container", "远端编译修改后的算子源码"))
            return result(command, stdout="build ok")
        if text == "bash package.sh":
            self.cluster.events.append(("container", "远端打包 custom_opp_demo.run"))
            return result(command, stdout="package ok")
        if "find " in text and "-printf" in text and ".run" in text:
            package = self.cluster.current_operator_worktree or "/work/rsi-exec/worktrees/c1-003"
            return result(command, stdout=f"{time.time():.3f} {package}/build_out/custom_opp_demo.run\n")
        if text.startswith("bash ") and "--install-path=" in text:
            self.cluster.events.append(("container", "隔离安装算子包并设置 ASCEND_CUSTOM_OPP_PATH"))
            return result(command, stdout="install ok")
        if text == "python3 tests/test_operator.py":
            self.cluster.events.append(("container", "远端算子正确性验证通过（模拟）"))
            return result(command, stdout="accuracy passed")
        if text == "python3 benchmarks/operator_bench.py":
            self.cluster.events.append(("container", "远端算子性能验证通过（模拟 1.20x）"))
            return result(command, stdout=json.dumps({"speedup": 1.20}))
        if text.startswith("realpath "):
            return result(command, stdout="/work/operator-env/c1-003\n")
        return result(command)


@dataclass
class Cluster:
    events: list[tuple[str, str]]
    current_stack: dict[str, Any] | None = None
    current_output_tps: float = 1000.0
    current_operator_worktree: str | None = None
    ready_seen: set[str] = field(default_factory=set)
    warmup_text: int = 0
    warmup_mm: int = 0
    logs_seen: set[str] = field(default_factory=set)

    def performance_for(self, stack: dict[str, Any]) -> float:
        """Deterministic simulated serving metrics for the three accepted layers."""
        serve = stack.get("serve_args", {})
        env = stack.get("env", {})
        if env.get("ASCEND_CUSTOM_OPP_PATH"):
            return 1280.0
        if env.get("PYTHONPATH"):
            return 1140.0
        if serve.get("max-num-seqs") == 512:
            return 1080.0
        return 1000.0


class SimBenchRunner:
    """Return the current simulated server's metrics in the real Measurer path."""

    def __init__(self, cluster: Cluster) -> None:
        self.cluster = cluster

    def run_round(self, label: str, *, stack_fingerprint: str, out_dir: str) -> BenchMetrics:
        value = self.cluster.current_output_tps
        ttft_avg, ttft_p50, tpot_avg, tpot_p50 = {
            1000.0: (120.0, 110.0, 15.0, 14.0),
            1080.0: (112.0, 102.0, 14.0, 13.0),
            1140.0: (108.0, 98.0, 13.2, 12.4),
            1280.0: (96.0, 88.0, 12.0, 11.0),
        }.get(value, (120.0, 110.0, 15.0, 14.0))
        return BenchMetrics(
            output_tps=value,
            request_tps=value / 256,
            request_goodput=value / 256,
            ttft_avg_ms=ttft_avg,
            ttft_p50_ms=ttft_p50,
            tpot_avg_ms=tpot_avg,
            tpot_p50_ms=tpot_p50,
            ttft_p99_ms=ttft_avg * 1.2,
            tpot_p99_ms=tpot_avg * 1.2,
            itl_p99_ms=15.0,
            success_rate=1.0,
            completed=50,
            duration_s=0.01,
        )


class SimWorktreeManager:
    """Real local worktree for agent edits; remote application is recorded."""

    def __init__(self, cfg: Config, executor: FakeContainerExecutor, work_dir: Path) -> None:
        self.cfg = cfg
        self.executor = executor
        self.work_dir = work_dir

    def local_config(self) -> Config:
        data = dict(self.cfg.data)
        data["framework"] = {**data.get("framework", {}), "checkout": str(SIM_ROOT / "source")}
        return Config(data)

    def create(self, *, session_id: str, attempt_id: str) -> RemoteWorktree:
        local = create_worktree(self.local_config(), type("S", (), {"session_id": session_id})(), attempt_id=attempt_id, work_dir=self.work_dir)
        remote = f"/work/rsi-exec/worktrees/{attempt_id}"
        self.executor.cluster.current_operator_worktree = remote
        self.executor.cluster.events.append(("local → container", f"创建本地分析 worktree 与远端执行 worktree：{attempt_id}"))
        return RemoteWorktree(local, remote, f"rsi/{session_id}/{attempt_id}", "deadbeef")

    def apply(self, worktree: RemoteWorktree, diff: str) -> None:
        self.executor.cluster.events.append(("local → container", f"补丁通过 SSH stdin 传到远端并 git apply（{len(diff)} 字节）"))

    def remove(self, worktree: RemoteWorktree) -> None:
        self.executor.cluster.events.append(("local + container", f"回滚/清理 worktree：{worktree.remote_path}"))
        remove_worktree(self.local_config(), worktree.local_path)


def planner_script() -> list[dict[str, Any]]:
    def turn(*intents: dict[str, Any]) -> dict[str, str]:
        return {"turn": json.dumps({"intents": list(intents)})}

    return [
        turn({"intent_type": "explore_config", "payload": {"name": "batch-512", "set_args": {"max-num-seqs": 512}, "reason": "模拟提高并发批次"}}),
        turn({"intent_type": "patch_source", "payload": {"name": "fused-layer", "instruction": "融合 layer 路径", "files_hint": ["vllm_ascend/ops/layer.py"]}}),
        {"task": {"text": "本机 agent 修改 vLLM-Ascend 源码", "files": {"vllm_ascend/ops/layer.py": "def layer(x):\n    return fused_layer(x)\n"}, "done": {"status": "done"}}},
        turn({"intent_type": "finish", "payload": {"reason": "框架层实验完成"}}),
        turn({"intent_type": "delegate_kernel", "payload": {"kernel": "aclnnFlashAttentionScore", "backend": "agent", "evidence": "45% NPU time", "reason": "最大热点"}}),
        {"task": {"text": "本机 agent 使用 CANNBot/msAgent 技能优化 Triton 算子", "files": {
            "vllm_ascend/ops/triton/attention.py": "# optimized attention kernel\n",
            "tuning_artifacts/aclnnFlashAttentionScore/comparison.md": "# simulated 1.20x operator comparison\n",
        }, "done": {"status": "done"}}},
        turn({"intent_type": "finish", "payload": {"reason": "算子阶段完成"}}),
        turn({"intent_type": "finish", "payload": {"reason": "收尾"}}),
    ]


def main() -> None:
    SIM_ROOT.mkdir(parents=True, exist_ok=True)
    if os.environ.get("RSI_SIM_TRACE"):
        trace_file = (SIM_ROOT / "trace-stack.log").open("w", encoding="utf-8")
        faulthandler.dump_traceback_later(10, repeat=True, file=trace_file)
    make_source_repo(SIM_ROOT / "source")
    (SIM_ROOT / "warmup.png").write_bytes(b"\x89PNG\r\n\x1a\n-simulated-image")
    for root, name in ((SIM_ROOT / "cannbot-skills", "triton-latency-optimizer"), (SIM_ROOT / "msagent", "ops-performance-tuning")):
        skill = root / "skills" / name
        skill.mkdir(parents=True, exist_ok=True)
        (skill / "SKILL.md").write_text(f"---\nname: {name}\n---\n", encoding="utf-8")

    cluster = Cluster(events=[])
    host = FakeHostExecutor(cluster)
    container = FakeContainerExecutor(cluster)
    container_module.make_executor = lambda cfg: container
    worktree_module.RemoteWorktreeManager = SimWorktreeManager

    cfg = Config({
        "session": {"name": "full-remote-simulation", "work_dir": str(SIM_ROOT / "run"), "budget_minutes": 360, "max_cycles": 1},
        "model": {"path": "/models/Qwen3-8B", "precision": "bf16", "tensor_parallel": 1},
        "framework": {"name": "vllm-ascend", "checkout": "/opt/vllm-ascend"},
        "hardware": {"npus": 1, "visible_devices": "0"},
        "executor": {"kind": "ssh", "ssh": {"host": "ascend-server.example.com", "user": "ascend", "remote_work_dir": "/work/rsi-exec"}},
        "container": {
            "enabled": True,
            "name": "rsi-vllm",
            "create_command": "create-container rsi-vllm",
            "exists_command": "exists-container rsi-vllm",
            "ready_command": "ready-container rsi-vllm",
            "auto_remove": False,
            "ssh": {"port": 2222, "user": "root", "password_env": "RSI_CONTAINER_SSH_PASSWORD"},
            "work_dir": "/work/rsi-exec",
        },
        "probe": {"kind": "auto"},
        "server": {
            "kind": "vllm",
            "command": "bash /work/rsi/deploy_vllm.sh",
            "launch_timeout_s": 5,
            "readiness": [
                {"name": "prefill", "url": "http://127.0.0.1:8000/health"},
                {"name": "decode", "url": "http://127.0.0.1:8001/health"},
                {"name": "routeserver", "url": "http://127.0.0.1:8002/health"},
            ],
        },
        "warmup": {
            "enabled": True,
            "requests": 3,
            "multimodal": True,
            "multimodal_requests": 1,
            "image_path": str(SIM_ROOT / "warmup.png"),
        },
        "evidence": {
            "log_paths": ["/work/logs/prefill.log", "/work/logs/decode.log", "/work/logs/routeserver.log"],
            "required": True,
        },
        "bench": {"kind": "mock"},
        "profile": {"enabled": True, "kind": "torch-npu", "analyse_timeout_s": 2},
        "objective": {"primary_metric": "output_tps", "accuracy": {"enabled": True, "kind": "mock"}},
        "agent": {"backend": "mock", "turn_timeout_s": 5},
        "cannbot": {"kernel_backend": "agent", "skills_root": str(SIM_ROOT / "cannbot-skills")},
        "msagent": {"skills_root": str(SIM_ROOT / "msagent")},
        "kernel": {
            "build_command": "bash build.sh",
            "package_command": "bash package.sh",
            "package_glob": "build_out/*.run",
            "correctness_command": "python3 tests/test_operator.py",
            "benchmark_command": "python3 benchmarks/operator_bench.py",
        },
        "measurement": {"round_cost_estimate_s": 1, "launch_cost_estimate_s": 1, "repeats": 2},
        "levers": {"source_patch": True, "kernel": True, "quantization": False, "speculative": False},
    })
    problems = cfg.validate()
    if problems:
        raise SystemExit("invalid simulation config: " + "; ".join(problems))

    coordinator = Coordinator(
        cfg,
        backend=MockBackend(planner_script()),
        executor=host,
        components={"bench": SimBenchRunner(cluster)},
    )
    original_launcher_start = coordinator._components
    # Let the coordinator build its real server launcher, then wrap server start so
    # the in-memory cluster knows which stack is being measured.
    def components_with_stack() -> None:
        original_launcher_start()
        launcher = coordinator.launcher
        if getattr(launcher, "_sim_wrapped", False):
            return
        original_start = launcher.start
        def start(stack_config: dict[str, Any], *, log_dir: str):
            cluster.current_stack = stack_config
            return original_start(stack_config, log_dir=log_dir)
        launcher.start = start
        launcher._sim_wrapped = True
    coordinator._components = components_with_stack  # type: ignore[method-assign]
    state = coordinator.run()

    summary = json.loads((Path(cfg.work_dir()) / "summary.json").read_text(encoding="utf-8"))
    timeline = ["# 端到端远端容器调优模拟", "", "**全部数字均为模拟数据，不代表真实昇腾性能。**", "", "## 执行时间线", ""]
    for index, (where, message) in enumerate(cluster.events, 1):
        timeline.append(f"{index}. **{where}**：{message}")
    timeline += [
        "",
        "## 模拟性能",
        "",
        f"- 基线：{summary['baseline']} output tokens/s",
        f"- 最终：{summary['final']} output tokens/s",
        f"- 模拟总收益：{summary['total_gain_pct']:+.2f}%",
        f"- 保留变更：{summary['kept_steps']} 个",
        f"- warm-up：文本 {cluster.warmup_text} 次，多模态 {cluster.warmup_mm} 次",
        f"- 组件日志：{', '.join(sorted(cluster.logs_seen))}",
        "",
        "真实协调器报告见同目录 `report.md`，结构化摘要见 `summary.json`。",
    ]
    (Path(cfg.work_dir()) / "simulation-timeline.md").write_text("\n".join(timeline) + "\n", encoding="utf-8")

    print("=== 端到端模拟时间线 ===")
    for index, (where, message) in enumerate(cluster.events, 1):
        print(f"{index:02d}. [{where}] {message}")
    print("\n=== 模拟结果 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n报告: {Path(cfg.work_dir()) / 'report.md'}")
    print(f"时间线: {Path(cfg.work_dir()) / 'simulation-timeline.md'}")


if __name__ == "__main__":
    main()
