"""Session configuration: a validated mapping with dotted-path access.

A target file (YAML or JSON) supplies only what differs from ``DEFAULTS``.
Every value the harness relies on has a default here, so the file stays small.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import copy

from .util import deep_merge, load_structured

# Serve arguments the agent may never change: they define *what* is measured,
# not *how* fast it runs. Keys are accepted in either CLI style.
PROTECTED_SERVE_ARGS = frozenset(
    {
        "model",
        "served_model_name",
        "served-model-name",
        "tokenizer",
        "host",
        "port",
        "api_key",
        "api-key",
        "revision",
        "download_dir",
        "download-dir",
    }
)

LEVER_NAMES = ("config", "source_patch", "kernel", "quantization", "speculative")

DEFAULTS: dict[str, Any] = {
    "session": {
        "name": None,  # default: "<model-dirname>@<hardware>", probed
        "work_dir": None,  # required
        "budget_minutes": 240,
        "max_cycles": 3,
    },
    "model": {"path": None, "precision": "bf16", "tensor_parallel": 1},
    "framework": {"name": "vllm-ascend", "version": None, "checkout": None},
    "hardware": {"type": None, "npus": 1, "visible_devices": None},
    "base": {"serve_args": {}, "additional_config": {}, "env": {}},
    "workload": {
        "dataset": "random",
        "input_len": 1024,
        "output_len": 256,
        "num_prompts": 200,
        "request_rate": "inf",
        "prefix_len": 0,
        "max_concurrency": None,
    },
    "slo": {
        "ttft_p99_ms": None,
        "tpot_p99_ms": None,
        "e2el_p99_ms": None,
        "ttft_p50_ms": None,
        "tpot_avg_ms": None,
        "min_qps_per_card": None,
    },
    "objective": {
        "primary_metric": "output_tps",  # output_tps | request_tps | request_goodput | qps_per_card | tpot_avg_ms
        "incremental_improvement": False,
        "min_round_qps_per_card": None,
        "accuracy": {
            "enabled": True,
            "kind": None,  # command | command-suite | mock
            "command": None,
            "commands": None,
            "tolerance": 0.05,
            "tolerances": {},
            "timeout_s": 7200,
            "skip_when_slo_fails": False,
        },
    },
    "measurement": {
        "warmup_rounds": 1,
        "repeats": 3,
        "noise_pct": 3.0,
        "keep_threshold_base_pct": 0.1,
        "implausible_gain_factor": 3.0,
        "round_cost_estimate_s": 600,
        "launch_cost_estimate_s": 300,
    },
    "levers": {
        "config": True,
        "source_patch": True,
        "kernel": True,
        "quantization": True,
        "speculative": True,
        "denylist": {"serve_args": [], "additional_config": [], "env": []},
        "allowlist": {"serve_args": None, "additional_config": None, "env": None},
    },
    "executor": {
        "kind": "local",  # local | ssh
        "ssh": {
            "host": None,
            "user": None,
            "port": 22,
            "key": None,
            "remote_work_dir": None,
            # Password authentication is enabled by naming an environment variable.
            # The value is read only by the SSH transport and never written to state/logs.
            "password_env": None,
            "host_key_check": True,
        },
    },
    "container": {
        "enabled": False,
        "name": None,
        "create_command": None,
        "exists_command": None,
        "reuse": True,
        "ready_command": None,
        "start_timeout_s": 300,
        "auto_remove": False,
        "cleanup_command": None,
        "ssh": {
            "host": None,  # default: executor.ssh.host
            "port": None,  # required when enabled
            "user": "root",
            "password_env": "RSI_CONTAINER_SSH_PASSWORD",
            "host_key_check": False,
        },
        "work_dir": "/tmp/rsi-ascend",
    },
    "server": {
        "kind": "vllm",  # vllm | mock
        "host": "127.0.0.1",
        "port": 8000,
        "health_path": "/health",
        "launch_timeout_s": 900,
        "command": "vllm serve",
        "profiler_config": '{"profiler":"torch","torch_profiler_dir":"./vllm_profile"}',
        # Optional PD component endpoints: [{name: prefill, url: "http://..."}, ...].
        "readiness": [],
        # Total devices used by the complete PD service; required for qps_per_card.
        "total_cards": None,
    },
    "bench": {
        "kind": "vllm-bench-serve",
        "command": None,
        "vllm_bench": "vllm bench serve",
        "timeout_s": 3600,
        "business_mm_script": "/data/rsi-ascend/scripts/business_mm_bench.py",
        "business_mm_requests": None,
        "business_mm_stage_metrics": False,
    },
    "profile": {"enabled": True, "kind": "torch-npu", "top_k": 15, "head_pct": 5.0, "analyse_timeout_s": 1800},
    "probe": {"kind": "auto"},  # auto | mock
    # PD separation: every component must be ready before warm-up or measurement.
    "warmup": {
        "enabled": True,
        "requests": 3,
        "multimodal": False,
        "multimodal_requests": 1,
        "prompt": "Hello, warm up the server.",
        "multimodal_prompt": "Describe this image briefly.",
        "image_path": None,
        "model": None,  # default: model.path
        "max_tokens": 16,
        "path": "/v1/chat/completions",
        "timeout_s": 120,
    },
    "evidence": {
        "log_paths": [],  # additional prefill/decode/routeserver log paths on the execution host
        "max_bytes_per_log": 1048576,
        "required": False,
    },
    "agent": {
        "backend": "dsh",  # dsh | claude-code | codex | mock
        "command": None,
        "model": None,
        "patch": None,  # optional extra DSH profile patch for a configured local model route
        "turn_timeout_s": 900,
        "planner_permission": "read-only",
        "specialist_permission": "workspace-write",
        "mock_script": None,  # path to a JSONL script of planner replies (backend=mock)
    },
    "cannbot": {
        "root": None,  # checkout of gitcode.com/cann/cannbot
        "skills_root": None,  # checkout of gitcode.com/cann/cannbot-skills
        "provider": "opencode",  # opencode | claude | codex
        "kernel_backend": "ops-perf-optimize",  # CANNBot first: ops-perf-optimize | triton-op-generator | agent | mock
        "target_soc": None,  # e.g. Ascend910B4; default: probed from the host
        # Full triton-op-generator Phase 0-7 integration.
        "install_plugin": True,  # project-local install only, never a global install
        "skip_dependency_repos": False,  # true skips cloning cannbot-knowledge (KB-degraded mode)
        "knowledge_root": None,  # optional existing cannbot-knowledge checkout
        "plugin_timeout_s": 7200,
        "metric_mode": "speedup",  # speedup | mfu
        "target_speedup": 1.05,
        "target_mfu": 60.0,
        "target_policy": "each_required_case",  # geometric_mean | each_required_case
        "single_launch_required": False,
    },
    "msagent": {
        "skills_root": None,  # checkout of gitcode.com/Ascend/msagent (26.2.0 or later)
        "skills": ["ops-performance-tuning", "msot-msopprof-operator-profiler"],
        "extra_skills": [],  # opt-in: op-mfu-profiler, mssanitizer-basic-usage, ...
    },
    "kernel": {
        # Trusted, project-specific direct-operator commands run by the specialist.
        # They are not serving commands and must not start vllm serve.
        "build_command": None,
        "correctness_command": None,
        "benchmark_command": None,
        "warmup": 3,
        "repeat": 20,
        # Existing NPU Triton kernel to optimize with the full CANNBot plugin.
        # May also be supplied per delegate_kernel intent as target_path.
        "target_path": None,
        # Remote build/package/install pipeline (analysis remains local).
        "package_command": None,
        "package_glob": None,  # e.g. "build_out/*.run"
        "install_command": None,  # placeholders: {package}, {install_root}, {worktree}
        "install_root": None,  # default: <remote_work_dir>/operator-env/<attempt_id>
        "activation_env": {},  # e.g. {"ASCEND_CUSTOM_OPP_PATH": "/work/operator-env/c1-001"}
        "allow_global_install": False,
        "uninstall_command": None,
        "step_timeout_s": 3600,
        "apply_to_source_patch": False,
    },
    "kg_tools": {
        "enabled": False,  # online Ascend KG retrieval is opt-in
        "root": None,  # checkout of gitcode.com/agent0/kg-tools
        "api_key_env": "ASCEND_KG_API_KEY",  # variable name only; the value is never read by the coordinator
    },
    "kb": {"path": None, "warm_start": True, "min_confidence": 0.85},  # default path: <work_dir>/recipe_kb.sqlite3
    "knowledge": {
        # Packaged Ascend references (operator self-evolution, evaluation bases, official toolchain).
        # They are method knowledge with sources; they never replace a coordinator measurement.
        "ascend": {"enabled": True, "max_entries": 4},
    },
    "hot_reload": {
        # Resident service with tiered hot updates (docs/hot-reload.md). Off by default: it needs the
        # in-process control service and engine-side capability registration on the execution host.
        "enabled": False,
        "endpoint_file": None,  # path on the execution host that the control service writes
        "token_env": "RSI_HOTSWAP_TOKEN",
        "modules": [],  # dotted modules that tier-2 may replace
        "rebuild_graphs": True,
        "timeout_s": 120.0,
    },
    "phases": {
        "shares_pct": {"prelude": 5, "framework": 45, "kernel": 35, "sweep": 5, "close": 5},
        "min_cycle_remainder_minutes": None,  # None: min(3 h, 15% of the budget)
        "dry_rounds": 5,
        "max_no_gain_cycles": 2,
        "head_pct": 5.0,
        "max_carried_steps": 2,
        "max_agent_failures": 3,
        "max_empty_turns": 3,
        "enablement_max_attempts": 3,
    },
    "sweep": {
        "enabled": False,
        "points": [],  # e.g. [{max_concurrency: 8}, {max_concurrency: 64}]
    },
}


class ConfigError(Exception):
    """A target file is missing a required value or has an invalid one."""


class Config:
    """Read-only view over a nested mapping with dotted-path lookup."""

    def __init__(self, data: dict | None = None, source: Path | str | None = None) -> None:
        self._data: dict = deep_merge(copy.deepcopy(DEFAULTS), data or {})
        self.source = Path(source) if source else None

    def get(self, path: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return default if node is None else node

    def section(self, name: str) -> dict:
        value = self._data.get(name, {})
        return dict(value) if isinstance(value, dict) else {}

    @property
    def data(self) -> dict:
        return self._data

    def require(self, path: str) -> Any:
        value = self.get(path)
        if value is None or value == "":
            raise ConfigError(f"target file is missing required value `{path}`")
        return value

    def validate(self) -> list[str]:
        problems: list[str] = []
        for path in ("model.path", "session.work_dir"):
            try:
                self.require(path)
            except ConfigError as exc:
                problems.append(str(exc))
        metric = self.get("objective.primary_metric")
        if metric not in ("output_tps", "request_tps", "request_goodput", "qps_per_card", "tpot_avg_ms"):
            problems.append(f"objective.primary_metric `{metric}` is not one of output_tps, request_tps, request_goodput, qps_per_card, tpot_avg_ms")
        commands = self.get("evidence.identity_commands", {})
        if not isinstance(commands, dict) or not all(isinstance(v, str) and v.strip() for v in commands.values()):
            problems.append("evidence.identity_commands must map component names to digest commands")
        if self.get("profile.decode_replay_decision") and (
            self.get("objective.primary_metric") != "tpot_avg_ms" or not self.get("objective.incremental_improvement")
        ):
            problems.append("decode replay routing requires incremental tuning with primary metric tpot_avg_ms")
        floor = self.get("objective.min_round_qps_per_card")
        if floor is not None:
            if type(floor) not in (int, float) or not 0 < floor < float("inf"):
                problems.append("objective.min_round_qps_per_card must be a positive finite number")
            if not self.get("objective.incremental_improvement") or not self.get("server.total_cards"):
                problems.append("min_round_qps_per_card requires incremental_improvement and server.total_cards")
        if int(self.get("measurement.repeats", 0)) < 1:
            problems.append("measurement.repeats must be at least 1")
        if int(self.get("session.budget_minutes", 0)) <= 0:
            problems.append("session.budget_minutes must be positive")
        if self.get("executor.kind") not in ("local", "ssh"):
            problems.append("executor.kind must be `local` or `ssh`")
        if self.get("executor.kind") == "ssh" and not self.get("executor.ssh.host"):
            problems.append("executor.kind is `ssh` but executor.ssh.host is not set")
        if self.get("executor.kind") == "ssh":
            if not self.get("executor.ssh.remote_work_dir"):
                problems.append("executor.kind is `ssh` but executor.ssh.remote_work_dir is not set")
            if self.get("levers.source_patch") or self.get("levers.kernel"):
                if self.get("cannbot.kernel_backend") != "agent":
                    problems.append("analysis-local SSH kernel work requires cannbot.kernel_backend=agent; full CANNBot agent workflows must not analyze on the remote host")
                if not self.get("framework.checkout"):
                    problems.append("source patches and kernel work over SSH require framework.checkout to name the remote git checkout")
        password_env = self.get("executor.ssh.password_env")
        if password_env is not None and (not str(password_env).isidentifier() or str(password_env).upper() != str(password_env)):
            problems.append("executor.ssh.password_env must be an uppercase environment-variable name")
        if self.get("container.enabled"):
            if self.get("executor.kind") != "ssh":
                problems.append("container.enabled=true requires executor.kind=ssh to the Ascend host")
            if not self.get("container.create_command"):
                problems.append("container.enabled=true requires container.create_command")
            if not self.get("container.ssh.port"):
                problems.append("container.enabled=true requires container.ssh.port")
            container_key = str(self.get("container.ssh.password_env", ""))
            if not container_key.isidentifier() or container_key.upper() != container_key:
                problems.append("container.ssh.password_env must be an uppercase environment-variable name")
            if self.get("container.auto_remove") and not self.get("container.cleanup_command"):
                problems.append("container.auto_remove=true requires container.cleanup_command")
        if self.get("agent.backend") not in ("dsh", "claude-code", "codex", "mock"):
            problems.append("agent.backend must be one of dsh, claude-code, codex, mock")
        if self.get("server.kind") not in ("vllm", "mock"):
            problems.append("server.kind must be one of vllm, mock")
        if self.get("bench.kind") not in ("vllm-bench-serve", "aisbench", "business-mm", "mock"):
            problems.append("bench.kind must be one of vllm-bench-serve, aisbench, business-mm, mock")
        if self.get("bench.kind") == "business-mm" and not self.get("bench.business_mm_requests"):
            problems.append("bench.kind=business-mm requires bench.business_mm_requests")
        if self.get("objective.primary_metric") == "qps_per_card" and not self.get("server.total_cards"):
            problems.append("objective.primary_metric=qps_per_card requires server.total_cards")
        if self.get("profile.kind") not in ("torch-npu", "pd-torch-npu", "mock"):
            problems.append("profile.kind must be one of torch-npu, pd-torch-npu, mock")
        if self.get("profile.kind") == "pd-torch-npu":
            if self.get("executor.kind") != "ssh" or self.get("bench.kind") != "business-mm":
                problems.append("pd-torch-npu requires SSH and a business-mm workload")
            if not self.get("profile.pd_container"):
                problems.append("pd-torch-npu requires profile.pd_container")
        if self.get("probe.kind") not in ("auto", "mock"):
            problems.append("probe.kind must be one of auto, mock")
        if self.get("levers.kernel") and self.get("cannbot.kernel_backend") not in (
            "agent",
            "ops-perf-optimize",
            "triton-op-generator",
            "mock",
        ):
            problems.append("cannbot.kernel_backend must be one of agent, ops-perf-optimize, triton-op-generator, mock")
        if self.get("levers.kernel") and self.get("cannbot.kernel_backend") == "ops-perf-optimize" and not self.get("cannbot.root"):
            problems.append(
                "cannbot.kernel_backend is ops-perf-optimize but cannbot.root must point to "
                "a checkout of gitcode.com/cann/cannbot"
            )
        if self.get("levers.kernel") and self.get("cannbot.kernel_backend") == "triton-op-generator":
            if not self.get("cannbot.root"):
                problems.append("the full triton-op-generator plugin requires cannbot.root")
            if self.get("executor.kind") != "local":
                problems.append("the full triton-op-generator plugin currently requires executor.kind=local")
            if self.get("cannbot.provider") not in ("opencode", "claude", "codex"):
                problems.append("cannbot.provider must be opencode, claude or codex for the full Triton plugin")
            if self.get("cannbot.metric_mode") not in ("speedup", "mfu"):
                problems.append("cannbot.metric_mode must be speedup or mfu")
            if self.get("cannbot.target_policy") not in ("geometric_mean", "each_required_case"):
                problems.append("cannbot.target_policy must be geometric_mean or each_required_case")
            if float(self.get("cannbot.plugin_timeout_s", 0)) <= 0:
                problems.append("cannbot.plugin_timeout_s must be positive")
        if self.get("kg_tools.enabled") and not self.get("kg_tools.root"):
            problems.append("kg_tools.enabled is true but kg_tools.root must point to a checkout of gitcode.com/agent0/kg-tools")
        key_env = str(self.get("kg_tools.api_key_env", ""))
        if not key_env or not key_env.isidentifier() or key_env.upper() != key_env:
            problems.append("kg_tools.api_key_env must be an uppercase environment-variable name")
        extra_skills = {str(x) for x in (self.get("msagent.extra_skills") or [])}
        allowed_extra = {"op-mfu-profiler", "op-mfu-calculator", "mssanitizer-basic-usage", "msdebug-basic-usage"}
        if extra_skills - allowed_extra:
            problems.append(f"msagent.extra_skills contains unsupported names: {sorted(extra_skills - allowed_extra)}")
        for command_key in ("build_command", "correctness_command", "benchmark_command"):
            command = self.get(f"kernel.{command_key}")
            if command is not None and (not isinstance(command, str) or not command.strip()):
                problems.append(f"kernel.{command_key} must be null or a non-empty command string")
        if self.get("kernel.allow_global_install") and not self.get("kernel.uninstall_command"):
            problems.append("kernel.allow_global_install=true requires kernel.uninstall_command for rollback")
        if self.get("warmup.multimodal") and not self.get("warmup.image_path"):
            problems.append("warmup.multimodal=true requires warmup.image_path")
        for endpoint in self.get("server.readiness") or []:
            if not isinstance(endpoint, dict) or not endpoint.get("name") or not endpoint.get("url"):
                problems.append("every server.readiness entry needs non-empty name and url")
        return problems

    def work_dir(self) -> Path:
        return Path(self.require("session.work_dir")).expanduser().resolve()


def load_config(path: Path | str) -> Config:
    """Load a target file (``.yaml``/``.yml``/``.json``) over the defaults and validate it."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"target file not found: {path}")
    config = Config(load_structured(path), source=path)
    problems = config.validate()
    if problems:
        raise ConfigError("invalid target file:\n  - " + "\n  - ".join(problems))
    return config
