"""The coordinator: runs the phase machine, executes intents and owns every measurement.

The coordinator is the only writer of session state and the only caller of the
benchmark. The planner proposes; the coordinator disposes.
"""

from __future__ import annotations

import time
import hashlib
import json
import math
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .agents.base import AgentBackend, make_backend
from .config import Config
from .intents import Intent, harvest_intents
from .kernel_bridge import KernelTask, make_kernel_bridge, preserve_kernel_artifacts
from .measurement import (
    Decision,
    Measurer,
    accuracy_suite_benchmarks,
    accuracy_suite_problem,
    decide,
    gain_pct,
    keep_threshold_pct,
)
from .phases import (
    after_framework,
    after_kernel,
    carried_steps,
    directions_dry,
    framework_exit,
    should_open_new_cycle,
)
from .policy import PolicyEngine
from .mtp_trial import DEPTH_ENV, choose_depth, verification
from .profiler import pd_stage_evidence
from .prompt import build_prompt, load_prompt, system_prompt
from .stack import stack_config_at
from .state import KEEP, REVERT, STACK, AttemptRecord, EventLog, MeasurementRecord, SessionState, StackStep
from .time_budget import Budget
from .util import fingerprint, sha256_hex, short, utcnow
from .worktree import (
    WorktreeError,
    apply_patch as apply_worktree_patch,
    checkout_root,
    create_worktree,
    patch_problems,
    remove_worktree,
    source_checkout_available,
    worktree_diff,
)

MAX_INTENTS_PER_TURN = 3


class CoordinatorError(Exception):
    """The session cannot run with this target file or environment."""


class Coordinator:
    def __init__(
        self,
        cfg: Config,
        *,
        backend: AgentBackend | None = None,
        executor: Any = None,
        resume: bool = True,
        components: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.work_dir = cfg.work_dir()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.work_dir / "state.json"
        self.log = EventLog(self.work_dir / "events.jsonl")
        self.components: dict[str, Any] = dict(components or {})
        self._comps_ready = False
        self.last_launch_failure = ""
        self._remote_records: dict[str, Any] = {}
        self._remote_manager_instance: Any = None
        self._container_manager: Any = None
        self._host_executor: Any = None

        if self.state_path.exists():
            if not resume:
                raise CoordinatorError(f"{self.state_path} already exists; pass --resume to continue that session or choose another work_dir")
            saved = self.state_path.read_bytes()
            self._loaded_state_digest = hashlib.sha256(saved).digest()
            self.state = SessionState.from_dict(json.loads(saved))
        else:
            self._loaded_state_digest = None
            self.state = SessionState(
                session_id=str(cfg.get("session.name") or self._default_session_id()),
                created_unix=utcnow(),
                budget_minutes=int(cfg.get("session.budget_minutes", 60)),
            )
        # Store declared inputs independently of runtime digests observed during measurement.
        contract = {
            key: fingerprint(cfg.get(key))
            for key in ("model", "hardware", "base", "workload", "bench", "slo", "objective",
                        "server.command", "server.total_cards", "container.create_command", "framework.version",
                        "evidence.identity_commands")
        }
        self.decode_decision = None
        self.probe_bundle = None
        decision_path = cfg.get("profile.decode_replay_decision")
        if decision_path:
            path = Path(decision_path)
            if not path.is_absolute() and cfg.source:
                path = cfg.source.parent / path
            try:
                self.decode_decision = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError) as exc:
                raise CoordinatorError(f"unable to read decode replay decision at {path}: {exc}") from exc
            if not isinstance(self.decode_decision, dict) or not isinstance(self.decode_decision.get("business"), dict):
                raise CoordinatorError("decode replay decision is missing its measured business reference")
            required = {"model", "fixture_sha256", "kernel_sha256", "physical_cards"}
            if not required.issubset(self.decode_decision["business"]) or "median_of_ranks" not in self.decode_decision:
                raise CoordinatorError("decode replay decision lacks the measured control identity or rank timings")
            if self.decode_decision.get("priority") not in ("expert_gemm", "communication_overlap", "mtp"):
                raise CoordinatorError("automatic decode kernel routing requires an expert, communication or MTP decision")
            if "callsite_contract" in self.decode_decision:
                self.probe_bundle = path.resolve().parent
                self._verify_probe_bundle()
            contract["decode_decision"] = fingerprint(self.decode_decision)
        previous = self.state.memory.get("target_contract")
        if previous and contract != previous:
            changed = ", ".join(sorted(key for key in contract.keys() | previous.keys() if contract.get(key) != previous.get(key)))
            raise CoordinatorError(f"measurement target changed ({changed}); use a new session work_dir")
        if previous or not self.state_path.exists():
            self.state.memory["target_contract"] = contract
        self.budget = Budget(cfg, self.state)
        self.policy = PolicyEngine(cfg)
        self._backend = backend
        self._executor = executor
        self._system_prompt: str | None = None

    # ----- construction helpers -----------------------------------------------------
    def _default_session_id(self) -> str:
        model = Path(str(self.cfg.get("model.path", "model"))).name
        hardware = self.cfg.get("hardware.type") or "ascend"
        return f"{model}-{hardware}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"

    def _components(self) -> None:
        if self._comps_ready:
            return
        from .accuracy import make_accuracy_runner
        from .bench import make_bench_runner
        from .executor import make_executor
        from .profiler import make_profiler
        from .server import make_server_launcher

        if self._container_manager is None:
            self.executor = self._executor or self.components.get("executor") or make_executor(self.cfg)
        self.backend = self._backend or self.components.get("backend") or make_backend(self.cfg)
        self.bench = self.components.get("bench") or make_bench_runner(self.cfg, self.executor)
        self.accuracy = self.components.get("accuracy", KeyError) if "accuracy" in self.components else make_accuracy_runner(self.cfg, self.executor)
        if isinstance(self.accuracy, KeyError):
            self.accuracy = None
        self.launcher = self.components.get("launcher") or make_server_launcher(self.cfg, self.executor)
        self.profiler = self.components.get("profiler", KeyError) if "profiler" in self.components else make_profiler(self.cfg, self.executor)
        if isinstance(self.profiler, KeyError):
            self.profiler = None
        self.kernel_bridge = self.components.get("kernel_bridge") or make_kernel_bridge(self.cfg, self.backend, self.executor)
        self.measurer = self.components.get("measurer") or Measurer(
            self.cfg, self.executor, bench=self.bench, accuracy=self.accuracy, launcher=self.launcher, log=self._on_log
        )
        self._comps_ready = True

    def _on_log(self, event: str, **fields: Any) -> None:
        self.log.append(event, **fields)
        if event == "server_launch_failed":
            self.last_launch_failure = str(fields.get("log_tail", ""))[-4000:]

    def _setup_container(self) -> None:
        """Create or reuse the configured container, then execute everything inside it."""
        if not self.cfg.get("container.enabled", False):
            return
        if self._container_manager is not None:
            return
        try:
            from .container import ContainerManager

            self._components()
            self._host_executor = self.executor
            manager = ContainerManager(self.cfg, self.executor)
            container_executor, info = manager.start()
            self._container_manager = manager
            self.executor = container_executor
            self._comps_ready = False
            self._components()
            if info is not None:
                self.state.host["container"] = {
                    "name": info.name,
                    "host": info.host,
                    "port": info.port,
                    "user": info.user,
                    "work_dir": info.work_dir,
                }
            self.log.append("container_ready", name=info.name if info else None, port=info.port if info else None)
        except Exception as exc:  # noqa: BLE001 - startup diagnostics become a concise session error
            raise CoordinatorError(f"container setup failed: {exc}") from exc

    def check(self) -> list[str]:
        """Problems that stop the session before it starts."""
        self._setup_container()
        self._components()
        problems = list(self.backend.check())
        if self.cfg.get("levers.source_patch") and not source_checkout_available(self.cfg):
            # Not fatal: source patches and kernel work are simply denied until a checkout is configured.
            self.log.append(
                "warning", message="levers.source_patch is enabled but framework.checkout is not a git checkout; source and kernel intents will be denied"
            )
        return problems

    # ----- helpers -------------------------------------------------------------------
    def _metric(self) -> str:
        return str(self.cfg.get("objective.primary_metric", "output_tps"))

    def _out_dir(self, label: str) -> str:
        path = self.work_dir / "measurements" / label
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    def _remote_manager(self) -> Any:
        if self._remote_manager_instance is None:
            from .remote_worktree import RemoteWorktreeManager

            self._remote_manager_instance = RemoteWorktreeManager(self.cfg, self.executor, self.work_dir)
        return self._remote_manager_instance

    def _create_task_worktree(self, attempt_id: str) -> tuple[Path, Any | None]:
        """Create the local analysis worktree and, for SSH, its remote execution twin."""
        record = None
        if self.executor.kind == "ssh":
            record = self._remote_manager().create(session_id=self.state.session_id, attempt_id=attempt_id)
            local = record.local_path
            self._remote_records[str(local)] = record
        else:
            local = create_worktree(self.cfg, self.state, attempt_id=attempt_id, work_dir=self.work_dir)
        if self.cfg.get("objective.incremental_improvement", False):
            parent = next((step.change["worktree"] for step in reversed(self.state.stack) if step.change.get("worktree")), None)
            if parent:
                try:
                    apply_worktree_patch(local, worktree_diff(Path(parent)))
                except (WorktreeError, OSError):
                    self._remove_task_worktree(local, record)
                    raise
        return local, record

    def _remove_task_worktree(self, local_path: Path, remote_record: Any | None = None) -> None:
        """Remove both sides of a task worktree; never confuse local and remote paths."""
        if self.executor.kind == "ssh":
            record = remote_record or self._remote_records.get(str(local_path))
            if record is not None:
                self._remote_manager().remove(record)
                self._remote_records.pop(str(local_path), None)
                return
            # A creation failure can leave only the local side; use the mirror config.
            remove_worktree(self._remote_manager().local_config(), local_path)
            return
        remove_worktree(self.cfg, local_path)

    def _revert_step(self, step: StackStep) -> None:
        """Rollback an operator installation, then remove local and remote source state."""
        change = step.change
        if self.executor.kind == "ssh" and change.get("operator_install_root"):
            from .remote_operator import RemoteOperatorPipeline

            RemoteOperatorPipeline(self.cfg, self.executor).rollback(
                worktree=str(change.get("remote_worktree") or ""),
                attempt_id=str(change.get("attempt") or step.name),
                install_root=change.get("operator_install_root"),
            )
        record = self._remote_records.get(str(change.get("worktree")))
        if record is None and change.get("remote_worktree"):
            from .remote_worktree import RemoteWorktree

            record = RemoteWorktree(
                local_path=Path(str(change["worktree"])),
                remote_path=str(change["remote_worktree"]),
                branch=str(change.get("branch", "")),
                base_commit=str(change.get("base_commit", "")),
            )
        self._remove_task_worktree(Path(str(change["worktree"])), record)

    def _save(self) -> None:
        self.budget.tick()
        self.state.save(self.state_path)
        if self.decode_decision:
            self._loaded_state_digest = hashlib.sha256(self.state_path.read_bytes()).digest()

    def _enter(self, phase: str, reason: str) -> None:
        self.budget.tick()
        self.state.enter_phase(phase, reason)
        self.budget.grant_phase(phase)
        self.log.append("phase_enter", phase=phase, reason=reason, cycle=self.state.cycle, elapsed_min=round(self.state.elapsed_charged_sec / 60, 1))
        self._save()

    def _record(
        self,
        intent: Intent | None,
        *,
        status: str,
        reason: str,
        name: str | None = None,
        lever: str | None = None,
        gain_pct: float | None = None,
        rule: str | None = None,
        fp: str | None = None,
        candidate: Any = None,
    ) -> AttemptRecord:
        given = name or (intent.payload.get("name") if intent is not None else None)
        attempt = AttemptRecord(
            id=self.state.next_attempt_id(),
            cycle=self.state.cycle,
            phase=self.state.phase,
            intent_type=intent.type if intent else "-",
            name=str(given) if given else (intent.describe() if intent else "-"),
            status=status,
            reason=reason,
            lever=lever if lever is not None else (intent.lever if intent else None),
            gain_pct=gain_pct,
            rule=rule,
            fingerprint=fp,
            candidate=candidate,
        )
        self.state.record(attempt)
        return attempt

    def _observe(self, attempt: AttemptRecord, record: Any = None) -> None:
        fields: dict[str, Any] = {
            "attempt": attempt.id,
            "name": attempt.name,
            "status": attempt.status,
            "reason": attempt.reason,
            "gain_pct": None if attempt.gain_pct is None else round(attempt.gain_pct, 3),
        }
        if record is not None:
            fields["metrics"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in record.median.items()}
            fields["slo_ok"] = record.slo_ok
            fields["accuracy"] = record.accuracy
            fields["accuracy_details"] = record.accuracy_details
            if record.error:
                fields["error"] = record.error
        self.state.post("measurement" if record is not None else "attempt", **fields)
        if record is not None and record.error and self.last_launch_failure:
            self.state.post("launch_failed", attempt=attempt.id, log_tail=self.last_launch_failure[-3000:])
            self.last_launch_failure = ""

    def _bump_since_keep(self, lever: str | None, kept: bool) -> None:
        if not lever:
            return
        if kept:
            self.state.counters[f"since_keep_{lever}"] = 0
        else:
            self.state.bump(f"since_keep_{lever}")

    # ----- the session ------------------------------------------------------------------
    def run(self) -> SessionState:
        if not self.decode_decision:
            return self._run_session()
        # A crashed process releases the SQLite writer lock, including on Windows.
        lock = sqlite3.connect(self.work_dir / "decode-writer.sqlite3", timeout=0)
        try:
            try:
                lock.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                raise CoordinatorError("cannot acquire exclusive decode session writer") from exc
            current = hashlib.sha256(self.state_path.read_bytes()).digest() if self.state_path.exists() else None
            if current != self._loaded_state_digest:
                raise CoordinatorError("decode session advanced since load; reopen the current state")
            return self._run_session()
        finally:
            lock.close()

    def _run_session(self) -> SessionState:
        problems = self.check()
        if problems:
            raise CoordinatorError("session cannot start:\n  - " + "\n  - ".join(problems))
        if self.decode_decision and self.state.phase == "KERNEL" and self.state.stop_reason == "interrupted by user":
            self.state.stop_reason = None
        self.log.append("session_start", session_id=self.state.session_id, phase=self.state.phase, cycle=self.state.cycle)
        try:
            while True:
                self.budget.tick()
                phase = self.state.phase
                if phase == "PRELUDE":
                    self._prelude()
                elif phase == "ENABLEMENT":
                    self._enablement()
                elif phase == "FRAMEWORK":
                    self._framework()
                elif phase == "KERNEL":
                    self._kernel()
                elif phase == "SWEEP":
                    self._sweep()
                elif phase == "CYCLE_END":
                    self._cycle_end()
                elif phase == "CLOSE":
                    self._close()
                    break
                else:  # pragma: no cover - state files are written by this class
                    raise CoordinatorError(f"unknown phase {phase} in {self.state_path}")
                self._save()
        except KeyboardInterrupt:
            self.state.stop_reason = "interrupted by user"
            self._save()
            raise
        return self.state

    # ----- PRELUDE ----------------------------------------------------------------------
    def _prelude(self) -> None:
        state, cfg = self.state, self.cfg
        if not state.identity:
            from .probe import probe_host

            host = self.components.get("probe") or probe_host(cfg, self.executor)
            container_info = state.host.get("container")
            state.host = dict(host)
            if container_info is not None:
                state.host["container"] = container_info
            state.identity = {
                "model": str(cfg.get("model.path")),
                "hardware": str(cfg.get("hardware.type") or host.get("hardware_type") or "unknown"),
                "framework": str(cfg.get("framework.name", "vllm-ascend")),
                "model_type": str(host.get("model_type") or "unknown"),
                "architecture": str(host.get("architecture") or "unknown"),
                "framework_version": str(cfg.get("framework.version") or host.get("vllm_ascend_version") or "unknown"),
                "precision": str(cfg.get("model.precision", "bf16")),
            }
            state.post("host_probed", host={k: v for k, v in host.items() if k != "raw"})
        kb = self._kb()
        if kb is not None and state.kb_hit is None:
            from .recipe_kb import RecipeIdentity

            hit = kb.lookup(RecipeIdentity(**state.identity), min_confidence=float(cfg.get("kb.min_confidence", 0.85)))
            # Lessons survive failed sessions. Warm replay separately requires a measured config.
            if hit is not None:
                lessons = []
                for kind, items in (
                    ("worked", hit.recipe.what_worked),
                    ("failed", hit.recipe.what_failed),
                    ("pitfall", hit.recipe.pitfalls),
                    ("gap", hit.recipe.remaining_gaps),
                ):
                    lessons.extend({"kind": kind, "text": item.text, "gain_pct": item.gain_pct} for item in items)
                state.kb_hit = {
                    "confidence": hit.confidence,
                    "dropped_fields": list(hit.dropped_fields),
                    "metric_name": hit.recipe.metric_name,
                    "best_metric": hit.recipe.best_metric,
                    "best_config": hit.recipe.best_config,
                    "lessons": lessons,
                }
                state.post("kb_hit", confidence=hit.confidence, dropped_fields=list(hit.dropped_fields))
            else:
                state.kb_hit = {}
        if kb is not None and state.identity and not state.counter("kb_registered"):
            from .recipe_kb import RecipeIdentity

            try:
                kb.register_session(RecipeIdentity(**state.identity), session_id=state.session_id)
                state.counters["kb_registered"] = 1
            except Exception as exc:  # noqa: BLE001 - a broken knowledge base must not stop a session
                self.log.append("kb_unavailable", error=str(exc))
        if state.baseline is None:
            self._baseline()
        baseline_ok = state.current_metric is not None
        if not baseline_ok and accuracy_suite_benchmarks(cfg):
            baseline = state.baseline_record
            state.stop_reason = f"accuracy suite requires a valid stock baseline: {baseline.error if baseline and baseline.error else 'missing stock measurements'}"
        if baseline_ok and not state.counter("warm_replay_done"):
            self._warm_replay()
        if baseline_ok and self.decode_decision is None and self.profiler is not None and state.profile is None:
            self._profile()
        if state.stop_reason:
            self._enter("CLOSE", f"stop requested: {state.stop_reason}")
        elif state.current_metric is not None:
            self._enter("FRAMEWORK", f"baseline anchored at {state.current_metric:.2f} {self._metric()}")
        elif state.counter("baseline_failures") >= int(cfg.get("phases.enablement_max_attempts", 3)):
            state.stop_reason = "the stock configuration never produced a working measurement"
            self._enter("CLOSE", state.stop_reason)
        else:
            self._enter("ENABLEMENT", "the stock configuration did not produce a working measurement")

    def _kb(self) -> Any:
        if "kb" in self.components:
            return self.components["kb"]
        path = self.cfg.get("kb.path") or str(self.work_dir / "recipe_kb.sqlite3")
        try:
            from .recipe_kb import RecipeKB

            return RecipeKB(path, metric=self._metric())
        except Exception as exc:  # noqa: BLE001 - a broken knowledge base must not stop a session
            self.log.append("kb_unavailable", error=str(exc))
            return None

    def _baseline(self) -> None:
        state = self.state
        record = self.measurer.measure(stack_config_at(state, self.cfg), "baseline", needs_accuracy=True, out_dir=self._out_dir("baseline"))
        state.baseline = asdict(record)
        self._update_round_cost(record)
        value = record.primary(self._metric())
        suite_problem = accuracy_suite_problem(self.cfg, record.accuracy_details, record.accuracy_details, required=True)
        if suite_problem and not record.error:
            record.error = suite_problem
            state.baseline = asdict(record)
        if record.error or value is None or value <= 0:
            state.bump("baseline_failures")
            if self.last_launch_failure:
                state.post("launch_failed", attempt="baseline", log_tail=self.last_launch_failure[-3000:])
                self.last_launch_failure = ""
            state.post("measurement", name="baseline", status="ERROR", reason=record.error or "no primary metric", metrics={})
            return
        state.current_metric = value
        state.current_record = asdict(record)
        if record.accuracy is not None:
            state.baseline_accuracy = record.accuracy
        if record.accuracy_details is not None:
            state.baseline_accuracy_details = record.accuracy_details
            state.current_accuracy_details = record.accuracy_details
        state.counters["cycle_start_metric"] = value
        state.post("measurement", name="baseline", status="INFO", reason="stock baseline measured", metrics={k: round(v, 3) for k, v in record.median.items() if isinstance(v, (int, float))})

    def _update_round_cost(self, record: Any) -> None:
        costs = self.state.counters
        costs["measurement_runs"] = costs.get("measurement_runs", 0) + 1
        costs["measurement_seconds"] = costs.get("measurement_seconds", 0.0) + record.duration_s
        durations = [r.get("duration_s") for r in record.rounds if isinstance(r.get("duration_s"), (int, float))]
        if durations:
            self.state.counters["measured_round_s"] = max(durations)

    def _warm_replay(self) -> None:
        """Coordinator-owned: replay the best configuration an earlier session proved, and measure it here."""
        state = self.state
        hit = state.kb_hit or {}
        best = hit.get("best_config")
        state.counters["warm_replay_done"] = 1
        if not self.cfg.get("kb.warm_start", True) or not isinstance(best, dict):
            return
        from .intents import cli_key

        candidate = {
            "serve_args": {cli_key(k): v for k, v in (best.get("serve_args") or {}).items()},
            "additional_config": dict(best.get("additional_config") or {}),
            "env": dict(best.get("env") or {}),
        }
        change = {"set_args": dict(candidate["serve_args"]), "set_additional": dict(candidate["additional_config"]), "set_env": dict(candidate["env"])}
        self._judge(
            None,
            name="warm-replay",
            lever="config",
            change=change,
            candidate=candidate,
            reason_hint="replayed from the knowledge base",
            needs_accuracy=True,
        )

    def _profile(self) -> None:
        state = self.state
        if self.profiler is None:
            return
        stack = stack_config_at(state, self.cfg)
        measured_stack_fp = fingerprint(stack)
        pd_profile = self.cfg.get("profile.kind") == "pd-torch-npu"
        label = f"profile-pd-{time.time_ns()}" if pd_profile else "profile"
        local_dir = self._out_dir(label)
        profile_dir = self.executor.execution_dir(local_dir)
        if pd_profile:
            stack["env"] = {**stack.get("env", {}), "RSI_PD_TORCH_PROFILE_ROOT": profile_dir}
        try:
            handle = self.launcher.start(stack, log_dir=profile_dir)
        except Exception as exc:  # noqa: BLE001 - profiling is optional evidence
            self.state.post("profile_failed", error=str(exc)[-1500:])
            return
        try:
            workload = None
            if self.cfg.get("bench.kind") == "business-mm":
                from .bench import BusinessMmBenchRunner

                workload = BusinessMmBenchRunner(self.cfg, self.executor).command("profile", profile_dir)
            elif self.cfg.get("bench.kind") != "mock":
                from .bench import make_bench_runner, render_vllm_bench_command

                short_cfg = Config({**self.cfg.data, "workload": {**self.cfg.section("workload"), "num_prompts": 32}})
                workload = render_vllm_bench_command(short_cfg, label="profile", out_dir=profile_dir)
            summary = self.profiler.capture(url_base=handle.url_base, out_dir=profile_dir, workload_command=workload)
        except Exception as exc:  # noqa: BLE001 - profiling is optional evidence
            self.state.post("profile_failed", error=str(exc)[-1500:])
            return
        finally:
            handle.stop()
            try:
                from .evidence import LogCollector

                log_summary = LogCollector(self.cfg, self.executor).collect(local_dir=local_dir, primary_log=handle.log_path)
                self.log.append("profile_logs", collected=log_summary.get("collected"), failed=log_summary.get("failed"))
            except RuntimeError as exc:
                self.state.post("profile_failed", error=str(exc)[-1500:])
                return
        summary["stack_fingerprint"] = measured_stack_fp
        state.profile = summary
        heads = [{k: row[k] for k in ("name", "pct", "priority", "role") if k in row} for row in (summary.get("heads") or [])]
        self.log.append("profile_captured", source=summary.get("source"), heads=len(heads))
        state.post("profile_ready", source=summary.get("source"), heads=heads)

    # ----- turn pump ----------------------------------------------------------------------
    def _system(self) -> str:
        if self._system_prompt is None:
            self._system_prompt = system_prompt(self.cfg)
        return self._system_prompt

    def _phase_exit(self) -> str | None:
        state, budget = self.state, self.budget
        phase = state.phase
        if state.stop_reason:
            return f"stop requested: {state.stop_reason}"
        if phase == "ENABLEMENT":
            if state.current_metric is not None:
                return "a working configuration was established"
            limit = int(self.cfg.get("phases.enablement_max_attempts", 3))
            if state.counter("enablement_attempts") >= limit:
                state.stop_reason = f"no working configuration after {limit} attempts"
                return state.stop_reason
            if state.counter("finish_requested"):
                return "planner reports no configuration can make the server run"
            if state.counter("agent_failures") >= int(self.cfg.get("phases.max_agent_failures", 3)):
                return "planner backend failed repeatedly"
            if state.counter("empty_turns") >= int(self.cfg.get("phases.max_empty_turns", 3)):
                return "planner produced no valid intents repeatedly"
        elif phase == "FRAMEWORK":
            return framework_exit(state, self.cfg, budget)
        elif phase == "KERNEL":
            if state.counter("finish_requested"):
                return "planner reports no kernel worth delegating"
            if state.counter("kernel_task_settled"):
                return "kernel task settled"
            if budget.remaining_phase_s() <= 0:
                return "kernel time budget spent"
            if state.counter("agent_failures") >= int(self.cfg.get("phases.max_agent_failures", 3)):
                return "planner backend failed repeatedly"
            if state.counter("empty_turns") >= int(self.cfg.get("phases.max_empty_turns", 3)):
                return "planner produced no valid intents repeatedly"
        return None

    def _pump(self) -> str:
        """Run planner turns until the current phase should end; return the reason."""
        state = self.state
        while True:
            self.budget.tick()
            reason = self._phase_exit()
            if reason:
                return reason
            inbox = state.drain_inbox()
            prompt = build_prompt(state, self.cfg, self.budget, inbox)
            started = time.time()
            reply = self.backend.run_turn(self._system(), prompt)
            self.state.charge_time(time.time() - started)
            if not reply.ok:
                attempt = self._record(None, status="ERROR", reason=f"planner backend error: {short(reply.error, 300)}")
                state.bump("agent_failures")
                self._observe(attempt)
                self._save()
                continue
            harvested = harvest_intents(reply.text)
            if not harvested.ok:
                state.bump("empty_turns")
                state.post("reply_rejected", status=harvested.status, detail=short(harvested.detail, 300), excerpt=short(reply.text, 300))
                self._save()
                continue
            state.counters["agent_failures"] = 0
            state.counters["empty_turns"] = 0
            self.log.append("planner_turn", intents=len(harvested.intents), reply_chars=len(reply.text))
            for intent in harvested.intents[:MAX_INTENTS_PER_TURN]:
                self._dispatch(intent)
            self._save()

    def _dispatch(self, intent: Intent) -> str:
        state = self.state
        accepted, denied = self.policy.validate(intent, state, self.budget, stack_config_at(state, self.cfg))
        if denied or accepted is None:
            assert denied is not None
            attempt = self._record(intent, status="DENIED", reason=denied.reason, rule=denied.rule)
            state.post("policy_denied", attempt=attempt.id, intent=intent.type, rule=denied.rule, reason=denied.reason, hint=denied.hint)
            self.log.append("policy_denied", intent=intent.type, rule=denied.rule, reason=denied.reason)
            return "DENIED"
        kind = accepted.type
        if kind == "finish":
            state.counters["finish_requested"] = 1
            state.counters["finish_reason"] = str(accepted.payload.get("reason", "no reason given"))
            attempt = self._record(accepted, status="INFO", reason=str(state.counters["finish_reason"]))
            self._observe(attempt)
            return "INFO"
        if kind == "remember":
            notes = [n.strip() for n in accepted.payload.get("notes") or []]
            state.memory["notes"] = notes
            attempt = self._record(accepted, status="INFO", reason=f"{len(notes)} note(s) stored")
            return "INFO"
        if kind == "profile":
            self._profile()
            attempt = self._record(accepted, status="INFO", reason="profile captured" if state.profile else "profile failed")
            self._observe(attempt)
            return "INFO"
        if kind == "rebaseline":
            return self._rebaseline(accepted)
        if kind == "explore_config":
            return self._dispatch_explore(accepted)
        if kind == "patch_source":
            return self._dispatch_source(accepted, lever="source_patch")
        if kind == "delegate_kernel":
            return self._dispatch_kernel(accepted)
        attempt = self._record(accepted, status="DENIED", reason="unsupported intent", rule="unknown_intent_type")
        return "DENIED"

    def _rebaseline(self, intent: Intent) -> str:
        state = self.state
        record = self.measurer.measure(stack_config_at(state, self.cfg), "rebaseline", needs_accuracy=False, out_dir=self._out_dir(f"rebaseline-{len(state.attempts) + 1}"))
        self._update_round_cost(record)
        drift = gain_pct(record.primary(self._metric()), state.current_metric, metric=self._metric())
        drift_guard = float(self.cfg.get("measurement.drift_guard_pct", 25.0))
        note = "current stack re-measured"
        if drift is not None and abs(drift) > drift_guard:
            note = f"warning: the current stack measures {drift:+.1f}% away from its validated value; the machine may be noisy or busy"
        attempt = self._record(intent, status="INFO", reason=note, gain_pct=drift, fp=record.stack_fingerprint)
        self._observe(attempt, record)
        return "INFO"

    def _dispatch_explore(self, intent: Intent) -> str:
        state = self.state
        payload = intent.payload
        candidate = payload["_stack_config"]
        lever = intent.lever or "config"
        attempt_id = state.next_attempt_id()
        name = str(payload.get("name") or f"{lever}-{attempt_id}")
        if state.phase == "ENABLEMENT":
            state.bump("enablement_attempts")
        needs_accuracy = bool(self.cfg.get("objective.accuracy.enabled", True)) and (
            bool(accuracy_suite_benchmarks(self.cfg))
            or self.cfg.get("objective.incremental_improvement", False)
            or lever in ("quantization", "speculative")
            or state.phase == "ENABLEMENT"
            or state.baseline_accuracy is None
        )
        route = state.memory.get("decode_route", {})
        mtp = route.get("next") == "mtp" and route.get("in_flight") == attempt_id
        options = {}
        if mtp:
            pending = {"stage": "depth", "id": attempt_id, "direction": "mtp", "intent": asdict(intent),
                       "session": state.session_id, "parent": fingerprint(state.current_record),
                       "stack": fingerprint(stack_config_at(state, self.cfg))}
            route["pending"] = pending
            self._save()
            options["resume_key"] = fingerprint(pending)
        record = self.measurer.measure(candidate, f"{attempt_id}-{name}", needs_accuracy=needs_accuracy,
                                       out_dir=self._out_dir(f"{attempt_id}-{name}"), **options)
        self._update_round_cost(record)
        if mtp:
            observed = verification(record.rounds, route["mtp_control"]["trial_depth"])
            route["mtp_candidate"] = observed
            route["mtp_comparison"] = {
                "control_tpot_ms": state.current_metric, "candidate_tpot_ms": record.primary(self._metric()),
                "candidate_ttft_p50_ms": record.median.get("ttft_p50_ms"),
                "candidate_completed_qps_per_card": [r.get("qps_per_card") for r in record.rounds],
                "control_accuracy": state.current_accuracy_details, "candidate_accuracy": record.accuracy_details,
            }
            if not record.error and (observed is None or observed["roles"] != route["mtp_control"]["roles"]):
                record.error = "candidate counters do not verify the requested Decode depth"
            if not record.error and record.runtime_digests != (state.current_record or {}).get("runtime_digests"):
                record.error = "runtime identity changed during the depth-only comparison"
        change = {k: v for k, v in payload.items() if not k.startswith("_")}
        status = self._judge(
            intent, name=name, lever=lever, change=change, candidate=candidate, record=record, accuracy_required=needs_accuracy, primary_only=mtp
        )
        return status

    def _judge(
        self,
        intent: Intent | None,
        *,
        name: str,
        lever: str,
        change: dict[str, Any],
        candidate: dict[str, Any],
        reason_hint: str = "",
        record: Any = None,
        needs_accuracy: bool = False,
        accuracy_required: bool = False,
        primary_only: bool = False,
    ) -> str:
        """Measure (unless a record is given) and judge a candidate; update the stack on KEEP."""
        state = self.state
        if record is None:
            record = self.measurer.measure(candidate, name, needs_accuracy=needs_accuracy, out_dir=self._out_dir(name))
            self._update_round_cost(record)
        decision = None
        fp = fingerprint(candidate)
        value = record.primary(self._metric())
        if record.error:
            status, reason, gain = "ERROR", record.error, None
        elif state.phase == "ENABLEMENT":
            if value is not None and value > 0:
                state.stack.append(StackStep(name=name, lever=lever, change=change, fingerprint=fp, verdict=KEEP, gain_pct=0.0, measurement=record))
                state.current_metric = value
                state.current_record = asdict(record)
                state.current_accuracy = record.accuracy
                state.current_accuracy_details = record.accuracy_details
                state.counters["cycle_start_metric"] = value
                status, reason, gain = KEEP, f"working configuration established at {value:.2f} {self._metric()}", 0.0
            else:
                status, reason, gain = "ERROR", "no primary metric", None
        else:
            decision = decide(
                self.cfg,
                record,
                reference_metric=state.current_metric,
                reference_record=MeasurementRecord(**state.current_record) if state.current_record else None,
                reference_accuracy=state.baseline_accuracy,
                cycle=state.cycle,
                accuracy_required=accuracy_required,
                primary_only=primary_only,
                reference_accuracy_details=state.baseline_accuracy_details,
            )
            if decision.confirm_needed:
                second = self.measurer.measure(candidate, f"{name}-confirm", needs_accuracy=False, out_dir=self._out_dir(f"{name}-confirm"))
                self._update_round_cost(second)
                threshold = keep_threshold_pct(self.cfg, state.cycle)
                from .measurement import confirmation_agrees

                if not confirmation_agrees(record, second, state.current_metric, threshold, metric=self._metric()):
                    second_gain = gain_pct(second.primary(self._metric()), state.current_metric, metric=self._metric())
                    can_carry = (
                        not second.error and second.runtime_digests == record.runtime_digests
                        and second.slo_ok is not False and second_gain is not None
                        and second_gain > -float(self.cfg.get("measurement.noise_pct", 3.0))
                    )
                    decision = Decision(
                        STACK if can_carry else REVERT,
                        decision.gain_pct,
                        f"gain of {decision.gain_pct:.2f}% was not confirmed by an independent re-measurement",
                    )
                else:
                    decision = Decision(KEEP, decision.gain_pct, decision.reason + " (confirmed by an independent re-measurement)")
            status, reason, gain = decision.verdict, decision.reason, decision.gain_pct
            if (self.decode_decision and self._metric() == "tpot_avg_ms"
                    and self.cfg.get("objective.incremental_improvement", False)
                    and 0 < gain <= float(self.cfg.get("measurement.noise_pct", 3.0))
                    and (status == KEEP or (decision.performance_rejected
                         and decision.reason == "no target metric showed a measurable improvement"))):
                from .decode_promotion import leg_problem

                parent = stack_config_at(state, self.cfg)
                prior = state.current_record or {}
                expected = {"stack_fingerprint": fp, "runtime_digests": record.runtime_digests}
                problem = leg_problem(record, self.cfg, expected, state.current_accuracy_details)
                if problem or prior.get("stack_fingerprint") != fingerprint(parent):
                    status, reason = REVERT, problem or "parent stack identity changed"
                else:
                    state.memory.setdefault("decode_promotion_control", {
                        "config": parent, "stack_fingerprint": prior["stack_fingerprint"],
                        "runtime_digests": prior["runtime_digests"],
                        **({"depth": state.memory["decode_route"]["mtp_control"]["depth"],
                            "roles": state.memory["decode_route"]["mtp_control"]["roles"]} if primary_only else {}),
                    })
                    status, reason = KEEP, "retained in session; independent A/B/B/A required for recipe promotion"
            if status == KEEP:
                state.stack.append(StackStep(name=name, lever=lever, change=change, fingerprint=fp, verdict=KEEP, gain_pct=gain or 0.0, measurement=record))
                state.current_metric = value
                state.current_record = asdict(record)
                # A change that was not evaluated for accuracy inherits the stack's last known accuracy.
                state.current_accuracy = next(
                    (a for a in (record.accuracy, state.current_accuracy, state.baseline_accuracy) if a is not None), None
                )
                state.current_accuracy_details = next(
                    (
                        details
                        for details in (
                            record.accuracy_details,
                            state.current_accuracy_details,
                            state.baseline_accuracy_details,
                        )
                        if details is not None
                    ),
                    None,
                )
            elif status == STACK:
                carried = carried_steps(state)
                if len(carried) < int(self.cfg.get("phases.max_carried_steps", 2)):
                    state.stack.append(StackStep(name=name, lever=lever, change=change, fingerprint=fp, verdict=STACK, gain_pct=gain or 0.0, measurement=record))
                    reason += "; carried on the stack, validated with the stack at the end of the cycle"
                else:
                    reason += f"; not carried: {len(carried)} unverified steps are already on the stack"
        kept = status == KEEP
        if kept and state.phase != "ENABLEMENT" and gain is not None and gain > 0:
            state.counters.setdefault("first_gain_measurement_seconds", state.counters.get("measurement_seconds", 0.0))
        self._bump_since_keep(lever, kept)
        attempt = self._record(intent, status=status, reason=reason, name=name, lever=lever, gain_pct=gain, fp=fp, candidate=record)
        attempt.performance_rejected = bool(decision and decision.performance_rejected)
        self._observe(attempt, record)
        self.log.append("judged", attempt=attempt.id, name=name, lever=lever, status=status, gain_pct=None if gain is None else round(gain, 3))
        return status

    def _dispatch_source(self, intent: Intent, *, lever: str) -> str:
        state = self.state
        if not source_checkout_available(self.cfg):
            attempt = self._record(intent, status="DENIED", reason="framework.checkout is not a git checkout", rule="lever_unavailable")
            state.post("policy_denied", attempt=attempt.id, rule="lever_unavailable", reason=attempt.reason, hint="Set framework.checkout to a vLLM-Ascend checkout.")
            return "DENIED"
        attempt_id = state.next_attempt_id()
        name = str(intent.payload.get("name") or f"{lever}-{attempt_id}")
        try:
            worktree, remote_worktree = self._create_task_worktree(attempt_id)
        except (WorktreeError, OSError) as exc:
            attempt = self._record(intent, status="ERROR", reason=str(exc), name=name, lever=lever)
            self._bump_since_keep(lever, False)
            self._observe(attempt)
            return "ERROR"
        instructions = load_prompt("specialist_source.md")
        task_prompt = (
            f"Hypothesis to test: {intent.payload.get('instruction')}\n"
            f"Reason: {intent.payload.get('reason', 'not given')}\n"
            f"Files likely involved: {', '.join(intent.payload.get('files_hint') or []) or 'find them'}\n"
            "Make the smallest change that tests the hypothesis, leave it uncommitted, and write specialist_done.json."
        )
        result = self.backend.run_task(
            workspace=str(worktree), instructions=instructions, task_prompt=task_prompt, timeout_s=float(self.cfg.get("agent.turn_timeout_s", 900))
        )
        status, record = self._integrate_worktree(
            intent, worktree=worktree, name=name, lever=lever, task_result_ok=result.ok,
            task_text=result.text, task_error=result.error, remote_worktree=remote_worktree,
        )
        return status

    def _integrate_worktree(
        self,
        intent: Intent,
        *,
        worktree: Path,
        name: str,
        lever: str,
        task_result_ok: bool,
        task_text: str,
        task_error: str | None,
        remote_worktree: Any | None = None,
        remote_activation_env: dict[str, str] | None = None,
    ) -> tuple[str, Any]:
        """Review a local diff, apply it remotely when configured, then measure and judge it."""
        state = self.state
        allowed = self.cfg.get("framework.allowed_paths") or None
        try:
            diff = worktree_diff(worktree)
        except WorktreeError as exc:
            self._remove_task_worktree(worktree, remote_worktree)
            attempt = self._record(intent, status="ERROR", reason=str(exc), name=name, lever=lever)
            self._bump_since_keep(lever, False)
            self._observe(attempt)
            return "ERROR", None
        problems = [] if task_result_ok else [f"specialist failed: {short(task_error or task_text, 300)}"]
        problems += patch_problems(diff, allowed_prefixes=allowed)
        if problems:
            self._remove_task_worktree(worktree, remote_worktree)
            rule = "specialist_failed" if not task_result_ok else "patch_rejected"
            attempt = self._record(intent, status="DENIED" if task_result_ok else "ERROR", reason="; ".join(problems), name=name, lever=lever, rule=rule)
            state.post("policy_denied" if task_result_ok else "specialist_failed", attempt=attempt.id, rule=rule, reason=attempt.reason)
            self._bump_since_keep(lever, False)
            return attempt.status, None

        attempt_id = state.next_attempt_id()
        candidate = stack_config_at(state, self.cfg)
        change: dict[str, Any] = {
            "worktree": str(worktree),
            "attempt": attempt_id,
            "parent_stack_fingerprint": fingerprint(candidate),
            "patch_digest": sha256_hex(diff),
            "files": sorted(set(intent.payload.get("files_hint") or []) | set(_diff_paths(diff))),
        }
        operator_run: Any = None
        if remote_worktree is not None:
            try:
                self._remote_manager().apply(remote_worktree, diff)
            except (WorktreeError, OSError) as exc:
                self._remove_task_worktree(worktree, remote_worktree)
                attempt = self._record(intent, status="ERROR", reason=f"remote patch application failed: {exc}", name=name, lever=lever)
                self._bump_since_keep(lever, False)
                self._observe(attempt)
                return "ERROR", None
            change.update(
                remote_worktree=str(remote_worktree.remote_path),
                branch=str(remote_worktree.branch),
                base_commit=str(remote_worktree.base_commit),
            )
            candidate["env"]["PYTHONPATH"] = str(remote_worktree.remote_path)
            from .remote_operator import RemoteOperatorPipeline

            pipeline = RemoteOperatorPipeline(self.cfg, self.executor)
            if (lever == "kernel" or self.cfg.get("kernel.apply_to_source_patch", False)) and pipeline.configured():
                operator_run = pipeline.run(
                    worktree=str(remote_worktree.remote_path),
                    attempt_id=attempt_id,
                    local_workspace=self._out_dir(f"{attempt_id}-{name}"),
                )
                self.log.append(
                    "operator_pipeline",
                    attempt=attempt_id,
                    ok=operator_run.ok,
                    steps=len(operator_run.steps),
                    package=operator_run.package,
                    install_root=operator_run.install_root,
                    error=operator_run.error,
                )
                if not operator_run.ok:
                    pipeline.rollback(
                        worktree=str(remote_worktree.remote_path), attempt_id=attempt_id, install_root=operator_run.install_root
                    )
                    self._remove_task_worktree(worktree, remote_worktree)
                    attempt = self._record(
                        intent,
                        status="ERROR",
                        reason=f"remote operator pipeline failed: {operator_run.error}",
                        name=name,
                        lever=lever,
                    )
                    self._bump_since_keep(lever, False)
                    self._observe(attempt)
                    return "ERROR", None
                change["remote_env"] = operator_run.activation_env
                change["operator_install_root"] = operator_run.install_root
                candidate["env"].update(operator_run.activation_env)
            if remote_activation_env:
                change.setdefault("remote_env", {}).update(remote_activation_env)
                candidate["env"].update(remote_activation_env)
        else:
            candidate["env"]["PYTHONPATH"] = str(worktree)

        route = state.memory.get("decode_route", {})
        pending = route.get("pending")
        if pending and route.get("in_flight") == attempt_id and lever == "kernel":
            from .worktree import snapshot_source

            change["source_snapshot"] = snapshot_source(worktree, diff, self.work_dir / "kernel" / attempt_id / "candidate.patch")
            pending.update(stage="measurement", candidate=candidate, change=change, name=name)
            self._save()
            return self._measure_decode_kernel(intent, pending)
        record = self.measurer.measure(candidate, f"{attempt_id}-{name}", needs_accuracy=True,
                                       out_dir=self._out_dir(f"{attempt_id}-{name}"))
        self._update_round_cost(record)
        status = self._judge(
            intent,
            name=name,
            lever=lever,
            change=change,
            candidate=candidate,
            record=record,
            accuracy_required=True,
        )
        if status != KEEP and status != STACK:
            if operator_run is not None and operator_run.install_root:
                RemoteOperatorPipeline(self.cfg, self.executor).rollback(
                    worktree=str(remote_worktree.remote_path), attempt_id=attempt_id, install_root=operator_run.install_root
                )
            self._remove_task_worktree(worktree, remote_worktree)
        return status, record

    def _verify_probe_bundle(self):
        from .probe_contract import digest, verify_contract

        if self.probe_bundle is not None:
            try:
                contract = self.decode_decision["callsite_contract"]
                verify_contract(self.probe_bundle, contract["sha256"])
                if "routing_comparison" in contract:
                    report = contract["routing_comparison"]
                    name = "routing-comparison.json"
                    if report["file"] != name or digest(self.probe_bundle / name) != report["sha256"]:
                        raise ValueError("routing comparison digest or filename mismatch")
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise CoordinatorError(f"invalid frozen probe: {exc}") from exc

    def _measure_decode_kernel(self, intent, pending):
        self._verify_probe_bundle()
        candidate, change, name = (pending[k] for k in ("candidate", "change", "name"))
        self._verify_decode_source(change)
        label = f"{change['attempt']}-{name}"
        record = self.measurer.measure(candidate, label, needs_accuracy=True, out_dir=self._out_dir(label),
                                       resume_key=fingerprint([self.state.session_id, pending]))
        self._update_round_cost(record)
        self._verify_decode_source(change)
        status = self._judge(intent, name=name, lever="kernel", change=change, candidate=candidate,
                             record=record, accuracy_required=True)
        if status not in (KEEP, STACK):
            self._revert_step(StackStep(name, "kernel", change, fingerprint(candidate), status, 0))
        return status, record

    def _verify_decode_source(self, change):
        from .worktree import verify_snapshot

        worktree = Path(change["worktree"])
        try:
            if "source_snapshot" in change:
                verify_snapshot(worktree, change["source_snapshot"])
            elif sha256_hex(worktree_diff(worktree)) != change["patch_digest"]:
                raise WorktreeError("saved candidate patch changed")
        except (OSError, WorktreeError, KeyError) as exc:
            raise CoordinatorError(f"cannot verify decode source at {worktree}: {exc}") from exc

    def _verify_retained_sources(self):
        for step in self.state.stack:
            if step.change.get("worktree") and step.change.get("patch_digest"):
                self._verify_decode_source(step.change)

    def _dispatch_kernel(self, intent: Intent) -> str:
        state = self.state
        payload = intent.payload
        if not source_checkout_available(self.cfg):
            attempt = self._record(intent, status="DENIED", reason="framework.checkout is not a git checkout; kernels are changed in a worktree", rule="lever_unavailable")
            state.counters["kernel_task_settled"] = 1
            state.post("policy_denied", attempt=attempt.id, rule="lever_unavailable", reason=attempt.reason)
            return "DENIED"
        attempt_id = state.next_attempt_id()
        name = str(payload.get("kernel") or "kernel")[:60]
        task = KernelTask(
            kernel=str(payload.get("kernel")),
            backend=payload.get("backend") or str(self.cfg.get("cannbot.kernel_backend")),
            evidence=payload.get("evidence"),
            note=payload.get("note"),
            heads=list((state.profile or {}).get("heads") or []),
            serving_evidence={
                **({"archived_decode_decision": self.decode_decision} if self.decode_decision else {}),
                "profile_stack": (state.profile or {}).get("stack_fingerprint"),
                "measured_stack": (state.current_record or {}).get("stack_fingerprint"),
                "stages": pd_stage_evidence((state.current_record or {}).get("rounds", [])),
                "moe_overlap_by_role": {
                    role: data["moe_overlap"][:8] for role, data in (state.profile or {}).get("by_role", {}).items()
                    if data.get("moe_overlap")
                },
            },
            soc=(state.host or {}).get("soc") or self.cfg.get("cannbot.target_soc"),
            target_path=payload.get("target_path") or self.cfg.get("kernel.target_path"),
            commands={
                "build": self.cfg.get("kernel.build_command"),
                "correctness": self.cfg.get("kernel.correctness_command"),
                "benchmark": self.cfg.get("kernel.benchmark_command"),
                "warmup": self.cfg.get("kernel.warmup", 3),
                "repeat": self.cfg.get("kernel.repeat", 20),
            },
        )
        try:
            worktree, remote_worktree = self._create_task_worktree(attempt_id)
        except (WorktreeError, OSError) as exc:
            state.counters["kernel_task_settled"] = 1
            attempt = self._record(intent, status="ERROR", reason=str(exc), name=name, lever="kernel")
            self._bump_since_keep("kernel", False)
            self._observe(attempt)
            return "ERROR"
        workspace = self.work_dir / "kernel" / attempt_id
        workspace.mkdir(parents=True, exist_ok=True)
        if self.decode_decision and state.memory.get("decode_route", {}).get("in_flight") == attempt_id:
            from .util import write_json_atomic
            write_json_atomic(workspace / "decode-experiment.json", asdict(task))
        linked = self.kernel_bridge.prepare(worktree)
        timeout_s = self.kernel_bridge.task_timeout_s(task, float(self.cfg.get("agent.turn_timeout_s", 900)) * 2)
        self._verify_probe_bundle()
        route = state.memory.get("decode_route", {})
        if route.get("in_flight") == attempt_id:
            route["pending"] = {
                "stage": "delegated", "id": attempt_id, "direction": route["next"], "intent": asdict(intent),
                "session": state.session_id, "parent": fingerprint(state.current_record),
                "stack": fingerprint(stack_config_at(state, self.cfg)), "backend": self.kernel_bridge.name,
                "worktree": str(worktree), "remote": ({**asdict(remote_worktree), "local_path": str(worktree)}
                                                      if remote_worktree else None),
                "task": asdict(task),
            }
            self._save()
        result = self.kernel_bridge.run(task, workspace=workspace, worktree=worktree, timeout_s=timeout_s)
        return self._finish_kernel(intent, task, result, workspace, worktree, remote_worktree, linked)

    def _finish_kernel(self, intent, task, result, workspace, worktree, remote_worktree, linked):
        state = self.state
        attempt_id = state.next_attempt_id()
        name = str(intent.payload.get("kernel") or "kernel")[:60]
        pending = state.memory.get("decode_route", {}).get("pending")
        if pending:
            if (pending["id"] != attempt_id or workspace.name != attempt_id
                    or asdict(task) != pending["task"] or pending["parent"] != fingerprint(state.current_record)):
                raise CoordinatorError("late kernel result does not match the active parent or attempt")
            pending["stage"] = "integrating"
            self._save()
        try:
            self._verify_probe_bundle()
        except CoordinatorError as exc:
            result.ok = False
            result.error = str(exc)
        # Keep baseline/round reports even when the candidate worktree is reverted.
        result.artifacts.extend(preserve_kernel_artifacts(worktree, workspace))
        state.counters["kernel_task_settled"] = 1
        self.log.append("kernel_task", kernel=task.kernel, backend=result.backend, ok=result.ok, files=result.files, artifacts=len(result.artifacts), skills_linked=linked)
        if result.artifacts:
            state.post("kernel_artifacts", attempt=attempt_id, backend=result.backend, artifacts=result.artifacts[:20])
        status, _ = self._integrate_worktree(
            intent, worktree=worktree, name=f"kernel-{name}", lever="kernel", task_result_ok=result.ok,
            task_text=result.text, task_error=result.error, remote_worktree=remote_worktree,
        )
        return status

    def _recover_decode(self, route):
        pending = route.get("pending") or {}
        if (pending.get("id") != route["in_flight"] or pending.get("id") != self.state.next_attempt_id()
                or pending.get("direction") != route["next"] or pending.get("session") != self.state.session_id
                or pending.get("parent") != fingerprint(self.state.current_record)
                or pending.get("stack") != fingerprint(stack_config_at(self.state, self.cfg))):
            raise CoordinatorError("interrupted decode task lacks a matching saved parent and attempt")
        self._verify_probe_bundle()
        intent = Intent(**pending["intent"])
        if pending["stage"] == "depth" and route["next"] == "mtp":
            self._dispatch_explore(intent)
            return
        if pending.get("backend") != self.kernel_bridge.name:
            raise CoordinatorError("saved kernel backend differs from the active target")
        if pending["stage"] == "measurement":
            self._measure_decode_kernel(intent, pending)
            return
        resume = getattr(self.kernel_bridge, "resume", None)
        if resume is None or pending["stage"] != "delegated":
            raise CoordinatorError("kernel backend has no reconnectable task at the saved stage")
        task = KernelTask(**pending["task"])
        worktree = Path(pending["worktree"])
        workspace = self.work_dir / "kernel" / pending["id"]
        remote = None
        if pending["remote"]:
            from .remote_worktree import RemoteWorktree
            remote = RemoteWorktree(**{**pending["remote"], "local_path": worktree})
        try:
            result = resume(task, workspace=workspace, worktree=worktree)
        except (ValueError, OSError, RuntimeError) as exc:
            raise CoordinatorError(f"could not reconnect decode attempt {pending['id']}: {exc}") from exc
        self._finish_kernel(intent, task, result, workspace, worktree, remote, [])

    # ----- phases with a turn pump -----------------------------------------------------------
    def _enablement(self) -> None:
        reason = self._pump()
        if self.state.current_metric is not None:
            self._enter("FRAMEWORK", reason)
        elif self.state.stop_reason:
            self._enter("CLOSE", self.state.stop_reason)
        else:
            self.state.stop_reason = reason
            self._enter("CLOSE", reason)

    def _framework(self) -> None:
        state = self.state
        if state.counter("reprofile") and self.profiler is not None and state.current_metric is not None:
            state.counters.pop("reprofile", None)
            self._profile()
        reason = self._pump()
        if state.stop_reason:
            self._enter("CLOSE", f"stop requested: {state.stop_reason}")
            return
        following = after_framework(state, self.cfg, self.budget)
        if following == "KERNEL":
            captured = (state.profile or {}).get("stack_fingerprint")
            if self.decode_decision is None and self.profiler is not None and captured != fingerprint(stack_config_at(state, self.cfg)):
                state.profile = None
                self._profile()
                if not (state.profile or {}).get("heads"):
                    following = after_kernel(state, self.cfg, self.budget)
            # A `finish` ends the phase it was sent in; kernel work is a separate decision.
            state.counters["kernel_task_settled"] = 0
            state.counters.pop("finish_requested", None)
            state.counters.pop("finish_reason", None)
            state.counters["empty_turns"] = 0
        self._enter(following, reason)

    def _run_decode_route(self) -> str:
        from .decode_replay import decode_experiment_note

        state = self.state
        decision = self.decode_decision
        business = decision["business"]
        route = state.memory.setdefault("decode_route", {"next": decision["priority"], "history": []})
        while not route.get("done"):
            direction = route["next"]
            attempt_id = route.get("in_flight")
            if attempt_id:
                # State can contain a completed judgment if interrupted just before routing it.
                attempt = next((a for a in state.attempts if a.id == attempt_id), None)
                if attempt is None:
                    self._recover_decode(route)
                    attempt = state.attempts[-1]
                    if attempt.id != attempt_id:
                        raise CoordinatorError("reconnected decode task returned a different attempt")
            else:
                self.budget.tick()
                if state.stop_reason or self.budget.remaining_phase_s() <= 0:
                    return "decode experiment budget exhausted"
                record = state.current_record or {}
                identity = record.get("runtime_digests") or {}
                if (not business.get("fixture_sha256") or not business.get("kernel_sha256")
                        or Path(str(self.cfg.get("model.path"))).name != business["model"]
                        or identity.get("workload") != business["fixture_sha256"]
                        or identity.get("operator") != business["kernel_sha256"]
                        or self.cfg.get("server.total_cards") != business["physical_cards"]
                        or record.get("stack_fingerprint") != fingerprint(stack_config_at(state, self.cfg))):
                    route.update(done=True, reason="archived control does not match measured workload, operator, card count or active stack")
                    self._save()
                    return route["reason"]
                if direction == "mtp":
                    control, reason = choose_depth(decision, record, stack_config_at(state, self.cfg), self.cfg)
                    if control is None:
                        route.update(done=True, reason=reason)
                        route.pop("next")
                        self.log.append("mtp_trial_skipped", reason=reason)
                        self._save()
                        return reason
                    route["mtp_control"] = control
                    trial_depth = control["trial_depth"]
                    intent = Intent("explore_config", {"name": f"decode-mtp-depth-{trial_depth}",
                                                       "set_env": {DEPTH_ENV: str(trial_depth)}})
                else:
                    kernel = "CloudMoeFusion" if direction == "expert_gemm" else "DecodeTPCollectiveOverlap"
                    intent = Intent("delegate_kernel", {"kernel": kernel, "note": decode_experiment_note(direction),
                                   "evidence": f"Archive {fingerprint(decision)}; direction {direction}; target-step medians {decision['median_of_ranks']}"})
                route["in_flight"] = state.next_attempt_id()
                self._save()
                self._dispatch(intent)
                attempt = state.attempts[-1]
                if attempt.id != route["in_flight"]:
                    raise CoordinatorError("decode route could not reconcile its attempt id")
            route["history"].append({"direction": direction, "attempt": attempt.id,
                                     "verdict": attempt.status, "reason": attempt.reason})
            pending = route.get("pending", {})
            if pending.get("backend"):
                workspace = self.work_dir / "kernel" / attempt.id
                entry = route["history"][-1]
                entry["backend"] = pending["backend"]
                receipt = workspace / "delegate-receipt.json"
                if receipt.is_file():
                    entry["delegate_receipt"] = str(receipt)
                entry["source_snapshot"] = pending.get("change", {}).get("source_snapshot")
                entry["runtime_digests"] = attempt.candidate.runtime_digests if attempt.candidate else {}
            route.pop("in_flight")
            route.pop("pending", None)
            if direction != "mtp" and attempt.status == REVERT and attempt.performance_rejected:
                tried = {item["direction"] for item in route["history"]}
                route["next"] = next((name for name in ("expert_gemm", "communication_overlap") if name not in tried), "mtp")
            else:
                route.update(done=True, reason=f"{direction}: {attempt.status}")
            if route.get("done"):
                route.pop("next", None)
            self.log.append("decode_route_judged", **route["history"][-1])
            self._save()
        return route["reason"]

    def _kernel(self) -> None:
        state = self.state
        reason = self._run_decode_route() if self.decode_decision else self._pump()
        if state.stop_reason:
            self._enter("CLOSE", f"stop requested: {state.stop_reason}")
            return
        self._enter(after_kernel(state, self.cfg, self.budget), reason)

    def _sweep(self) -> None:
        state = self.state
        results: list[dict[str, Any]] = []
        for point in self.cfg.get("sweep.points") or []:
            self.budget.tick()
            workload = {**self.cfg.section("workload"), **(point or {})}
            point_cfg = Config({**self.cfg.data, "workload": workload})
            bench = self.components.get("bench") if self.cfg.get("bench.kind") == "mock" else None
            if bench is None:
                from .bench import make_bench_runner

                bench = make_bench_runner(point_cfg, self.executor)
            measurer = Measurer(self.cfg, self.executor, bench=bench, accuracy=self.accuracy, launcher=self.launcher, log=self._on_log)
            record = measurer.measure(stack_config_at(state, self.cfg), f"sweep-{len(results) + 1}", needs_accuracy=False, out_dir=self._out_dir(f"sweep-{len(results) + 1}"))
            self._update_round_cost(record)
            results.append({"point": point, "median": record.median, "slo_ok": record.slo_ok, "error": record.error})
        state.memory["sweep"] = results
        if self.cfg.get("sweep.capacity"):
            self._capacity_sweep()
            capacity = state.memory["slo_capacity"]
            identity = capacity.get("runtime_digests", {})
            decision = self.decode_decision or {}
            business = decision.get("business", {})
            state.memory.pop("capacity_roofline", None)
            if (identity.get("operator") and identity.get("workload")
                    and identity["operator"] == business.get("kernel_sha256")
                    and identity["workload"] == business.get("fixture_sha256")
                    and capacity["physical_cards"] == business.get("physical_cards")):
                state.memory["capacity_roofline"] = decision.get("roofline")
        state.post("sweep_done", results=results)
        self._enter("CYCLE_END", "sweep complete")

    def _capacity_sweep(self):
        from .bench import make_bench_runner
        from .capacity import analyze, positive

        cfg, state = self.cfg, self.state
        settings = cfg.get("sweep.capacity")
        start, lo, hi = [positive(settings[k], k) for k in ("start_rps", "min_rps", "max_rps")]
        width = positive(settings.get("resolution_rps", .05), "resolution_rps")
        count = settings.get("max_points", 8)
        if (not lo <= start <= hi or type(count) is not int or count < 1
                or cfg.get("measurement.repeats") < 2
                or cfg.get("bench.kind") not in ("business-mm", "vllm-bench-serve", "mock")):
            raise CoordinatorError("capacity sweep requires bounded rates, two repeats and a rate-aware benchmark")
        stack = stack_config_at(state, cfg)
        limits = {"cards": cfg.get("server.total_cards"), "ttft": cfg.get("slo.ttft_p50_ms"),
                  "tpot": cfg.get("slo.tpot_avg_ms")}
        workload = cfg.section("workload")
        key = fingerprint([state.session_id, state.cycle, stack, state.memory.get("target_contract"),
                           settings, limits, workload, cfg.get("measurement.repeats")])
        journal = state.memory.get("capacity_sweep", {})
        if journal.get("identity") != key:
            journal = {"identity": key, "points": []}
            state.memory["capacity_sweep"] = journal
        points = journal["points"]
        while True:
            report = analyze(points, **limits)
            report["identity"] = key
            report["data_kind"] = "synthetic" if cfg.get("bench.kind") == "mock" else "measured"
            report["runtime_digests"] = journal.get("runtime_digests", {})
            report["workload"] = workload
            report["stack_fingerprint"] = fingerprint(stack)
            state.memory["slo_capacity"] = report
            if journal.get("error"):
                report["stop_reason"] = journal["error"]
                break
            if len(points) >= count or report["status"] in ("mixed", "nonmonotonic", "unreplicated"):
                break
            rate = start if not points else min(hi, max(lo, report["next_offered_rps"]))
            bracket = report.get("offered_rps_bracket")
            if bracket and bracket[1] - bracket[0] <= width:
                report["stop_reason"] = "offered-rate bracket reached configured resolution"
                break
            if any(p["offered_rps"] == rate for p in points):
                report["stop_reason"] = "configured rate boundary reached"
                break
            denied, reason = self.budget.admit(self.budget.expected_cost_s(Intent("rebaseline")))
            if denied:
                report["stop_reason"] = reason
                break
            point_cfg = Config({**cfg.data, "workload": {**workload, "request_rate": rate}})
            bench = make_bench_runner(point_cfg, self.executor)
            measurer = Measurer(point_cfg, self.executor, bench=bench, accuracy=self.accuracy,
                                launcher=self.launcher, log=self._on_log)
            label = f"capacity-{key}-{len(points) + 1}"
            record = measurer.measure(stack, label, needs_accuracy=False, out_dir=self._out_dir(label), resume_key=key)
            self._update_round_cost(record)
            if record.error or (points and record.runtime_digests != journal["runtime_digests"]):
                journal["error"] = record.error or "runtime identity changed across load points"
            else:
                point = {"offered_rps": rate, "rounds": record.rounds}
                try:
                    requested = point_cfg.get("workload.num_prompts")
                    if any(not math.isclose(r["completed"] / requested, r["success_rate"]) for r in record.rounds):
                        raise ValueError("round does not match the requested workload size")
                    analyze([point], **limits)
                except (ValueError, KeyError, TypeError) as exc:
                    journal["error"] = f"incomplete capacity measurement at {rate:g} RPS: {exc}"
                else:
                    points.append(point)
                    journal["runtime_digests"] = record.runtime_digests
            self._save()

    def _cycle_end(self) -> None:
        state = self.state
        incremental = self.cfg.get("objective.incremental_improvement", False)
        validated_gain = incremental and any(a.cycle == state.cycle and a.status == KEEP for a in state.attempts)
        carried = carried_steps(state)
        if carried:
            record = self.measurer.measure(stack_config_at(state, self.cfg), "stack-validation", needs_accuracy=True, out_dir=self._out_dir(f"stack-validation-c{state.cycle}"))
            self._update_round_cost(record)
            gain = gain_pct(record.primary(self._metric()), state.current_metric, metric=self._metric())
            threshold = keep_threshold_pct(self.cfg, state.cycle)
            tolerance = float(self.cfg.get("objective.accuracy.tolerance", 0.05))
            accuracy_problem = accuracy_suite_problem(
                self.cfg,
                record.accuracy_details,
                state.baseline_accuracy_details,
                required=True,
            )
            accuracy_ok = accuracy_problem is None and not (
                record.accuracy is not None
                and state.baseline_accuracy is not None
                and state.baseline_accuracy - record.accuracy > tolerance
            )
            stack_ok = not record.error and gain is not None and gain >= threshold and record.slo_ok is not False and accuracy_ok
            if state.current_record and (state.current_record.get("runtime_digests") or {}).get("workload") != record.runtime_digests.get("workload"):
                accuracy_problem = "runtime workload digest differs from the measured reference"
                stack_ok = False
            if incremental:
                decision = decide(
                    self.cfg, record, reference_metric=state.current_metric,
                    reference_record=MeasurementRecord(**state.current_record) if state.current_record else None,
                    reference_accuracy=state.baseline_accuracy,
                    reference_accuracy_details=state.baseline_accuracy_details,
                    cycle=state.cycle, accuracy_required=True,
                )
                stack_ok = decision.verdict == KEEP
                accuracy_problem = decision.reason if not stack_ok else None
            if stack_ok and gain is not None:
                validated_gain = validated_gain or incremental
                for index in carried:
                    state.stack[index].verdict = KEEP
                    state.stack[index].gain_pct = gain / max(1, len(carried))
                state.current_metric = record.primary(self._metric())
                state.current_record = asdict(record)
                if record.accuracy is not None:
                    state.current_accuracy = record.accuracy
                if record.accuracy_details is not None:
                    state.current_accuracy_details = record.accuracy_details
                if gain > 0:
                    state.counters.setdefault("first_gain_measurement_seconds", state.counters.get("measurement_seconds", 0.0))
                state.post("stack_validated", steps=len(carried), gain_pct=round(gain, 3))
                self.log.append("stack_validated", steps=len(carried), gain_pct=round(gain, 3))
            else:
                for index in reversed(carried):
                    step = state.stack.pop(index)
                    if step.change.get("worktree"):
                        self._revert_step(step)
                why = record.error or accuracy_problem or f"stack gain {gain if gain is None else round(gain, 2)}% did not reach {threshold:.2f}% or failed a gate"
                state.post("stack_reverted", steps=len(carried), reason=why)
                self.log.append("stack_reverted", steps=len(carried), reason=why)
        start = state.counters.get("cycle_start_metric")
        cycle_gain = gain_pct(state.current_metric, start if isinstance(start, (int, float)) else None, metric=self._metric())
        threshold = keep_threshold_pct(self.cfg, state.cycle)
        if not validated_gain and (cycle_gain is None or cycle_gain <= threshold):
            state.bump("no_gain_cycles")
        else:
            state.counters["no_gain_cycles"] = 0
        state.cycles.append(
            {
                "cycle": state.cycle,
                "start_metric": start,
                "end_metric": state.current_metric,
                "gain_pct": None if cycle_gain is None else round(cycle_gain, 3),
                "elapsed_min": round(state.elapsed_charged_sec / 60, 1),
            }
        )
        open_cycle, reason = should_open_new_cycle(
            state, self.cfg, self.budget, cycle_gain_pct=cycle_gain,
            all_directions_dry=directions_dry(state, self.cfg), validated_gain=validated_gain,
        )
        if open_cycle:
            state.cycle += 1
            for key in ("finish_requested", "finish_reason", "kernel_task_settled", "agent_failures", "empty_turns"):
                state.counters.pop(key, None)
            state.counters["cycle_start_metric"] = state.current_metric
            state.counters["reprofile"] = 1  # a new cycle re-profiles the stack it resumes with
            self._enter("FRAMEWORK", f"cycle {state.cycle}: {reason}")
        else:
            state.stop_reason = reason
            self._enter("CLOSE", reason)

    def _close(self) -> None:
        state = self.state
        from .report import write_report

        lessons = self._lessons()
        kb = self._kb()
        best_config = None
        stack_fp = None
        if state.current_metric is not None and state.stack:
            best_config = stack_config_at(state, self.cfg)
            stack_fp = fingerprint(best_config)
        recipe_metric = state.current_metric
        if self.decode_decision and best_config:
            self._verify_retained_sources()
        control = state.memory.get("decode_promotion_control")
        if best_config and control:
            from .decode_promotion import qualify

            current = state.current_record or {}
            expected = {"A": {k: control[k] for k in ("stack_fingerprint", "runtime_digests")},
                        "B": {"stack_fingerprint": stack_fp, "runtime_digests": current.get("runtime_digests", {})}}
            if "depth" in control:
                expected["A"].update(depth=control["depth"], roles=control["roles"])
            depth = state.memory.get("decode_route", {}).get("mtp_control", {})
            if depth and DEPTH_ENV in best_config["env"]:
                expected["B"].update(depth=int(best_config["env"][DEPTH_ENV]), roles=depth["roles"])
            journal = qualify(self, control["config"], best_config, expected, state.baseline_accuracy_details)
            if journal["status"] == "promoted":
                self._verify_retained_sources()
                recipe_metric = journal["metric"]
            else:
                best_config = stack_fp = recipe_metric = None
        if kb is not None and state.identity:
            from .recipe_kb import Lesson, RecipeIdentity

            try:
                kb.close_session(
                    RecipeIdentity(**state.identity),
                    session_id=state.session_id,
                    lessons=[Lesson(**item) for item in lessons],
                    best_config=best_config,
                    best_metric=recipe_metric,
                    metric_name=self._metric(),
                    stack_fingerprint=stack_fp,
                )
            except Exception as exc:  # noqa: BLE001 - the report must still be written
                self.log.append("kb_write_failed", error=str(exc))
        self._cleanup_worktrees()
        try:
            self.launcher.stop_all()
        except Exception:  # noqa: BLE001
            pass
        if self._container_manager is not None:
            try:
                self._container_manager.stop()
            except Exception as exc:  # noqa: BLE001 - report the cleanup failure without losing the report
                self.log.append("container_cleanup_failed", error=str(exc))
        summary = write_report(self.cfg, state, self.work_dir, stop_reason=state.stop_reason)
        self.state.stop_reason = state.stop_reason or "finished"
        self.log.append("session_closed", stop_reason=state.stop_reason, cycles=len(state.cycles), attempts=len(state.attempts), report=summary.get("report_path"))
        self._save()

    def _lessons(self) -> list[dict[str, Any]]:
        """Turn the session's attempts and notes into knowledge-base lessons."""
        state = self.state
        lessons: list[dict[str, Any]] = []
        for attempt in state.attempts:
            lever = attempt.lever or ""
            if attempt.status == KEEP and attempt.gain_pct and attempt.gain_pct > 0:
                lessons.append({"text": f"{lever}: {attempt.name} kept ({attempt.gain_pct:+.2f}%): {attempt.reason}", "kind": "worked", "gain_pct": round(attempt.gain_pct, 3), "step": attempt.name})
            elif attempt.status == REVERT:
                lessons.append({"text": f"{lever}: {attempt.name} reverted: {attempt.reason}", "kind": "failed", "step": attempt.name})
            elif attempt.status == "ERROR" and attempt.candidate is None:
                lessons.append({"text": f"{attempt.intent_type} {attempt.name}: {attempt.reason}", "kind": "pitfall", "step": attempt.name})
            elif attempt.status == "ERROR" and attempt.candidate is not None:
                lessons.append({"text": f"{lever}: {attempt.name} failed to run: {attempt.reason}", "kind": "pitfall", "step": attempt.name})
        for note in (state.memory.get("notes") or [])[:20]:
            lessons.append({"text": f"planner note: {note}", "kind": "gap"})
        return lessons

    def _cleanup_worktrees(self) -> None:
        kept = {str(step.change.get("worktree")) for step in self.state.stack if step.change.get("worktree")}
        for root in (self.work_dir / "worktrees", self.work_dir / "local-worktrees"):
            if not root.is_dir():
                continue
            for path in root.iterdir():
                if not path.is_dir() or str(path) in kept:
                    continue
                record = self._remote_records.get(str(path))
                if record is None and self.executor.kind == "ssh":
                    from .remote_worktree import RemoteWorktree

                    record = RemoteWorktree(path, f"{self.executor.remote_root}/worktrees/{path.name}", "", "")
                self._remove_task_worktree(path, record)


def _diff_paths(diff: str) -> list[str]:
    from .worktree import patch_paths

    return patch_paths(diff)
