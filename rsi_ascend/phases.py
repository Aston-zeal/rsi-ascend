"""Phase exits and cycle control as pure functions of the session state.

Keeping the rules here, away from the loop that runs them, is what lets a
resumed session reach the same decisions as an uninterrupted one.
"""

from __future__ import annotations

from typing import Any

from .config import Config
from .state import KEEP, STACK, SessionState
from .time_budget import Budget

FRAMEWORK_LEVERS = ("config", "quantization", "speculative", "source_patch")


def lever_enabled(cfg: Config, lever: str) -> bool:
    return bool(cfg.get(f"levers.{lever}", True))


def lever_dry(state: SessionState, cfg: Config, lever: str) -> bool:
    """A lever is dry when ``dry_rounds`` measured attempts in a row did not produce a KEEP."""
    return state.counter(f"since_keep_{lever}") >= int(cfg.get("phases.dry_rounds", 5))


def framework_levers(cfg: Config) -> list[str]:
    if not cfg.get("framework.checkout"):
        return [lever for lever in FRAMEWORK_LEVERS if lever != "source_patch" and lever_enabled(cfg, lever)]
    return [lever for lever in FRAMEWORK_LEVERS if lever_enabled(cfg, lever)]


def framework_exit(state: SessionState, cfg: Config, budget: Budget) -> str | None:
    """Why FRAMEWORK should end now, or ``None`` to keep going."""
    if state.stop_reason:
        return "stop requested"
    if state.counter("finish_requested"):
        return "planner reports no further framework ideas"
    levers = framework_levers(cfg)
    if levers and all(lever_dry(state, cfg, lever) for lever in levers):
        return f"framework levers dry ({', '.join(levers)})"
    if budget.remaining_phase_s() <= 0:
        return "framework time budget spent"
    if budget.remaining_session_s() - budget.close_reserve_s() < budget._measurement_cost_s():
        return "session budget nearly spent"
    if state.counter("agent_failures") >= int(cfg.get("phases.max_agent_failures", 3)):
        return "planner backend failed repeatedly"
    if state.counter("empty_turns") >= int(cfg.get("phases.max_empty_turns", 3)):
        return "planner produced no valid intents repeatedly"
    return None


def kernel_available(state: SessionState, cfg: Config, budget: Budget) -> tuple[bool, str]:
    profile = state.profile or {}
    heads = profile.get("heads") or []
    if not lever_enabled(cfg, "kernel"):
        return False, "kernel lever disabled"
    if cfg.get("profile.decode_replay_decision"):
        if state.memory.get("decode_route", {}).get("done"):
            return False, "archived decode route finished"
    elif not heads:
        return False, "no kernel head worth a delegation (none reaches the head threshold)"
    if budget.remaining_session_s() - budget.close_reserve_s() < 2 * budget._measurement_cost_s():
        return False, "not enough session time for a kernel delegation"
    return True, f"{len(heads)} kernel head(s) available"


def sweep_available(cfg: Config, budget: Budget) -> tuple[bool, str]:
    if not cfg.get("sweep.enabled", False):
        return False, "sweep disabled"
    if not cfg.get("sweep.points") and not cfg.get("sweep.capacity"):
        return False, "sweep enabled without points"
    points = len(cfg.get("sweep.points") or []) + int(bool(cfg.get("sweep.capacity")))
    if budget.remaining_session_s() - budget.close_reserve_s() < budget._measurement_cost_s() * points:
        return False, "not enough session time for the sweep"
    return True, "sweep points defined"


def after_framework(state: SessionState, cfg: Config, budget: Budget) -> str:
    ok, _ = kernel_available(state, cfg, budget)
    if ok:
        return "KERNEL"
    ok, _ = sweep_available(cfg, budget)
    return "SWEEP" if ok else "CYCLE_END"


def after_kernel(state: SessionState, cfg: Config, budget: Budget) -> str:
    ok, _ = sweep_available(cfg, budget)
    return "SWEEP" if ok else "CYCLE_END"


def cycle_floor_s(cfg: Config, budget: Budget) -> float:
    """Session time a new cycle needs to have left to be worth opening."""
    override = cfg.get("phases.min_cycle_remainder_minutes")
    if isinstance(override, (int, float)):
        return float(override) * 60.0
    return min(3 * 3600.0, 0.15 * budget.total_s)


def should_open_new_cycle(
    state: SessionState, cfg: Config, budget: Budget, *, cycle_gain_pct: float | None,
    all_directions_dry: bool, validated_gain: bool = False,
) -> tuple[bool, str]:
    """Decide at CYCLE_END whether another optimization cycle is worth its budget."""
    if state.stop_reason:
        return False, f"stop requested: {state.stop_reason}"
    if state.cycle >= int(cfg.get("session.max_cycles", 3)):
        return False, f"maximum number of cycles reached ({cfg.get('session.max_cycles', 3)})"
    if state.counter("finish_satisfied") or state.counter("finish_requested"):
        return False, "planner asked to finish: " + str(state.counters.get("finish_reason", "no reason given"))
    threshold = 0.1 + 0.9 / max(1, state.cycle)
    if not validated_gain and (cycle_gain_pct is None or cycle_gain_pct <= threshold):
        return False, f"this cycle gained {cycle_gain_pct if cycle_gain_pct is None else round(cycle_gain_pct, 2)}%, not above {threshold:.2f}%"
    if all_directions_dry:
        return False, "every optimization direction is saturated"
    if state.counter("no_gain_cycles") >= int(cfg.get("phases.max_no_gain_cycles", 2)):
        return False, "too many cycles without gain"
    if budget.remaining_session_s() < cycle_floor_s(cfg, budget):
        return False, f"only {budget.remaining_session_s() / 60:.0f} min left, less than the {cycle_floor_s(cfg, budget) / 60:.0f} min a new cycle needs"
    return True, "cycle gained above the bar and time remains"


def carried_steps(state: SessionState) -> list[int]:
    """Indexes into the stack of steps that are carried but not yet validated (verdict STACK)."""
    return [index for index, step in enumerate(state.stack) if step.verdict == STACK]


def directions_dry(state: SessionState, cfg: Config) -> bool:
    levers = [lever for lever in FRAMEWORK_LEVERS if lever_enabled(cfg, lever)]
    if lever_enabled(cfg, "kernel"):
        levers.append("kernel")
    return bool(levers) and all(lever_dry(state, cfg, lever) for lever in levers)


def summarize_stack(state: SessionState) -> list[dict[str, Any]]:
    """Compact view of the accepted stack for prompts and reports."""
    rows: list[dict[str, Any]] = []
    for index, step in enumerate(state.stack):
        row = {
            "index": index,
            "name": step.name,
            "lever": step.lever,
            "verdict": step.verdict,
            "gain_pct": round(step.gain_pct, 2),
            "validated": step.verdict == KEEP,
        }
        if step.lever in ("config", "quantization", "speculative"):
            row["change"] = {k: v for k, v in step.change.items() if not k.startswith("_")}
        else:
            row["change"] = {k: v for k, v in step.change.items() if k in ("worktree", "remote_worktree", "patch_id", "backend", "kernel")}
        rows.append(row)
    return rows
