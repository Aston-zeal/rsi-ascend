"""Time budget: phase shares, and admission of an action by its expected cost.

Budgets fail closed. When there is doubt about whether an action still fits,
the action is denied and the denial names the rule, so the planner can propose
something cheaper or ask to finish.
"""

from __future__ import annotations

import time
from typing import Any

from .config import Config
from .intents import Intent
from .state import PHASES, SessionState


class BudgetDenied(Exception):
    pass  # retained for callers that prefer exceptions; the coordinator uses PolicyDenied


class Budget:
    """Tracks charged time for one session and grants each phase its share."""

    def __init__(self, cfg: Config, state: SessionState) -> None:
        self.cfg = cfg
        self.state = state
        self.total_s = float(cfg.get("session.budget_minutes", 60)) * 60.0
        self._last_tick = time.time()

    # ----- clock -------------------------------------------------------------------
    def tick(self) -> float:
        """Charge the wall-clock time since the previous tick to the session; return elapsed seconds."""
        now = time.time()
        self.state.charge_time(now - self._last_tick)
        self._last_tick = now
        return self.state.elapsed_charged_sec

    def elapsed_s(self) -> float:
        return self.tick()

    def remaining_session_s(self) -> float:
        return max(0.0, self.total_s - self.elapsed_s())

    # ----- phase shares --------------------------------------------------------------
    def _shares(self) -> dict[str, float]:
        return {str(k).lower(): float(v) for k, v in (self.cfg.get("phases.shares_pct") or {}).items()}

    def grant_phase(self, phase: str) -> float:
        """Record the time allowance of ``phase``; call once when the phase is entered.

        The allowance is the session time still available at entry, multiplied by this
        phase's share and divided by the shares of this phase and all later ones. A
        phase without a share (ENABLEMENT, CYCLE_END) is limited only by the session.
        """
        shares = self._shares()
        share = shares.get(phase.lower(), 0.0)
        remaining_at_entry = self.remaining_session_s()
        index = PHASES.index(phase) if phase in PHASES else len(PHASES) - 1
        later = sum(shares.get(p.lower(), 0.0) for p in PHASES[index:])
        allowance = remaining_at_entry * share / later if (share > 0 and later > 0) else 0.0
        self.state.counters["phase_budget_s"] = allowance
        self.state.counters["phase_started_elapsed_s"] = self.state.elapsed_charged_sec
        return allowance

    def remaining_phase_s(self) -> float:
        allowance = float(self.state.counters.get("phase_budget_s", 0.0) or 0.0)
        if allowance <= 0:
            return float("inf")
        used = self.state.elapsed_charged_sec - float(self.state.counters.get("phase_started_elapsed_s", 0.0))
        return max(0.0, allowance - used)

    def close_reserve_s(self) -> float:
        """Session time kept back so CLOSE can always write the knowledge base and the report."""
        return self.total_s * self._shares().get("close", 5.0) / 100.0

    # ----- admission -----------------------------------------------------------------
    def _measurement_cost_s(self) -> float:
        m = self.cfg
        rounds = int(m.get("measurement.warmup_rounds", 1)) + int(m.get("measurement.repeats", 3))
        round_s = max(float(self.state.counters.get("measured_round_s", 0.0)), float(m.get("measurement.round_cost_estimate_s", 600)))
        return float(m.get("measurement.launch_cost_estimate_s", 300)) + rounds * round_s

    def expected_cost_s(self, intent: Intent) -> float:
        """Conservative wall-clock estimate; the larger of the catalogue estimate and measured rounds."""
        measure = self._measurement_cost_s()
        agent_s = float(self.cfg.get("agent.turn_timeout_s", 900))
        if intent.type == "explore_config":
            return measure * 1.5  # one measured candidate plus a possible confirmation
        if intent.type == "rebaseline":
            return measure
        if intent.type == "profile":
            return measure + 900.0
        if intent.type == "patch_source":
            return agent_s + measure * 1.5
        if intent.type == "delegate_kernel":
            backend = intent.payload.get("backend") or self.cfg.get("cannbot.kernel_backend")
            if backend == "triton-op-generator":
                # The full Phase 0-7 plugin performs its own build/verify/benchmark rounds.
                return float(self.cfg.get("cannbot.plugin_timeout_s", 7200)) + measure
            return agent_s * 2 + measure * 1.5
        return 0.0

    def admit(self, cost_s: float) -> tuple[str | None, str]:
        """Return ``(rule, explanation)``; the rule is ``None`` when the action fits."""
        remaining = self.remaining_session_s()
        if cost_s > remaining - self.close_reserve_s():
            return (
                "time_budget",
                f"expected cost {cost_s / 60:.0f} min exceeds the session time left "
                f"({max(0.0, remaining - self.close_reserve_s()) / 60:.0f} min usable of {remaining / 60:.0f} min)",
            )
        phase_left = self.remaining_phase_s()
        if cost_s > phase_left:
            return (
                "phase_time_budget",
                f"expected cost {cost_s / 60:.0f} min exceeds the time left in phase {self.state.phase} "
                f"({phase_left / 60:.0f} min)",
            )
        return None, ""


def describe_budget(budget: Budget) -> dict[str, Any]:
    """Budget facts for prompts and reports."""
    return {
        "elapsed_min": round(budget.state.elapsed_charged_sec / 60, 1),
        "remaining_session_min": round(budget.remaining_session_s() / 60, 1),
        "phase": budget.state.phase,
        "remaining_phase_min": round(budget.remaining_phase_s() / 60, 1) if budget.remaining_phase_s() != float("inf") else None,
    }
