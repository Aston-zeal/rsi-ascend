"""Builds the planner's prompt for one turn from the session state.

A turn is stateless: everything the planner needs is in the prompt, and the
prompt is rebuilt from the state file every time. Transcripts are never the
source of truth.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .measurement import gain_pct
from .config import Config
from .profiler import pd_stage_evidence
from .state import SessionState
from .time_budget import Budget
from .util import fmt_duration, short

PROMPTS_DIR = Path(__file__).parent / "prompts"

PHASE_DIRECTIVES: dict[str, str] = {
    "ENABLEMENT": (
        "The stock configuration did not produce a working measurement. Propose the single smallest "
        "configuration change that is most likely to make the server start and answer requests. "
        "The failure evidence is in the observations below. If no configuration can work, send `finish`."
    ),
    "FRAMEWORK": (
        "Propose the single most promising framework-level experiment for the primary metric under the SLO. "
        "Change one thing and say why. If nothing is worth its measurement cost, send `finish`."
    ),
    "KERNEL": (
        "Choose at most one kernel head to delegate, or ask for a fresh profile if the stack changed "
        "since the last one. Give the evidence (share of NPU time, shapes) in the payload. "
        "If no head is worth a delegation, send `finish`."
    ),
}

MAX_ATTEMPTS_SHOWN = 15


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def _ascend_references_enabled(cfg: Config) -> bool:
    return bool(cfg.get("knowledge.ascend.enabled", True))


def _ascend_max_entries(cfg: Config) -> int:
    limit = cfg.get("knowledge.ascend.max_entries", 4)
    return limit if type(limit) is int and limit > 0 else 4


def system_prompt(cfg: Config) -> str:
    """The planner's fixed instructions: the orchestration contract plus the lever catalogue."""
    text = load_prompt("orchestration.md")
    if cfg.get("prompts.include_levers", True):
        text = text.rstrip() + "\n\n---\n\n" + load_prompt("levers_ascend.md")
    if _ascend_references_enabled(cfg):
        from .ascend_kb import catalogue

        text = text.rstrip() + "\n\n---\n\n" + catalogue()
    return text


def _section(title: str, body: Any, *, limit: int = 6000) -> str:
    if isinstance(body, str):
        rendered = body
    else:
        rendered = json.dumps(body, indent=1, ensure_ascii=False, default=str)
    if len(rendered) > limit:
        rendered = rendered[:limit] + f"\n… ({len(rendered) - limit} more characters)"
    return f"=== {title} ===\n{rendered}\n"


def _metric_line(state: SessionState, cfg: Config) -> str:
    metric = str(cfg.get("objective.primary_metric", "output_tps"))
    baseline = state.baseline_record.primary(metric) if state.baseline_record else None
    current = state.current_metric
    gain = None
    if baseline and current is not None:
        gain = gain_pct(current, baseline, metric=metric)
    return (
        f"- primary metric: {metric}\n"
        f"- stock baseline: {baseline if baseline is None else round(baseline, 2)}\n"
        f"- current validated stack: {current if current is None else round(current, 2)}"
        f"{'' if gain is None else f' ({gain:+.2f}% vs baseline)'}\n"
        f"- baseline accuracy: {state.baseline_accuracy}"
    )


def _attempts_table(state: SessionState) -> str:
    rows = ["id | intent | lever | status | gain % | note"]
    for attempt in state.attempts[-MAX_ATTEMPTS_SHOWN:]:
        note = attempt.rule or attempt.reason
        gain = "" if attempt.gain_pct is None else f"{attempt.gain_pct:.2f}"
        rows.append(
            f"{attempt.id} | {short(attempt.intent_type + ' ' + attempt.name, 70)} | {attempt.lever or '-'} | "
            f"{attempt.status} | {gain} | {short(note, 150)}"
        )
    return "\n".join(rows)


def _kb_section(state: SessionState) -> str:
    hit = state.kb_hit or {}
    if not hit:
        return "(no earlier session on a similar stack)"
    lines = [f"match confidence {hit.get('confidence')} (ignored fields: {', '.join(hit.get('dropped_fields') or []) or 'none'})"]
    if hit.get("best_metric") is not None:
        lines.append(f"earlier best {hit.get('metric_name', 'metric')}: {hit.get('best_metric')}")
    for lesson in (hit.get("lessons") or [])[:10]:
        lines.append(f"- [{lesson.get('kind')}] {short(lesson.get('text', ''), 220)}")
    if hit.get("best_config"):
        lines.append("earlier best configuration: " + json.dumps(hit.get("best_config"), ensure_ascii=False, default=str)[:1500])
    return "\n".join(lines)


def build_prompt(state: SessionState, cfg: Config, budget: Budget, inbox: list[dict[str, Any]]) -> str:
    """The user prompt for one planner turn."""
    metric = str(cfg.get("objective.primary_metric", "output_tps"))
    directive = PHASE_DIRECTIVES.get(state.phase, "")
    parts: list[str] = []
    parts.append(
        _section(
            "Session",
            {
                "model": cfg.get("model.path"),
                "precision": cfg.get("model.precision"),
                "hardware": state.identity.get("hardware") or cfg.get("hardware.type"),
                "framework": f"{cfg.get('framework.name')} {state.identity.get('framework_version') or ''}".strip(),
                "tensor_parallel": cfg.get("model.tensor_parallel"),
                "workload": cfg.section("workload"),
                "slo": cfg.section("slo"),
            },
        )
    )
    levers = {name: bool(cfg.get(f"levers.{name}", True)) for name in ("config", "quantization", "speculative", "source_patch", "kernel")}
    budget_view = {
        "elapsed": fmt_duration(state.elapsed_charged_sec),
        "session_remaining": fmt_duration(budget.remaining_session_s()),
        "phase_remaining": None if budget.remaining_phase_s() == float("inf") else fmt_duration(budget.remaining_phase_s()),
        "typical_measurement_cost": fmt_duration(budget._measurement_cost_s()),
    }
    parts.append(
        _section(
            "Phase",
            f"{state.phase}, cycle {state.cycle} of {cfg.get('session.max_cycles')}. Enabled levers: "
            + ", ".join(name for name, on in levers.items() if on)
            + ".\n"
            + directive,
        )
    )
    parts.append(_section("Budget", budget_view))
    parts.append(_section("Baseline and current best", _metric_line(state, cfg)))
    parts.append(_section("Accepted stack (bottom = latest; STACK = carried, not yet validated)", _stack_view(state)))
    stages = pd_stage_evidence((state.current_record or {}).get("rounds", []))
    if stages:
        parts.append(_section("PD evidence from timed rounds of the validated stack", stages))
    profile = state.profile or {}
    parts.append(
        _section(
            "Kernel heads (share of NPU time)",
            {
                "heads": [{k: row.get(k) for k in ("role", "name", "pct", "priority", "count")} for row in (profile.get("heads") or [])][:8],
                "top_kernels": [{k: row.get(k) for k in ("role", "name", "pct")} for row in (profile.get("top_kernels") or [])][:10],
                "source": profile.get("source", "no profile yet"),
            }
            if profile
            else "no profile yet",
        )
    )
    if profile.get("by_role"):
        role_heads = {
            role: [{k: row.get(k) for k in ("name", "pct", "count")} for row in data.get("top_kernels", [])[:5]]
            for role, data in profile["by_role"].items()
        }
        parts.append(_section("Top operators within each PD role", role_heads))
        overlap = {role: data["moe_overlap"][:8] for role, data in profile["by_role"].items() if data.get("moe_overlap")}
        if overlap:
            parts.append(_section("Communication and expert GEMM interval unions by trace (microseconds)", overlap))
        parts.append(_section("Profile interpretation",
            "Shares are sums of device durations within each role. For decode MoE, compare exposed "
            "dispatch/combine and collective intervals with expert GEMM on the same rank and step. Time outside expert GEMM can still overlap other work. "
            "Request expert token counts and batch shapes before choosing a kernel variant. For MTP "
            "compare verification time per round divided by emitted tokens per round. State which "
            "required evidence is missing. For TTFT, separate prefill queue, compute and transfer."))
    parts.append(_section("Knowledge base", _kb_section(state)))
    if _ascend_references_enabled(cfg):
        from .ascend_kb import turn_section

        references = turn_section(
            phase=state.phase,
            levers=tuple(name for name, on in levers.items() if on),
            limit=_ascend_max_entries(cfg),
        )
        if references:
            parts.append(
                _section(
                    "Ascend knowledge references (author-reported, not measured here)",
                    references,
                )
            )
    parts.append(_section("Planner notes", state.memory.get("notes") or "(none)"))
    parts.append(_section("Recent attempts", _attempts_table(state)))
    parts.append(_section("Observations since your last turn", inbox or "(none)"))
    parts.append(
        _section(
            "Your task",
            "Return one JSON object: {\"intents\": [...]} with at most 2 intents. "
            "Accepted intent types now: "
            + ", ".join(sorted(_allowed(state.phase)))
            + ". A `remember` intent may accompany any other intent.",
        )
    )
    return "\n".join(parts)


def _allowed(phase: str) -> list[str]:
    from .policy import PHASE_ALLOWLIST

    return list(PHASE_ALLOWLIST.get(phase, []))


def _stack_view(state: SessionState) -> str:
    from .phases import summarize_stack

    rows = summarize_stack(state)
    if not rows:
        return "(stock configuration)"
    lines = []
    for row in rows:
        change = json.dumps(row["change"], ensure_ascii=False, default=str)
        lines.append(f"{row['index']}. [{row['verdict']}] {row['name']} ({row['lever']}, {row['gain_pct']:+.2f}%): {short(change, 300)}")
    return "\n".join(lines)
