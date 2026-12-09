"""Policy gate: every intent passes structural checks, lever rules and admission before it runs.

A denial always names the rule and carries a one-line hint, so the planner's
next attempt is a fix rather than a repeat.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import PROTECTED_SERVE_ARGS, Config
from .intents import INTENT_TYPES, Intent, apply_explore_config, touched_names, validate_payload
from .state import SessionState
from .time_budget import Budget
from .util import fingerprint

# Which intents each phase accepts. Phases with an empty set are coordinator-owned.
PHASE_ALLOWLIST: dict[str, frozenset[str]] = {
    "PRELUDE": frozenset(),
    "ENABLEMENT": frozenset({"explore_config", "remember", "finish"}),
    "FRAMEWORK": frozenset({"explore_config", "patch_source", "profile", "rebaseline", "remember", "finish"}),
    "KERNEL": frozenset({"delegate_kernel", "profile", "rebaseline", "remember", "finish"}),
    "SWEEP": frozenset(),
    "CYCLE_END": frozenset(),
    "CLOSE": frozenset(),
}

LEVER_CLASSES = ("config", "quantization", "speculative")

QUANT_ARG_KEYS = frozenset({"dtype", "quantization", "kv-cache-dtype", "quantization-param-path"})
SPEC_ARG_KEYS = frozenset(
    {
        "speculative-config",
        "rsi_pd_decode_mtp_tokens",
        "speculative-model",
        "num-speculative-tokens",
        "speculative-num-steps",
        "speculative-eagle-topk",
        "speculative-num-draft-tokens",
        "speculative-draft-tensor-parallel-size",
        "speculative-max-model-len",
    }
)
_QUANT_HINTS = ("quant", "w8a8", "int8", "fp8", "kv_cache_dtype", "kv-cache-dtype")
_SPEC_HINTS = ("spec", "mtp", "draft", "eagle", "ngram", "lookahead")


@dataclass(frozen=True)
class PolicyDenied:
    rule: str
    reason: str
    hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"rule": self.rule, "reason": self.reason, "hint": self.hint}


def lever_classes(intent: Intent) -> set[str]:
    """Lever classes an ``explore_config`` payload touches; empty for other intent types."""
    if intent.type != "explore_config":
        return set()
    classes: set[str] = set()
    for raw in touched_names(intent.payload):
        name = raw.lower()
        if name in QUANT_ARG_KEYS or any(hint in name for hint in _QUANT_HINTS):
            classes.add("quantization")
        elif name in SPEC_ARG_KEYS or any(hint in name for hint in _SPEC_HINTS):
            classes.add("speculative")
        else:
            classes.add("config")
    return classes


def classify_lever(intent: Intent) -> str | None:
    """The single lever class of an intent, or ``None`` when it touches several (or none)."""
    if intent.type == "patch_source":
        return "source_patch"
    if intent.type == "delegate_kernel":
        return "kernel"
    classes = lever_classes(intent)
    return next(iter(classes)) if len(classes) == 1 else None


class PolicyEngine:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    # ----- lists from the target file ------------------------------------------------
    def _denylist(self, bucket: str) -> set[str]:
        return {str(x).lower() for x in (self.cfg.get(f"levers.denylist.{bucket}") or [])}

    def _allowlist(self, bucket: str) -> set[str] | None:
        value = self.cfg.get(f"levers.allowlist.{bucket}")
        return {str(x).lower() for x in value} if value else None

    # ----- the gate ---------------------------------------------------------------------
    def validate(self, intent: Intent, state: SessionState, budget: Budget, stack_config: dict[str, Any]) -> tuple[Intent | None, PolicyDenied | None]:
        """Return the accepted intent with its lever and cost filled in, or the denial that stops it."""
        problems = validate_payload(intent)
        if problems:
            return None, PolicyDenied("schema_invalid", "; ".join(problems), "Fix the payload shape; see the intent schema in the instructions.")

        if intent.type not in INTENT_TYPES:
            return None, PolicyDenied("unknown_intent_type", f"`{intent.type}` is not a known intent type", f"Use one of: {', '.join(INTENT_TYPES)}.")
        allowed = PHASE_ALLOWLIST.get(state.phase, frozenset())
        # This single config mutation belongs to the coordinator-owned Decode route.
        route = state.memory.get("decode_route", {})
        planned = route.get("mtp_control") or {}
        depth_only = (state.phase == "KERNEL" and route.get("next") == "mtp"
                      and route.get("in_flight") == state.next_attempt_id() and "trial_depth" in planned
                      and intent.type == "explore_config" and set(intent.payload) == {"name", "set_env"}
                      and intent.payload["set_env"] == {"RSI_PD_DECODE_MTP_TOKENS": str(planned["trial_depth"])})
        if intent.type not in allowed and not depth_only:
            return None, PolicyDenied(
                "phase_incompatible",
                f"`{intent.type}` cannot run in phase {state.phase}",
                f"In {state.phase} the coordinator accepts: {', '.join(sorted(allowed)) or 'nothing; the phase is coordinator-owned'}.",
            )

        lever = classify_lever(intent)
        if intent.type == "explore_config":
            classes = lever_classes(intent)
            if len(classes) > 1:
                return None, PolicyDenied(
                    "atomic_required",
                    f"one intent may touch one lever class; this touches {sorted(classes)}",
                    "Split the change into one intent per lever class so each can be measured on its own.",
                )
            denial = self._check_explore_payload(intent)
            if denial:
                return None, denial

        if lever and self.cfg.get(f"levers.{lever}", True) is False:
            return None, PolicyDenied("lever_disabled", f"lever `{lever}` is disabled in the target file", "Pick a lever that is enabled.")

        if intent.type == "patch_source":
            for hint in intent.payload.get("files_hint") or []:
                candidate = Path(str(hint))
                if (candidate.is_absolute() or bool(candidate.root)) and not self._inside_work_dir(candidate):
                    return None, PolicyDenied("path_outside_session", f"`{hint}` is outside the session work directory", "Use a path relative to the framework checkout.")

        if intent.type == "explore_config":
            candidate = apply_explore_config(stack_config, intent.payload)
            fp = fingerprint(candidate)
            tried = state.fingerprints_tried()
            if fp in tried:
                earlier = next(a for a in state.attempts if a.fingerprint == fp)
                return None, PolicyDenied(
                    "duplicate_config",
                    f"this exact stack configuration was already tried as {earlier.id} ({earlier.status})",
                    "Change at least one value; a kept change on a new base gives a new fingerprint.",
                )
            intent.payload["_fingerprint"] = fp
            intent.payload["_stack_config"] = candidate

        cost = budget.expected_cost_s(intent)
        rule, explanation = budget.admit(cost)
        if rule:
            return None, PolicyDenied(rule, explanation, "Propose a cheaper action or send a `finish` intent.")
        intent.expected_cost_s = cost
        intent.lever = lever
        return intent, None

    def _inside_work_dir(self, path: Path) -> bool:
        try:
            return path.resolve().is_relative_to(self.cfg.work_dir())
        except OSError:
            return False

    def _check_explore_payload(self, intent: Intent) -> PolicyDenied | None:
        payload = intent.payload
        protected = {p.lower() for p in PROTECTED_SERVE_ARGS}
        deny_args, deny_add, deny_env = self._denylist("serve_args"), self._denylist("additional_config"), self._denylist("env")
        allow_args, allow_add, allow_env = self._allowlist("serve_args"), self._allowlist("additional_config"), self._allowlist("env")

        for key in list(payload.get("set_args") or {}) + list(payload.get("remove_args") or []):
            low = str(key).lower().replace("_", "-")
            if low in protected:
                return PolicyDenied("protected_field", f"`{key}` defines what is measured and may not be changed", "Change a performance knob instead.")
            if low in deny_args:
                return PolicyDenied("denylisted", f"serve argument `{key}` is denylisted in the target file")
            if allow_args is not None and low not in allow_args:
                return PolicyDenied("not_allowlisted", f"serve argument `{key}` is not in the allowlist")
        for key in list(payload.get("set_additional") or {}) + list(payload.get("remove_additional") or []):
            low = str(key).lower()
            if low in deny_add:
                return PolicyDenied("denylisted", f"additional-config key `{key}` is denylisted in the target file")
            if allow_add is not None and low not in allow_add:
                return PolicyDenied("not_allowlisted", f"additional-config key `{key}` is not in the allowlist")
        for key in list(payload.get("set_env") or {}) + list(payload.get("unset_env") or []):
            low = str(key).lower()
            if low in deny_env:
                return PolicyDenied("denylisted", f"environment variable `{key}` is denylisted in the target file")
            if allow_env is not None and low not in allow_env:
                return PolicyDenied("not_allowlisted", f"environment variable `{key}` is not in the allowlist")
        return None
