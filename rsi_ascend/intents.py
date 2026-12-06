"""Typed intents: the only thing an orchestration reply may ask the coordinator to do.

The planner writes free-form reasoning, but the coordinator ignores everything
except one JSON envelope:

    {"intents": [{"intent_type": "explore_config", "payload": {...}}, ...]}

Free text is never executed. Structural problems are reported as policy
denials so the planner can fix its next reply.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

INTENT_TYPES = ("explore_config", "patch_source", "delegate_kernel", "profile", "rebaseline", "remember", "finish")

STATUS_OK = "ok"  # at least one syntactically typed intent was found
STATUS_EMPTY = "empty"  # a valid envelope with no intents: not a successful turn
STATUS_INVALID = "invalid"  # no envelope could be found

MAX_NOTES = 20
MAX_NOTE_CHARS = 300


def cli_key(key: str) -> str:
    """Normalize a serve-argument name to vLLM's CLI style: ``max_num_seqs`` -> ``max-num-seqs``."""
    return str(key).strip().replace("_", "-")


@dataclass
class Intent:
    type: str
    payload: dict[str, Any] = field(default_factory=dict)
    lever: str | None = None  # filled by the policy engine
    expected_cost_s: float | None = None  # filled by the budget
    raw: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        if self.type == "explore_config":
            parts: list[str] = []
            for key in ("set_args", "set_additional", "set_env"):
                for name, value in (self.payload.get(key) or {}).items():
                    parts.append(f"{key[:-4]}{name}={value}")
            for key in ("remove_args", "remove_additional", "unset_env"):
                parts.extend(f"-{name}" for name in self.payload.get(key) or [])
            return ", ".join(parts) or "(no changes)"
        if self.type == "patch_source":
            return str(self.payload.get("instruction", ""))[:160]
        if self.type == "delegate_kernel":
            return f"{self.payload.get('kernel', '?')} via {self.payload.get('backend', 'default')}"
        if self.type == "finish":
            return f"finish: {self.payload.get('reason', '')}"
        return self.type


@dataclass
class HarvestResult:
    intents: list[Intent] = field(default_factory=list)
    status: str = STATUS_INVALID
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK


# ----- envelope extraction ---------------------------------------------------------


def _balanced_objects(text: str) -> list[dict[str, Any]]:
    """Parse every top-level ``{...}`` in ``text`` (last one first), tolerating surrounding prose."""
    found: list[dict[str, Any]] = []
    depth = 0
    start = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            if depth > 0:
                depth -= 1
                if depth == 0:
                    try:
                        import json

                        obj = json.loads(text[start : index + 1])
                    except ValueError:
                        continue
                    if isinstance(obj, dict):
                        found.append(obj)
    found.reverse()
    return found


def _candidates(text: str) -> list[dict[str, Any]]:
    """Possible envelopes, most likely first."""
    stripped = text.strip()
    objects: list[dict[str, Any]] = []
    seen: list[str] = []

    def add(obj: Any) -> None:
        if isinstance(obj, dict):
            key = repr(sorted(obj.keys()))
            if key not in seen:
                seen.append(key)
                objects.append(obj)

    import json
    import re

    fences = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.S)
    for block in reversed(fences):
        try:
            add(json.loads(block))
        except ValueError:
            continue
    try:
        add(json.loads(stripped))
    except ValueError:
        pass
    for obj in _balanced_objects(stripped):
        add(obj)
    return objects


def harvest_intents(text: str) -> HarvestResult:
    """Extract typed intents from a planner reply.

    Takes the last valid envelope when several are present: planners often
    quote an example payload before answering.
    """
    if not text or not text.strip():
        return HarvestResult(status=STATUS_INVALID, detail="empty reply")
    for obj in _candidates(text):
        if "intents" in obj:
            raw_list = obj.get("intents")
            if not isinstance(raw_list, list):
                continue
            if not raw_list:
                return HarvestResult(status=STATUS_EMPTY, detail="envelope with an empty intents list")
            intents, problems = [], []
            for item in raw_list:
                if not isinstance(item, dict) or not isinstance(item.get("intent_type"), str):
                    problems.append(f"item is not an intent object: {str(item)[:80]}")
                    continue
                payload = item.get("payload")
                intents.append(
                    Intent(
                        type=item["intent_type"],
                        payload=payload if isinstance(payload, dict) else {},
                        raw=item,
                    )
                )
            if intents:
                result = HarvestResult(intents=intents, status=STATUS_OK)
                if problems:
                    result.detail = "ignored: " + "; ".join(problems)
                return result
            return HarvestResult(status=STATUS_INVALID, detail="; ".join(problems) or "no typed intents")
        if isinstance(obj.get("intent_type"), str):
            payload = obj.get("payload")
            return HarvestResult(
                intents=[Intent(type=obj["intent_type"], payload=payload if isinstance(payload, dict) else {}, raw=obj)],
                status=STATUS_OK,
            )
    return HarvestResult(status=STATUS_INVALID, detail="no JSON envelope with `intents` found")


# ----- structural validation -------------------------------------------------------


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _string_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def validate_payload(intent: Intent) -> list[str]:
    """Return structural problems; an empty list means the payload is well formed."""
    p = intent.payload
    problems: list[str] = []
    if intent.type == "explore_config":
        for key in ("set_args", "set_additional", "set_env"):
            if key in p and not isinstance(p[key], dict):
                problems.append(f"{key} must be an object")
        for key in ("remove_args", "remove_additional", "unset_env"):
            if key in p and not _string_list(p[key]):
                problems.append(f"{key} must be a list of strings")
        for key in ("set_args", "set_additional", "set_env"):
            for name, value in (p[key] if isinstance(p.get(key), dict) else {}).items():
                if not str(name).strip():
                    problems.append(f"{key} has an empty name")
                if key == "set_args" and not (_is_scalar(value) or _string_list(value)):
                    problems.append(f"set_args.{name} must be a scalar or a list of strings")
                if key != "set_args" and not _is_scalar(value):
                    problems.append(f"{key}.{name} must be a scalar")
        if p.get("expected_gain_pct") is not None and not isinstance(p["expected_gain_pct"], (int, float)):
            problems.append("expected_gain_pct must be a number")
        if not any(isinstance(p.get(key), (dict, list)) and p[key] for key in ("set_args", "remove_args", "set_additional", "remove_additional", "set_env", "unset_env")):
            problems.append("explore_config changes nothing")
    elif intent.type == "patch_source":
        instruction = p.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            problems.append("instruction must be a non-empty string")
        if "files_hint" in p and not _string_list(p["files_hint"]):
            problems.append("files_hint must be a list of strings")
    elif intent.type == "delegate_kernel":
        kernel = p.get("kernel")
        if not isinstance(kernel, str) or not kernel.strip():
            problems.append("kernel must be a non-empty string (operator or kernel name)")
        if "backend" in p and p["backend"] not in (None, "agent", "ops-perf-optimize", "triton-op-generator", "mock"):
            problems.append("backend must be agent, ops-perf-optimize or triton-op-generator")
        target_path = p.get("target_path")
        if target_path is not None:
            if not isinstance(target_path, str) or not target_path.strip():
                problems.append("target_path must be a non-empty relative path when provided")
            elif target_path.startswith(("/", "\\")) or (len(target_path) > 1 and target_path[1] == ":") or ".." in target_path.replace("\\", "/").split("/"):
                problems.append("target_path must stay inside the framework checkout")
        for key in ("evidence", "note"):
            if key in p and p[key] is not None and not isinstance(p[key], str):
                problems.append(f"{key} must be a string")
    elif intent.type == "remember":
        notes = p.get("notes")
        if not _string_list(notes) or not notes:
            problems.append("notes must be a non-empty list of strings")
        else:
            stripped = [n.strip() for n in notes]
            if any(not n for n in stripped):
                problems.append("notes must not contain empty strings")
            if len(stripped) > MAX_NOTES:
                problems.append(f"at most {MAX_NOTES} notes are kept")
            if any(len(n) > MAX_NOTE_CHARS for n in stripped):
                problems.append(f"each note must be at most {MAX_NOTE_CHARS} characters")
    elif intent.type == "finish":
        if "reason" in p and p["reason"] is not None and not isinstance(p["reason"], str):
            problems.append("reason must be a string")
    elif intent.type in ("profile", "rebaseline"):
        extra = set(p) - {"reason"}
        if extra:
            problems.append(f"unexpected payload keys: {sorted(extra)}")
    return problems


def apply_explore_config(stack_config: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Return the stack configuration that results from applying an ``explore_config`` payload.

    ``stack_config`` is ``{"serve_args": {...}, "additional_config": {...}, "env": {...}}`` with
    serve argument keys already in CLI style. The input is not modified.
    """
    result: dict[str, Any] = {
        "serve_args": dict(stack_config.get("serve_args", {})),
        "additional_config": dict(stack_config.get("additional_config", {})),
        "env": dict(stack_config.get("env", {})),
    }
    for key, value in (payload.get("set_args") or {}).items():
        result["serve_args"][cli_key(key)] = value
    for key in payload.get("remove_args") or []:
        result["serve_args"].pop(cli_key(key), None)
    for key, value in (payload.get("set_additional") or {}).items():
        result["additional_config"][str(key)] = value
    for key in payload.get("remove_additional") or []:
        result["additional_config"].pop(str(key), None)
    for key, value in (payload.get("set_env") or {}).items():
        result["env"][str(key)] = value
    for key in payload.get("unset_env") or []:
        result["env"].pop(str(key), None)
    return result


def touched_names(payload: dict[str, Any]) -> list[str]:
    """Names an ``explore_config`` payload touches, in a form the lever classifier can inspect."""
    names: list[str] = []
    names.extend(cli_key(k) for k in (payload.get("set_args") or {}))
    names.extend(str(k) for k in (payload.get("set_additional") or {}))
    names.extend(str(k) for k in (payload.get("set_env") or {}))
    names.extend(cli_key(k) for k in (payload.get("remove_args") or []))
    names.extend(str(k) for k in (payload.get("remove_additional") or []))
    names.extend(str(k) for k in (payload.get("unset_env") or []))
    return names
