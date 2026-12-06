"""The optimization stack: the base configuration plus every accepted change, replayed in order.

The stack is never stored as a whole. It is rebuilt from the base configuration
in the target file and the recorded changes, so a resumed session cannot drift
from what was actually measured.
"""

from __future__ import annotations

from typing import Any

from .config import Config
from .intents import apply_explore_config, cli_key
from .state import SessionState
from .util import fingerprint


def base_stack_config(cfg: Config) -> dict[str, Any]:
    """The stock configuration: ``{"serve_args", "additional_config", "env"}``.

    Serve argument names are normalized to vLLM's CLI style so that
    ``max_num_seqs`` and ``max-num-seqs`` are the same key.
    """
    serve_args = {cli_key(k): v for k, v in (cfg.get("base.serve_args") or {}).items()}
    return {
        "serve_args": serve_args,
        "additional_config": dict(cfg.get("base.additional_config") or {}),
        "env": dict(cfg.get("base.env") or {}),
    }


def _config_changes(step_change: dict[str, Any]) -> bool:
    return any(key in step_change for key in ("set_args", "remove_args", "set_additional", "remove_additional", "set_env", "unset_env"))


def stack_config_at(state: SessionState, cfg: Config) -> dict[str, Any]:
    """Replay every accepted change on top of the base configuration.

    A source or kernel step puts its worktree on ``PYTHONPATH`` so that the
    server imports the patched ``vllm_ascend``; the latest such step wins.
    """
    config = base_stack_config(cfg)
    for step in state.stack:
        if step.lever in ("config", "quantization", "speculative") and _config_changes(step.change):
            config = apply_explore_config(config, step.change)
        elif step.lever in ("source_patch", "kernel"):
            # A local worktree is for analysis; a remote server must import from
            # its own worktree. Operator activation variables are part of the step.
            worktree = step.change.get("remote_worktree") if cfg.get("executor.kind") == "ssh" else step.change.get("worktree")
            if worktree:
                config["env"]["PYTHONPATH"] = str(worktree)
            if cfg.get("executor.kind") == "ssh":
                config["env"].update({str(k): str(v) for k, v in (step.change.get("remote_env") or {}).items()})
    return config


def with_change(stack_config: dict[str, Any], payload: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Apply an ``explore_config`` payload; return the resulting configuration and its fingerprint."""
    candidate = apply_explore_config(stack_config, payload)
    return candidate, fingerprint(candidate)


def diff_configs(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Human-readable differences between two stack configurations."""
    lines: list[str] = []
    for bucket, label in (("serve_args", "arg"), ("additional_config", "additional-config"), ("env", "env")):
        old, new = before.get(bucket, {}), after.get(bucket, {})
        for key in sorted(set(old) | set(new)):
            if key not in old:
                lines.append(f"+{label} {key}={new[key]!r}")
            elif key not in new:
                lines.append(f"-{label} {key}")
            elif old[key] != new[key]:
                lines.append(f"~{label} {key}: {old[key]!r} -> {new[key]!r}")
    return lines
