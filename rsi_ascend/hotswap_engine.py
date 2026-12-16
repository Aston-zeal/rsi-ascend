"""Engine-side hot-swap bootstrap with command-driven capabilities.

The bootstrap runs inside the served process. It reads a JSON capability
document (path in ``RSI_HOTSWAP_CAPABILITIES``) and registers, for
``rsi_ascend.hotswap.HotSwapService``:

* policy appliers, each with an apply and a restore command;
* the module allowlist for tier-2 code replacement;
* the invalidate, rebuild-graphs, quiesce, resume and reversible weights hooks.

Every hook is an argv command: JSON input on stdin, JSON output on stdout, and
a non-zero exit, a timeout or unreadable output is a failure. ``{python}`` in an
argv is replaced by the running interpreter and commands run in the capability
file's directory, so engine knowledge stays in operator-supplied scripts and
this package stays engine-agnostic.

Capability document::

    {
      "timeout_s": 30,
      "identity": {"engine": "vllm-ascend"},
      "policy": [
        {"key": "serve_args.max-num-seqs",
         "apply_command": ["{python}", "hooks.py", "apply-policy"],
         "restore_command": ["{python}", "hooks.py", "restore-policy"]}
      ],
      "code_modules": ["vllm_ascend.ops.fused_moe"],
      "invalidate_command": ["{python}", "hooks.py", "invalidate"],
      "rebuild_graphs_command": ["{python}", "hooks.py", "rebuild-graphs"],
      "quiesce_command": ["{python}", "hooks.py", "quiesce"],
      "resume_command": ["{python}", "hooks.py", "resume"],
      "refresh_weights_command": ["{python}", "hooks.py", "refresh-weights"],
      "restore_weights_command": ["{python}", "hooks.py", "restore-weights"]
    }

Hook protocols: a policy apply command reads ``{"key", "value"}`` and prints
``{"previous": ...}``; a restore command reads ``{"key", "value"}`` with the
previous value; invalidate reads ``{"modules": [...]}``; quiesce, resume and
rebuild-graphs read ``{}``; the weights commands read the tier-3 request and the
stored activation respectively and print a JSON receipt.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .hotswap import HotSwapService, PolicyApplier, serve

CAPABILITIES_ENV = "RSI_HOTSWAP_CAPABILITIES"
DEFAULT_TIMEOUT_S = 60.0
_COMMAND_KEYS = (
    "invalidate_command",
    "rebuild_graphs_command",
    "quiesce_command",
    "resume_command",
    "refresh_weights_command",
    "restore_weights_command",
)


class CapabilityError(ValueError):
    """The capability document or a hook command is invalid."""


class HookError(RuntimeError):
    """A hook command failed; the service turns this into a refusal or isolation."""


def _argv(value: object, name: str) -> list[str]:
    if not isinstance(value, (list, tuple)) or not value or any(
        not isinstance(part, str) or not part for part in value
    ):
        raise CapabilityError(f"{name} must be a non-empty argv list of strings")
    return [str(part) for part in value]


def load_capabilities(path: str | Path) -> dict[str, Any]:
    """Read and validate one capability document."""
    path = Path(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise CapabilityError(f"cannot read the capability document {path}: {exc}") from exc
    if not isinstance(document, Mapping):
        raise CapabilityError("the capability document must be an object")
    timeout = document.get("timeout_s", DEFAULT_TIMEOUT_S)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise CapabilityError("timeout_s must be a positive number")
    policy = document.get("policy", [])
    if not isinstance(policy, (list, tuple)):
        raise CapabilityError("policy must be a list")
    appliers = []
    seen = set()
    for index, entry in enumerate(policy):
        if not isinstance(entry, Mapping):
            raise CapabilityError(f"policy[{index}] must be an object")
        key = entry.get("key")
        if not isinstance(key, str) or not key.strip():
            raise CapabilityError(f"policy[{index}] needs a key")
        if key in seen:
            raise CapabilityError(f"duplicate policy key: {key}")
        seen.add(key)
        appliers.append({
            "key": key,
            "apply_command": _argv(entry.get("apply_command"), f"policy[{index}].apply_command"),
            "restore_command": _argv(entry.get("restore_command"), f"policy[{index}].restore_command"),
        })
    modules = document.get("code_modules", [])
    if not isinstance(modules, (list, tuple)) or any(
        not isinstance(name, str) or not name.strip() for name in modules
    ):
        raise CapabilityError("code_modules must be a list of dotted module names")
    commands = {name: _argv(document[name], name) for name in _COMMAND_KEYS if document.get(name) is not None}
    if ("refresh_weights_command" in commands) != ("restore_weights_command" in commands):
        raise CapabilityError("the weights hooks must be registered together")
    identity = document.get("identity", {})
    if not isinstance(identity, Mapping):
        raise CapabilityError("identity must be an object")
    return {
        "path": str(path),
        "directory": str(path.parent),
        "timeout_s": float(timeout),
        "policy": appliers,
        "code_modules": [str(name) for name in modules],
        "commands": commands,
        "identity": dict(identity),
    }


def _render(argv: Sequence[str]) -> list[str]:
    return [sys.executable if part == "{python}" else part for part in argv]


def _run(argv: Sequence[str], *, cwd: str, timeout_s: float, payload: Mapping[str, Any]) -> Any:
    command = _render(argv)
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            input=json.dumps(payload, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise HookError(f"hook {command[0]!r} could not run: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()[-400:]
        raise HookError(f"hook {command[0]!r} exited with {completed.returncode}: {detail}")
    text = completed.stdout.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError as exc:
        raise HookError(f"hook {command[0]!r} printed no JSON") from exc


def build_service(token: str, capabilities: Mapping[str, Any]) -> HotSwapService:
    """Register the declared capabilities on a service."""
    directory = str(capabilities["directory"])
    timeout_s = float(capabilities["timeout_s"])
    commands = capabilities["commands"]

    def command(name: str, payload: Mapping[str, Any]) -> Any:
        return _run(commands[name], cwd=directory, timeout_s=timeout_s, payload=payload)

    def apply_policy(entry: Mapping[str, Any], value: Any) -> Any:
        result = _run(entry["apply_command"], cwd=directory, timeout_s=timeout_s,
                      payload={"key": entry["key"], "value": value})
        if not isinstance(result, Mapping) or "previous" not in result:
            raise HookError(f"policy hook for {entry['key']!r} printed no previous value")
        return result["previous"]

    def restore_policy(entry: Mapping[str, Any], previous: Any) -> None:
        _run(entry["restore_command"], cwd=directory, timeout_s=timeout_s,
             payload={"key": entry["key"], "value": previous})

    policy = [
        PolicyApplier(
            key=entry["key"],
            apply=lambda value, entry=entry: apply_policy(entry, value),
            restore=lambda previous, entry=entry: restore_policy(entry, previous),
        )
        for entry in capabilities["policy"]
    ]
    kwargs: dict[str, Any] = {
        "policy": policy,
        "code_modules": capabilities["code_modules"],
        "identity": capabilities["identity"],
    }
    if "invalidate_command" in commands:
        kwargs["invalidate"] = lambda modules: command("invalidate_command", {"modules": list(modules)})
    if "rebuild_graphs_command" in commands:
        kwargs["rebuild_graphs"] = lambda: command("rebuild_graphs_command", {})
    if "quiesce_command" in commands:
        kwargs["quiesce"] = lambda: command("quiesce_command", {})
    if "resume_command" in commands:
        kwargs["resume"] = lambda: command("resume_command", {})
    if "refresh_weights_command" in commands:
        kwargs["refresh_weights"] = lambda request: command("refresh_weights_command", request)
        kwargs["restore_weights"] = lambda activation: command("restore_weights_command", activation)
    return HotSwapService(token=token, **kwargs)


def serve_from_env(**overrides: Any):
    """Start the control endpoint from the environment; ``None`` without a token.

    With ``RSI_HOTSWAP_CAPABILITIES`` set, the declared hooks are registered;
    otherwise the service starts with the module allowlist from
    ``RSI_HOTSWAP_MODULES`` and no other capability.
    """
    from .hotswap import ENDPOINT_FILE_ENV, MODULES_ENV, TOKEN_ENV

    token = os.environ.get(TOKEN_ENV)
    if not token:
        return None
    path = os.environ.get(CAPABILITIES_ENV)
    endpoint_file = os.environ.get(ENDPOINT_FILE_ENV) or None
    if path:
        service = build_service(token, load_capabilities(path))
    else:
        modules = [part.strip() for part in (os.environ.get(MODULES_ENV) or "").split(",") if part.strip()]
        service = HotSwapService(token=token, code_modules=modules, **overrides)
    return serve(service, endpoint_file=endpoint_file)
