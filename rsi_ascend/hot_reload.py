"""Harness side of the hot-update protocol: plan, apply, verify and roll back.

The session talks to the in-process control service (``rsi_ascend.hotswap``)
through the executor's HTTP transport, so the same code works on a local Ascend
host and over SSH. It never restarts a process and never invents a result: a
change is applied only when the service reports the capability, and the
coordinator still measures the candidate afterwards.

Planning rules:

* identical configuration: reuse the resident service;
* changed serving arguments or plugin options: ``tier-1``, but only for leaf
  keys the service declares hot-applicable;
* a changed ``PYTHONPATH`` worktree: ``tier-2``, but only when every file that
  differs between the resident and candidate worktrees maps to an allowlisted
  module;
* anything else (environment variables, unknown keys, changed files outside the
  allowlist, an isolated service): cold start.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Config
from .executor import ExecError, Executor


class HotReloadError(Exception):
    """A hot-update step could not be planned, applied or verified."""


@dataclass(frozen=True)
class ChangePlan:
    """What the next candidate needs from the resident service."""

    kind: str  # "reuse" | "tier-1" | "tier-2" | "cold"
    payload: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "reason": self.reason, "payload": self.payload}


@dataclass(frozen=True)
class Activation:
    """The receipt of one applied change."""

    tier: str
    seconds: float
    generation: int
    receipt: dict[str, Any]
    isolated: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "seconds": round(self.seconds, 3),
            "generation": self.generation,
            "isolated": self.isolated,
            "receipt": self.receipt,
        }


_MISSING = object()


def _leaf_changes(before: Mapping[str, Any], after: Mapping[str, Any], prefix: str, out: dict[str, tuple[Any, Any]]) -> None:
    for key in sorted(set(before) | set(after)):
        old = before.get(key, _MISSING)
        new = after.get(key, _MISSING)
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(old, Mapping) and isinstance(new, Mapping):
            _leaf_changes(old, new, path, out)
        elif old is _MISSING or new is _MISSING or old != new:
            out[path] = (None if old is _MISSING else old, None if new is _MISSING else new)


def _removed(path: str, changes: Mapping[str, tuple[Any, Any]]) -> bool:
    return any(key == path and new is None for key, (_, new) in changes.items())


def module_path(module: str) -> str:
    """``vllm_ascend.ops.x`` -> ``vllm_ascend/ops/x.py``."""
    return module.replace(".", "/") + ".py"


class HotReloadSession:
    """Plans and applies hot updates against one resident service."""

    def __init__(self, cfg: Config, executor: Executor) -> None:
        self.cfg = cfg
        self.executor = executor
        self.isolated = False
        self._capabilities: dict[str, Any] | None = None

    # ----- transport --------------------------------------------------------------------
    def _token(self) -> str:
        name = str(self.cfg.get("hot_reload.token_env", "RSI_HOTSWAP_TOKEN"))
        token = os.environ.get(name)
        if not token:
            raise HotReloadError(f"{name} is not set in the coordinator environment")
        return token

    def _endpoint(self) -> str:
        path = self.cfg.get("hot_reload.endpoint_file")
        if not path:
            raise HotReloadError("hot_reload.endpoint_file is not configured")
        try:
            document = json.loads(self.executor.read_text(str(path)))
        except (OSError, ExecError, ValueError) as exc:
            raise HotReloadError(f"cannot read the hot-swap endpoint file {path}: {exc}") from exc
        url = document.get("url") if isinstance(document, Mapping) else None
        if not isinstance(url, str) or not url.startswith("http://127.0.0.1:"):
            raise HotReloadError(f"{path} does not publish a loopback control endpoint")
        return url

    def _call(self, action: str, **payload: Any) -> dict[str, Any]:
        timeout_s = float(self.cfg.get("hot_reload.timeout_s", 120.0))
        status, body = self.executor.http_post_json(
            self._endpoint(),
            {"token": self._token(), "action": action, **payload},
            timeout_s=timeout_s,
        )
        if status == 0:
            raise HotReloadError(f"the hot-swap service did not answer {action}")
        try:
            response = json.loads(body)
        except ValueError as exc:
            raise HotReloadError(f"the hot-swap service returned a non-JSON {action} response") from exc
        if not isinstance(response, Mapping) or not response.get("ok"):
            error = response.get("error") if isinstance(response, Mapping) else "unknown error"
            if isinstance(response, Mapping) and response.get("isolated"):
                self.isolated = True
            raise HotReloadError(f"hot-swap {action} refused: {error}")
        result = response.get("result")
        if not isinstance(result, Mapping):
            raise HotReloadError(f"hot-swap {action} returned no result")
        return dict(result)

    # ----- introspection ----------------------------------------------------------------
    def describe(self, *, refresh: bool = False) -> dict[str, Any]:
        if self._capabilities is None or refresh:
            self._capabilities = self._call("describe")
            self.isolated = bool(self._capabilities.get("isolated"))
        return dict(self._capabilities)

    def verify(self) -> dict[str, Any]:
        result = self._call("verify")
        self.isolated = bool(result.get("isolated"))
        return result

    def quiesce(self) -> dict[str, Any]:
        return self._call("quiesce")

    def resume(self) -> dict[str, Any]:
        return self._call("resume")

    def rollback(self) -> dict[str, Any]:
        result = self._call("rollback")
        self.isolated = bool(result.get("isolated")) or self.isolated
        return result

    # ----- planning ---------------------------------------------------------------------
    def plan(
        self,
        current: Mapping[str, Any] | None,
        requested: Mapping[str, Any],
        *,
        resident_root: str | None = None,
        candidate_root: str | None = None,
    ) -> ChangePlan:
        if current is None:
            return ChangePlan("cold", reason="no resident service")
        if self.isolated:
            return ChangePlan("cold", reason="the hot-swap service is isolated")
        changes: dict[str, tuple[Any, Any]] = {}
        for bucket in ("serve_args", "additional_config", "env"):
            _leaf_changes(current.get(bucket) or {}, requested.get(bucket) or {}, bucket, changes)
        if not changes:
            return ChangePlan("reuse")
        env_changes = {path: value for path, value in changes.items() if path.startswith("env.")}
        if any(path != "env.PYTHONPATH" for path in env_changes):
            return ChangePlan("cold", reason="environment variables cannot change in a running process")
        policy = {path: new for path, (_, new) in changes.items() if not path.startswith("env.")}
        if "env.PYTHONPATH" in env_changes:
            if policy:
                return ChangePlan("cold", reason="a code change cannot share one activation with a policy change")
            patches, reason = self._code_patches(resident_root, candidate_root)
            if patches is None:
                return ChangePlan("cold", reason=reason)
            return ChangePlan(
                "tier-2",
                {"patches": patches, "rebuild_graphs": bool(self.cfg.get("hot_reload.rebuild_graphs", True))},
            )
        if any(_removed(path, changes) for path in policy):
            removed = True
        else:
            removed = False
        keys = set(self.describe().get("policy_keys") or ())
        unknown = sorted(path for path in policy if path not in keys)
        if unknown:
            return ChangePlan("cold", reason=f"not hot-applicable: {', '.join(unknown)}")
        if removed:
            return ChangePlan("cold", reason="a removed key cannot be hot-applied")
        return ChangePlan("tier-1", {"policy": policy})

    def _code_patches(
        self, resident_root: str | None, candidate_root: str | None
    ) -> tuple[list[dict[str, Any]] | None, str]:
        if not resident_root or not candidate_root:
            return None, "a worktree change needs both the resident and candidate roots"
        modules = [str(name) for name in (self.cfg.get("hot_reload.modules") or [])]
        if not modules:
            return None, "hot_reload.modules is empty"
        allowed = {module_path(name): name for name in modules}
        changed, reason = self._changed_files(resident_root, candidate_root)
        if changed is None:
            return None, reason
        outside = sorted(path for path in changed if path not in allowed)
        if outside:
            return None, f"changed files outside the hot-reload allowlist: {', '.join(outside[:5])}"
        patches = []
        for relative in sorted(changed):
            source = self._read(candidate_root, relative)
            if source is None:
                return None, f"cannot read the candidate source of {relative}"
            patches.append({"module": allowed[relative], "source": source})
        return patches, ""

    def _read(self, root: str, relative: str) -> str | None:
        path = str(Path(root) / relative) if self.executor.kind == "local" else f"{root.rstrip('/')}/{relative}"
        try:
            return self.executor.read_text(path)
        except (OSError, ExecError):
            return None

    def _changed_files(self, resident_root: str, candidate_root: str) -> tuple[set[str] | None, str]:
        if self.executor.kind != "local":
            result = self.executor.run(["diff", "-rq", resident_root, candidate_root])
            if result.returncode not in (0, 1):
                return None, f"cannot compare the worktrees: {result.stderr.strip()[-200:]}"
            changed = set()
            for line in result.stdout.splitlines():
                if line.startswith("Files ") and " differ" in line:
                    parts = line.split()
                    changed.add(parts[3].split(candidate_root.rstrip("/") + "/", 1)[-1])
                elif line.startswith("Only in "):
                    return None, f"the worktrees differ by a missing file: {line.strip()}"
            return changed, ""
        resident, candidate = Path(resident_root), Path(candidate_root)
        if not resident.is_dir() or not candidate.is_dir():
            return None, "a worktree root is not a directory"
        changed = set()
        for path in resident.rglob("*.py"):
            relative = path.relative_to(resident).as_posix()
            other = candidate / relative
            if not other.is_file():
                return None, f"the candidate worktree lacks {relative}"
            if path.read_bytes() != other.read_bytes():
                changed.add(relative)
        for path in candidate.rglob("*.py"):
            relative = path.relative_to(candidate).as_posix()
            if not (resident / relative).is_file():
                return None, f"the candidate worktree adds {relative}"
        return changed, ""

    # ----- apply ------------------------------------------------------------------------
    def apply(self, plan: ChangePlan) -> Activation:
        if plan.kind == "reuse":
            state = self.verify()
            return Activation("reuse", 0.0, int(state.get("generation", 0)), state, bool(state.get("isolated")))
        if plan.kind not in ("tier-1", "tier-2"):
            raise HotReloadError(f"cannot apply a {plan.kind} plan")
        needs_quiesce = plan.kind != "tier-1"
        started = time.monotonic()
        if needs_quiesce:
            self.quiesce()
        try:
            receipt = self._call("apply", tier=plan.kind, **plan.payload)
        except HotReloadError:
            self._recover()
            raise
        finally:
            if needs_quiesce and not self.isolated:
                try:
                    self.resume()
                except HotReloadError:
                    self.isolated = True
        state = self.verify()
        generation = int(receipt.get("generation", -1))
        if int(state.get("generation", -2)) != generation or state.get("isolated"):
            self.isolated = True
            raise HotReloadError("the hot-swap service did not verify the applied change")
        self._capabilities = None
        return Activation(plan.kind, time.monotonic() - started, generation, receipt, False)

    def _recover(self) -> None:
        """The service restores a failed activation itself; only isolation needs recording."""
        try:
            state = self.verify()
        except HotReloadError:
            self.isolated = True
            return
        if state.get("isolated"):
            self.isolated = True
