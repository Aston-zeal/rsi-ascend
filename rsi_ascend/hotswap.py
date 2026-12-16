"""In-process hot-swap control service for a served engine.

The service runs inside the served process (a bootstrap starts it, see
``serve_from_env``) and exposes a loopback JSON control channel with three tiers:

* ``tier-1`` policy refresh: change values of registered policy keys;
* ``tier-2`` code replacement: rebind module-level functions from candidate
  source, with signature compatibility checks, alias rebinding and a journal;
* ``tier-3`` weights or compiled-cache refresh through a registered callback.

Every capability is registered by the engine integration. An unregistered
capability is refused, an irreversible activation isolates the service, and an
isolated service refuses every further change. The service never restarts the
process and never claims a device result: it reports what it applied, the
generation it reached and how long the apply took.

Protocol (one JSON object per POST to the endpoint):

    {"token": "...", "action": "describe" | "quiesce" | "resume" | "apply" |
     "verify" | "rollback", ...}

The token travels in the request body rather than a header so that an SSH
executor can post it from a temporary file instead of an argument vector.
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import inspect
import json
import os
import sys
import threading
import time
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = 1
TOKEN_ENV = "RSI_HOTSWAP_TOKEN"
ENDPOINT_FILE_ENV = "RSI_HOTSWAP_ENDPOINT_FILE"
MODULES_ENV = "RSI_HOTSWAP_MODULES"
#: Bytes accepted for one control request.
MAX_REQUEST_BYTES = 8 * 1024 * 1024


class HotSwapError(Exception):
    """A hot-swap request was refused; the service state is unchanged."""


@dataclass(frozen=True)
class PolicyApplier:
    """One hot-applicable policy key with a reversible apply."""

    key: str
    apply: Callable[[Any], Any]  # applies the value and returns the previous one
    restore: Callable[[Any], None]  # puts a previous value back


@dataclass
class _Activation:
    tier: str
    seconds: float
    policy: list[tuple[PolicyApplier, Any]] = field(default_factory=list)
    code: list[tuple[types.ModuleType, str, Any]] = field(default_factory=list)
    weights: dict[str, Any] | None = None
    modules: list[str] = field(default_factory=list)
    source_sha256: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "seconds": round(self.seconds, 3),
            "modules": list(self.modules),
            "policy_keys": [applier.key for applier, _ in self.policy],
            "functions": [f"{module.__name__}.{name}" for module, name, _ in self.code],
            "weights": self.weights,
            "source_sha256": dict(self.source_sha256),
        }


def _same_signature(old: Any, new: Any) -> bool:
    try:
        before, after = inspect.signature(old), inspect.signature(new)
    except (TypeError, ValueError):
        return False
    if list(before.parameters) != list(after.parameters):
        return False
    for name, parameter in before.parameters.items():
        other = after.parameters[name]
        if parameter.kind != other.kind or parameter.default != other.default:
            return False
        if repr(parameter.annotation) != repr(other.annotation):
            return False
    return before.return_annotation == after.return_annotation


class HotSwapService:
    """The capabilities an engine integration registers, and the state machine over them."""

    def __init__(
        self,
        *,
        token: str,
        policy: Sequence[PolicyApplier] = (),
        code_modules: Sequence[str] = (),
        invalidate: Callable[[list[str]], None] | None = None,
        rebuild_graphs: Callable[[], None] | None = None,
        refresh_weights: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        restore_weights: Callable[[dict[str, Any]], None] | None = None,
        quiesce: Callable[[], None] | None = None,
        resume: Callable[[], None] | None = None,
        identity: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(token, str) or not token:
            raise HotSwapError("a non-empty token is required")
        self._token = token
        self._policy = {applier.key: applier for applier in policy}
        self._code_modules = tuple(dict.fromkeys(code_modules))
        self._invalidate = invalidate
        self._rebuild_graphs = rebuild_graphs
        self._refresh_weights = refresh_weights
        self._restore_weights = restore_weights
        self._quiesce = quiesce
        self._resume = resume
        self._identity = dict(identity or {})
        self._lock = threading.RLock()
        self._generation = 0
        self._activations: list[_Activation] = []
        self._isolated = False
        self._isolation_reason: str | None = None
        self._quiesced = False

    # ----- introspection ----------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        with self._lock:
            return {
                "protocol": PROTOCOL_VERSION,
                "pid": os.getpid(),
                "generation": self._generation,
                "isolated": self._isolated,
                "isolation_reason": self._isolation_reason,
                "quiesced": self._quiesced,
                "policy_keys": sorted(self._policy),
                "code_modules": list(self._code_modules),
                "weights": self._refresh_weights is not None,
                "graph_rebuild": self._rebuild_graphs is not None,
                "identity": dict(self._identity),
            }

    def verify(self) -> dict[str, Any]:
        with self._lock:
            current = self._activations[-1].as_dict() if self._activations else None
            return {
                "generation": self._generation,
                "isolated": self._isolated,
                "quiesced": self._quiesced,
                "activations": len(self._activations),
                "current": current,
            }

    # ----- admission --------------------------------------------------------------------
    def quiesce(self) -> dict[str, Any]:
        with self._lock:
            self._refuse_when_isolated()
            if self._quiesce is not None:
                try:
                    self._quiesce()
                except Exception as exc:  # noqa: BLE001 - an engine hook must not kill the service
                    self._isolate(f"quiesce failed: {exc}")
                    raise HotSwapError(f"quiesce failed: {exc}") from exc
            self._quiesced = True
            return {"quiesced": True}

    def resume(self) -> dict[str, Any]:
        with self._lock:
            if self._resume is not None:
                try:
                    self._resume()
                except Exception as exc:  # noqa: BLE001 - report, do not crash the engine
                    self._isolate(f"resume failed: {exc}")
                    raise HotSwapError(f"resume failed: {exc}") from exc
            self._quiesced = False
            return {"quiesced": False}

    def _refuse_when_isolated(self) -> None:
        if self._isolated:
            raise HotSwapError(f"service is isolated: {self._isolation_reason}")

    def _isolate(self, reason: str) -> None:
        self._isolated = True
        self._isolation_reason = reason

    # ----- apply ------------------------------------------------------------------------
    def apply(self, request: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(request, Mapping):
            raise HotSwapError("apply needs an object")
        tier = request.get("tier")
        with self._lock:
            self._refuse_when_isolated()
            if tier == "tier-1":
                activation = self._apply_policy(request)
            elif tier == "tier-2":
                activation = self._apply_code(request)
            elif tier == "tier-3":
                activation = self._apply_weights(request)
            else:
                raise HotSwapError(f"unknown tier: {tier!r}")
            self._generation += 1
            self._activations.append(activation)
            return {"generation": self._generation, **activation.as_dict()}

    def _apply_policy(self, request: Mapping[str, Any]) -> _Activation:
        policy = request.get("policy")
        if not isinstance(policy, Mapping) or not policy:
            raise HotSwapError("tier-1 needs a non-empty policy object")
        appliers = []
        for key in sorted(policy):
            applier = self._policy.get(key)
            if applier is None:
                raise HotSwapError(f"policy key {key!r} is not registered as hot-applicable")
            appliers.append((applier, policy[key]))
        started = time.monotonic()
        activation = _Activation(tier="tier-1", seconds=0.0)
        for applier, value in appliers:
            try:
                previous = applier.apply(value)
            except Exception as exc:  # noqa: BLE001 - roll back what was applied
                self._restore(activation)
                raise HotSwapError(f"policy key {applier.key!r} failed: {exc}") from exc
            activation.policy.append((applier, previous))
        activation.seconds = time.monotonic() - started
        return activation

    def _module(self, name: str) -> types.ModuleType:
        if name not in self._code_modules:
            raise HotSwapError(f"module {name!r} is not registered for hot code replacement")
        module = sys.modules.get(name)
        if module is None:
            raise HotSwapError(f"module {name!r} is not imported in this process")
        return module

    def _apply_code(self, request: Mapping[str, Any]) -> _Activation:
        if not self._quiesced:
            raise HotSwapError("tier-2 requires a quiesced service")
        patches = request.get("patches")
        if not isinstance(patches, (list, tuple)) or not patches:
            raise HotSwapError("tier-2 needs a non-empty patches list")
        rebuild = bool(request.get("rebuild_graphs"))
        if rebuild and self._rebuild_graphs is None:
            raise HotSwapError("no graph rebuild hook is registered")
        started = time.monotonic()
        activation = _Activation(tier="tier-2", seconds=0.0)
        try:
            for patch in patches:
                if not isinstance(patch, Mapping):
                    raise HotSwapError("every patch must be an object")
                module = self._module(str(patch.get("module", "")))
                source = patch.get("source")
                if not isinstance(source, str) or not source.strip():
                    raise HotSwapError("every patch needs source text")
                targets = patch.get("targets")
                if targets is not None and (
                    not isinstance(targets, (list, tuple))
                    or any(not isinstance(name, str) or not name for name in targets)
                ):
                    raise HotSwapError("targets must be a list of function names")
                self._swap_module(module, source, targets, activation)
                activation.modules.append(module.__name__)
                activation.source_sha256[module.__name__] = hashlib.sha256(
                    source.encode("utf-8")
                ).hexdigest()
            if self._invalidate is not None:
                self._invalidate(list(activation.modules))
            if rebuild and self._rebuild_graphs is not None:
                self._rebuild_graphs()
        except HotSwapError:
            self._restore(activation)
            raise
        except Exception as exc:  # noqa: BLE001 - an engine hook must not leave a half-applied state
            self._restore(activation)
            raise HotSwapError(f"tier-2 failed: {exc}") from exc
        activation.seconds = time.monotonic() - started
        return activation

    def _swap_module(
        self,
        module: types.ModuleType,
        source: str,
        targets: Sequence[str] | None,
        activation: _Activation,
    ) -> None:
        tree = ast.parse(source, filename=f"<hotswap:{module.__name__}>")
        functions: list[str] = []
        for index, node in enumerate(tree.body):
            if (
                index == 0
                and isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue  # a module docstring changes no binding
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.decorator_list:
                    raise HotSwapError(f"{module.__name__}.{node.name}: decorated functions are refused")
                functions.append(node.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] not in sys.modules:
                        raise HotSwapError(f"{module.__name__}: cold import {alias.name!r} is refused")
            elif isinstance(node, ast.ImportFrom):
                if node.level or (node.module or "").split(".")[0] not in sys.modules:
                    raise HotSwapError(f"{module.__name__}: cold import from {node.module!r} is refused")
            else:
                raise HotSwapError(
                    f"{module.__name__}: only functions and already-imported modules may be hot-swapped"
                )
        if not functions:
            raise HotSwapError(f"{module.__name__}: the patch defines no function")
        selected = list(targets) if targets is not None else functions
        missing = [name for name in selected if name not in functions]
        if missing:
            raise HotSwapError(f"{module.__name__}: patch does not define {', '.join(missing)}")
        originals = {}
        for name in selected:
            current = getattr(module, name, None)
            if not isinstance(current, types.FunctionType):
                raise HotSwapError(f"{module.__name__}.{name} is not a module-level function")
            if current.__closure__:
                raise HotSwapError(f"{module.__name__}.{name} closes over local state")
            originals[name] = current
        namespace = module.__dict__
        exec(compile(tree, f"<hotswap:{module.__name__}>", "exec"), namespace)  # noqa: S102 - vetted source
        for name in selected:
            new = getattr(module, name, None)
            if not isinstance(new, types.FunctionType) or not _same_signature(originals[name], new):
                setattr(module, name, originals[name])
                raise HotSwapError(f"{module.__name__}.{name}: signature, defaults or annotations changed")
            activation.code.append((module, name, originals[name]))
            for other in list(sys.modules.values()):
                if not isinstance(other, types.ModuleType) or other is module:
                    continue
                for attribute, value in list(vars(other).items()):
                    if value is originals[name]:
                        setattr(other, attribute, new)
                        activation.code.append((other, attribute, originals[name]))

    def _apply_weights(self, request: Mapping[str, Any]) -> _Activation:
        if not self._quiesced:
            raise HotSwapError("tier-3 requires a quiesced service")
        if self._refresh_weights is None or self._restore_weights is None:
            raise HotSwapError("no reversible weights refresher is registered")
        payload = request.get("request")
        if not isinstance(payload, Mapping) or not payload:
            raise HotSwapError("tier-3 needs a non-empty request object")
        started = time.monotonic()
        try:
            receipt = self._refresh_weights(dict(payload))
        except Exception as exc:  # noqa: BLE001 - report the engine failure
            raise HotSwapError(f"tier-3 failed: {exc}") from exc
        activation = _Activation(tier="tier-3", seconds=time.monotonic() - started)
        activation.weights = {"request": dict(payload), "receipt": receipt}
        return activation

    # ----- rollback ---------------------------------------------------------------------
    def _restore(self, activation: _Activation) -> None:
        for module, name, previous in reversed(activation.code):
            try:
                setattr(module, name, previous)
            except Exception as exc:  # noqa: BLE001 - an unverifiable reversal isolates
                self._isolate(f"code rollback failed for {module.__name__}.{name}: {exc}")
                return
        for applier, previous in reversed(activation.policy):
            try:
                applier.restore(previous)
            except Exception as exc:  # noqa: BLE001 - an unverifiable reversal isolates
                self._isolate(f"policy rollback failed for {applier.key}: {exc}")
                return
        if activation.weights is not None:
            if self._restore_weights is None:
                self._isolate("weights rollback is unavailable")
                return
            try:
                self._restore_weights(dict(activation.weights))
            except Exception as exc:  # noqa: BLE001 - an unverifiable reversal isolates
                self._isolate(f"weights rollback failed: {exc}")

    def rollback(self) -> dict[str, Any]:
        with self._lock:
            if not self._activations:
                return {"rolled_back": False, "reason": "nothing to roll back", "generation": self._generation}
            activation = self._activations[-1]
            self._restore(activation)
            if self._isolated:
                return {"rolled_back": False, "isolated": True, "reason": self._isolation_reason}
            self._activations.pop()
            self._generation += 1
            return {"rolled_back": True, "generation": self._generation, "tier": activation.tier}

    # ----- protocol ---------------------------------------------------------------------
    def handle(self, request: Any) -> dict[str, Any]:
        if not isinstance(request, Mapping):
            return {"ok": False, "error": "request must be an object"}
        token = request.get("token")
        if not isinstance(token, str) or not hmac.compare_digest(token, self._token):
            return {"ok": False, "error": "unauthorized"}
        action = request.get("action")
        try:
            if action == "describe":
                return {"ok": True, "result": self.describe()}
            if action == "verify":
                return {"ok": True, "result": self.verify()}
            if action == "quiesce":
                return {"ok": True, "result": self.quiesce()}
            if action == "resume":
                return {"ok": True, "result": self.resume()}
            if action == "rollback":
                return {"ok": True, "result": self.rollback()}
            if action == "apply":
                return {"ok": True, "result": self.apply(request)}
            return {"ok": False, "error": f"unknown action: {action!r}"}
        except HotSwapError as exc:
            return {"ok": False, "error": str(exc), "isolated": self._isolated}


class _Handler(BaseHTTPRequestHandler):
    service: HotSwapService

    def log_message(self, *args: Any) -> None:  # noqa: D102 - the engine owns its logging
        return

    def _respond(self, status: int, body: dict[str, Any]) -> None:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler naming
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._respond(400, {"ok": False, "error": "invalid Content-Length"})
            return
        if length <= 0 or length > MAX_REQUEST_BYTES:
            self._respond(413, {"ok": False, "error": "request size is out of range"})
            return
        try:
            request = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._respond(400, {"ok": False, "error": "request is not JSON"})
            return
        response = self.service.handle(request)
        self._respond(200 if response.get("ok") else 409, response)


@dataclass
class HotSwapServer:
    """A running control endpoint; ``stop`` closes it and removes the endpoint file."""

    service: HotSwapService
    url: str
    endpoint_file: Path | None
    _server: ThreadingHTTPServer
    _thread: threading.Thread

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)
        if self.endpoint_file is not None:
            self.endpoint_file.unlink(missing_ok=True)


def serve(service: HotSwapService, *, endpoint_file: str | Path | None = None) -> HotSwapServer:
    """Start the loopback control endpoint for ``service`` and publish its address."""
    handler = type("_BoundHandler", (_Handler,), {"service": service})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, name="rsi-hotswap", daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/control"
    path = Path(endpoint_file) if endpoint_file else None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "protocol": PROTOCOL_VERSION,
                    "url": url,
                    "pid": os.getpid(),
                    "token_sha256": hashlib.sha256(service._token.encode("utf-8")).hexdigest(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return HotSwapServer(service, url, path, server, thread)


def serve_from_env(**service_kwargs: Any) -> HotSwapServer | None:
    """Start the service from ``RSI_HOTSWAP_TOKEN``; ``None`` when the token is unset.

    ``RSI_HOTSWAP_MODULES`` (comma separated) registers the modules that tier-2
    may patch, and ``RSI_HOTSWAP_ENDPOINT_FILE`` names the file that publishes
    the endpoint. The token itself is never written to that file.
    """
    token = os.environ.get(TOKEN_ENV)
    if not token:
        return None
    modules = [
        part.strip()
        for part in (os.environ.get(MODULES_ENV) or "").split(",")
        if part.strip()
    ]
    kwargs = dict(service_kwargs)
    kwargs.setdefault("code_modules", modules)
    service = HotSwapService(token=token, **kwargs)
    return serve(service, endpoint_file=os.environ.get(ENDPOINT_FILE_ENV) or None)
