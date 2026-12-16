"""Independent operator-contract reference gate.

An aggregate accuracy score cannot tell whether one quantized operator is
correct: a wrong kernel can stay inside a tolerance band, be accepted into a
baseline, and only show up as a worse end-to-end loss much later. This module
computes reference values from the operator contract itself, on the CPU, and
compares a candidate result elementwise. A W4A8/W8A8 operator change is then
judged against the contract instead of against an eager run with a fixed
tolerance.

The contract implemented here is the routed W8A8 expert path:

* int8 activations with one scale per token, int8 weights with one scale per
  output channel; the multiply-accumulate runs in Python integers;
* gate and up projections are separate, combined by SwiGLU;
* the hidden activation is requantized per token to symmetric int8 with
  ``round`` (ties to even) and a scale of ``max|hidden| / 127``;
* the down projection is dequantized and combined with the given routing
  probabilities; routing decisions are inputs;
* a masked (inactive) token returns zeros and contributes no expert count.

It excludes shared experts, router logits, communication, Ascend weight packing,
device rounding or parity and performance. Check the actual serving quantization
scheme before mapping production tensors onto this contract.

The module is standard-library only and performs no I/O.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping

DEFAULT_ABS_TOL = 1e-6
DEFAULT_REL_TOL = 1e-6
INT8_LIMIT = 127

_CASE_KEYS = ("tokens", "token_scales", "active", "routes", "experts")
_EXPERT_KEYS = ("gate", "gate_scales", "up", "up_scales", "down", "down_scales")


# ----- case validation ---------------------------------------------------------------


def _int8_rows(value: object, name: str) -> list[list[int]]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{name} must be a non-empty list of int8 rows")
    rows: list[list[int]] = []
    for index, row in enumerate(value):
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError(f"{name}[{index}] must be a non-empty row")
        parsed: list[int] = []
        for column, item in enumerate(row):
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(f"{name}[{index}][{column}] must be an int8 integer")
            if not -INT8_LIMIT <= item <= INT8_LIMIT:
                raise ValueError(f"{name}[{index}][{column}] is outside the int8 range")
            parsed.append(int(item))
        rows.append(parsed)
    return rows


def _scales(value: object, name: str, expected: int) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != expected:
        raise ValueError(f"{name} must hold one scale per row ({expected})")
    scales: list[float] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            raise ValueError(f"{name}[{index}] must be a finite number")
        scales.append(float(item))
    return scales


def _same_width(rows: list[list[int]], name: str) -> int:
    width = len(rows[0])
    for index, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"{name}[{index}] must have the same width as {name}[0]")
    return width


def validate_case(case: Mapping) -> None:
    """Reject a case that does not describe the routed W8A8 expert contract."""
    if not isinstance(case, Mapping):
        raise ValueError("case must be a mapping")
    for key in _CASE_KEYS:
        if key not in case:
            raise ValueError(f"case is missing {key!r}")
    tokens = _int8_rows(case["tokens"], "tokens")
    width = _same_width(tokens, "tokens")
    token_count = len(tokens)
    _scales(case["token_scales"], "token_scales", token_count)
    active = case["active"]
    if not isinstance(active, (list, tuple)) or len(active) != token_count:
        raise ValueError("active must hold one flag per token")
    if any(not isinstance(flag, bool) for flag in active):
        raise ValueError("active flags must be booleans")
    experts = case["experts"]
    if not isinstance(experts, (list, tuple)) or not experts:
        raise ValueError("experts must be a non-empty list")
    routes = case["routes"]
    if not isinstance(routes, (list, tuple)) or len(routes) != token_count:
        raise ValueError("routes must hold one routing list per token")
    for index, route in enumerate(routes):
        if not isinstance(route, (list, tuple)):
            raise ValueError(f"routes[{index}] must be a list of [expert, probability]")
        for entry, pair in enumerate(route):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"routes[{index}][{entry}] must be [expert, probability]")
            expert_index, probability = pair
            if isinstance(expert_index, bool) or not isinstance(expert_index, int):
                raise ValueError(f"routes[{index}][{entry}] expert must be an integer")
            if not 0 <= expert_index < len(experts):
                raise ValueError(f"routes[{index}][{entry}] names an unknown expert")
            if (
                isinstance(probability, bool)
                or not isinstance(probability, (int, float))
                or not math.isfinite(float(probability))
            ):
                raise ValueError(f"routes[{index}][{entry}] probability must be finite")
    for index, expert in enumerate(experts):
        name = f"experts[{index}]"
        if not isinstance(expert, Mapping):
            raise ValueError(f"{name} must be a mapping")
        for key in _EXPERT_KEYS:
            if key not in expert:
                raise ValueError(f"{name} is missing {key!r}")
        gate = _int8_rows(expert["gate"], f"{name}.gate")
        up = _int8_rows(expert["up"], f"{name}.up")
        down = _int8_rows(expert["down"], f"{name}.down")
        _same_width(gate, f"{name}.gate")
        _same_width(up, f"{name}.up")
        _same_width(down, f"{name}.down")
        if len(gate[0]) != width or len(up[0]) != width:
            raise ValueError(f"{name} gate and up must consume the token width ({width})")
        if len(gate) != len(up):
            raise ValueError(f"{name} gate and up must produce the same hidden width")
        if len(down[0]) != len(gate):
            raise ValueError(f"{name} down must consume the hidden width ({len(gate)})")
        _scales(expert["gate_scales"], f"{name}.gate_scales", len(gate))
        _scales(expert["up_scales"], f"{name}.up_scales", len(up))
        _scales(expert["down_scales"], f"{name}.down_scales", len(down))


# ----- reference ---------------------------------------------------------------------


def case_digest(case: Mapping) -> str:
    """SHA-256 of the canonical JSON form of ``case``; binds a result to its case."""
    try:
        canonical = json.dumps(case, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("case must be JSON-serializable") from exc
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _project(vector, token_scale, matrix, channel_scales):
    return [
        sum(x * w for x, w in zip(vector, row, strict=True)) * token_scale * scale
        for row, scale in zip(matrix, channel_scales, strict=True)
    ]


def _silu(value: float) -> float:
    return value / (1 + math.exp(-value)) if value >= 0 else value * math.exp(value) / (1 + math.exp(value))


def w8a8_routed_expert_reference(case: Mapping) -> dict:
    """Compute the contract reference: ``outputs`` and ``tokens_per_expert``."""
    validate_case(case)
    outputs: list[list[float]] = []
    counts = [0] * len(case["experts"])
    for token, scale, routes, active in zip(
        case["tokens"], case["token_scales"], case["routes"], case["active"], strict=True
    ):
        output = [0.0] * len(token)
        if active:
            for index, probability in routes:
                counts[index] += 1
                expert = case["experts"][index]
                gate = _project(token, scale, expert["gate"], expert["gate_scales"])
                up = _project(token, scale, expert["up"], expert["up_scales"])
                hidden = [_silu(g) * u for g, u in zip(gate, up, strict=True)]
                quant_scale = max(map(abs, hidden)) / INT8_LIMIT or 1.0
                quantized = [max(-INT8_LIMIT, min(INT8_LIMIT, round(v / quant_scale))) for v in hidden]
                down = _project(quantized, quant_scale, expert["down"], expert["down_scales"])
                output = [a + probability * b for a, b in zip(output, down, strict=True)]
        outputs.append(output)
    return {"outputs": outputs, "tokens_per_expert": counts}


def emit_reference(case: Mapping) -> dict:
    """The reference in the shape a candidate result must take, digest included."""
    result = w8a8_routed_expert_reference(case)
    result["input_sha256"] = case_digest(case)
    return result


# ----- candidate check ---------------------------------------------------------------


def _failed(digest: str, error: str) -> dict:
    return {"passed": False, "input_sha256": digest, "error": error}


def check_w8a8_candidate(
    case: Mapping,
    result: object,
    *,
    abs_tol: float = DEFAULT_ABS_TOL,
    rel_tol: float = DEFAULT_REL_TOL,
) -> dict:
    """Compare a candidate result with the contract reference.

    Returns ``{"passed": True, ...}`` with the maximum absolute error, or
    ``{"passed": False, "error": ...}`` naming the first mismatch. A malformed
    case raises ``ValueError``; a wrong candidate never does.
    """
    validate_case(case)
    for name, tolerance in (("abs_tol", abs_tol), ("rel_tol", rel_tol)):
        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, (int, float))
            or not math.isfinite(float(tolerance))
            or tolerance < 0
        ):
            raise ValueError(f"{name} must be a finite nonnegative number")
    digest = case_digest(case)
    if not isinstance(result, Mapping):
        return _failed(digest, "result must be a JSON object")
    if result.get("input_sha256") != digest:
        return _failed(digest, "input_sha256 does not match the selected case")
    reference = w8a8_routed_expert_reference(case)
    counts = result.get("tokens_per_expert")
    if not isinstance(counts, (list, tuple)) or len(counts) != len(reference["tokens_per_expert"]):
        return _failed(digest, "tokens_per_expert must contain one count per expert")
    for index, (actual, expected) in enumerate(zip(counts, reference["tokens_per_expert"])):
        if isinstance(actual, bool) or not isinstance(actual, int) or actual != expected:
            return _failed(
                digest, f"tokens_per_expert[{index}] expected {expected}, got {actual!r}"
            )
    outputs = result.get("outputs")
    if not isinstance(outputs, (list, tuple)) or len(outputs) != len(reference["outputs"]):
        return _failed(digest, "outputs must contain one row per token")
    max_error = 0.0
    for index, (row, expected_row) in enumerate(zip(outputs, reference["outputs"])):
        if not isinstance(row, (list, tuple)) or len(row) != len(expected_row):
            return _failed(digest, f"outputs[{index}] must contain {len(expected_row)} channels")
        for column, (actual, expected) in enumerate(zip(row, expected_row)):
            if (
                isinstance(actual, bool)
                or not isinstance(actual, (int, float))
                or not math.isfinite(float(actual))
            ):
                return _failed(digest, f"outputs[{index}][{column}] must be a finite number")
            if not math.isclose(actual, expected, abs_tol=abs_tol, rel_tol=rel_tol):
                return _failed(
                    digest, f"outputs[{index}][{column}] expected {expected}, got {actual}"
                )
            max_error = max(max_error, abs(float(actual) - expected))
    return {
        "passed": True,
        "input_sha256": digest,
        "tokens_per_expert": list(counts),
        "max_abs_error": max_error,
    }


def command(args) -> None:
    """``rsi-ascend check-operator-reference``: exit 0 only when the candidate passes."""
    from .util import load_structured, read_json, write_json_atomic

    try:
        case = load_structured(args.case)
        result = read_json(args.result)
        report = check_w8a8_candidate(
            case, result, abs_tol=args.abs_tol, rel_tol=args.rel_tol
        )
    except (ValueError, OSError, RuntimeError, TypeError) as exc:
        raise SystemExit(f"invalid operator reference input: {exc}") from exc
    if getattr(args, "out", None):
        write_json_atomic(args.out, report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    if not report["passed"]:
        raise SystemExit(1)
