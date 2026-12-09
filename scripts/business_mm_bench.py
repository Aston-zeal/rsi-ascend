#!/usr/bin/env python3
"""Benchmark prepared business multimodal requests over OpenAI streaming chat.

Python 3.10+ and the standard library are sufficient. Percentiles use linear
interpolation at rank ``(n - 1) * q`` (the same convention as NumPy's default).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import os
import statistics
import sys
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

DEFAULT_MODEL = "qwen3.8-flash-next"
DEFAULT_OUTPUT_TOKENS = 700
MAX_SSE_LINE_BYTES = 1024 * 1024


class ResponseError(RuntimeError):
    """A controlled response error whose text contains no request/response payload."""


@dataclass(frozen=True)
class PreparedRequest:
    request_id: str
    model: str
    messages: list[dict[str, Any]]


@dataclass
class RequestResult:
    index: int
    request_id: str
    success: bool
    latency_ms: float
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    generated_chunks: int = 0
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "request_id": self.request_id,
            "success": self.success,
            "latency_ms": round(self.latency_ms, 6),
            "ttft_ms": _rounded(self.ttft_ms),
            "tpot_ms": _rounded(self.tpot_ms),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "generated_chunks": self.generated_chunks,
            "error": self.error,
        }


def _rounded(value: float | None) -> float | None:
    return round(value, 6) if value is not None else None


def _chat_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError("url must be an absolute HTTP(S) URL")
    if parts.query or parts.fragment:
        raise ValueError("url must not contain a query or fragment")
    path = parts.path.rstrip("/")
    if path.endswith("/v1/chat/completions"):
        endpoint_path = path
    elif path.endswith("/v1"):
        endpoint_path = path + "/chat/completions"
    else:
        endpoint_path = path + "/v1/chat/completions"
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, endpoint_path, "", ""))


def load_prepared_requests(path: Path | str) -> tuple[list[PreparedRequest], dict[str, Any]]:
    """Load either the prepared document or a plain list of OpenAI request objects."""
    source = Path(path)
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"requests file is not valid JSON (line {exc.lineno}, column {exc.colno})") from exc

    if isinstance(document, list):
        entries = document
        document_model = DEFAULT_MODEL
        workload: dict[str, Any] = {}
    elif isinstance(document, dict):
        entries = document.get("requests")
        document_model = str(document.get("model") or DEFAULT_MODEL)
        workload = dict(document.get("workload") or {})
    else:
        raise ValueError("requests JSON must be an object or a list")
    if not isinstance(entries, list) or not entries:
        raise ValueError("requests JSON must contain a non-empty requests list")

    prepared: list[PreparedRequest] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"request {index} is not an object")
        payload = entry.get("payload", entry)
        if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
            raise ValueError(f"request {index} has no messages list")
        model = str(payload.get("model") or entry.get("model") or document_model)
        request_id = str(entry.get("id") or entry.get("request_id") or f"request-{index:05d}")[:128]
        prepared.append(PreparedRequest(request_id, model, payload["messages"]))
    return prepared, workload


def iter_sse_data(response: http.client.HTTPResponse) -> Iterator[tuple[str, float]]:
    """Yield complete SSE data events and their arrival times.

    Handles CRLF/LF, comments, multi-line data fields, unrelated SSE fields,
    and a final unterminated event. JSON parsing deliberately stays outside.
    """
    data_lines: list[str] = []
    while True:
        raw = response.readline(MAX_SSE_LINE_BYTES + 1)
        if not raw:
            break
        if len(raw) > MAX_SSE_LINE_BYTES:
            raise ResponseError("SSE line exceeds the 1 MiB safety limit")
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if line == "":
            if data_lines:
                yield "\n".join(data_lines), time.monotonic()
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        field, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if field == "data":
            data_lines.append(value)
    if data_lines:
        yield "\n".join(data_lines), time.monotonic()


def _has_generated_text(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value)
    if isinstance(value, list):
        return any(
            isinstance(part, str) and bool(part)
            or isinstance(part, dict) and _has_generated_text(part.get("text"))
            for part in value
        )
    return False


def _token_count(usage: dict[str, Any], key: str, *, required: bool) -> int | None:
    value = usage.get(key)
    if value is None and not required:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ResponseError(f"usage.{key} is missing or is not a non-negative integer")
    return value


def stream_chat(
    url: str,
    request: PreparedRequest,
    *,
    output_tokens: int,
    timeout_s: float,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Execute one streaming request and return timings measured with monotonic time."""
    endpoint = urllib.parse.urlsplit(_chat_url(url))
    connection_class = http.client.HTTPSConnection if endpoint.scheme == "https" else http.client.HTTPConnection
    connection = connection_class(endpoint.hostname, endpoint.port, timeout=timeout_s)
    payload = {
        "model": request.model,
        "messages": request.messages,
        "stream": True,
        "max_tokens": output_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    path = urllib.parse.urlunsplit(("", "", endpoint.path, endpoint.query, ""))
    started = time.monotonic()
    response: http.client.HTTPResponse | None = None
    try:
        connection.request("POST", path, body=body, headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            raise ResponseError(f"HTTP {response.status}")

        first_token_at: float | None = None
        last_token_at: float | None = None
        generated_chunks = 0
        final_usage: dict[str, Any] | None = None
        for data, arrived_at in iter_sse_data(response):
            if data.strip() == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError as exc:
                raise ResponseError("SSE event contains invalid JSON") from exc
            if not isinstance(chunk, dict):
                raise ResponseError("SSE event JSON is not an object")
            if chunk.get("error"):
                raise ResponseError("server returned an error in an SSE event")
            usage = chunk.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                final_usage = usage
            choices = chunk.get("choices") or []
            if not isinstance(choices, list):
                raise ResponseError("SSE choices is not a list")
            generated = False
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    continue
                if any(_has_generated_text(delta.get(field)) for field in ("content", "reasoning", "reasoning_content")):
                    generated = True
            if generated:
                generated_chunks += 1
                if first_token_at is None:
                    first_token_at = arrived_at
                last_token_at = arrived_at

        if final_usage is None:
            raise ResponseError("stream ended without final usage.completion_tokens")
        completion_tokens = _token_count(final_usage, "completion_tokens", required=True)
        prompt_tokens = _token_count(final_usage, "prompt_tokens", required=False)
        assert completion_tokens is not None
        ttft_ms = (first_token_at - started) * 1000.0 if first_token_at is not None else None
        tpot_ms = None
        if completion_tokens > 1 and first_token_at is not None and last_token_at is not None:
            tpot_ms = max(0.0, last_token_at - first_token_at) * 1000.0 / (completion_tokens - 1)
        return {
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "generated_chunks": generated_chunks,
        }
    finally:
        if response is not None:
            response.close()
        connection.close()


def _safe_error(exc: BaseException) -> str:
    """Return a short diagnostic without URLs, headers, bodies, or payloads."""
    if isinstance(exc, ResponseError):
        message = str(exc)
    elif isinstance(exc, TimeoutError):
        message = "request timed out"
    elif isinstance(exc, http.client.HTTPException):
        message = f"HTTP protocol error: {type(exc).__name__}"
    elif isinstance(exc, OSError):
        reason = exc.strerror or "network operation failed"
        message = f"{type(exc).__name__}: {reason}"
    else:
        message = f"request failed: {type(exc).__name__}"
    return " ".join(message.split())[:240]


def execute_request(
    index: int,
    request: PreparedRequest,
    url: str,
    *,
    output_tokens: int,
    timeout_s: float,
    api_key: str | None = None,
) -> RequestResult:
    started = time.monotonic()
    try:
        measured = stream_chat(url, request, output_tokens=output_tokens, timeout_s=timeout_s, api_key=api_key)
    except Exception as exc:
        return RequestResult(
            index=index,
            request_id=request.request_id,
            success=False,
            latency_ms=(time.monotonic() - started) * 1000.0,
            error=_safe_error(exc),
        )
    return RequestResult(
        index=index,
        request_id=request.request_id,
        success=True,
        latency_ms=(time.monotonic() - started) * 1000.0,
        **measured,
    )


def linear_percentile(values: list[float], q: float) -> float | None:
    """Linearly interpolated percentile; ``q=0.99`` means p99."""
    if not values:
        return None
    if not 0.0 <= q <= 1.0:
        raise ValueError("percentile q must be between zero and one")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * q
    lower = math.floor(rank)
    upper = math.ceil(rank)
    fraction = rank - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _metric_summary(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    return statistics.mean(values), statistics.median(values), linear_percentile(values, 0.99)


def summarize(
    results: list[RequestResult],
    duration_s: float,
    *,
    prepared_workload: dict[str, Any],
    output_tokens: int,
    max_concurrency: int,
) -> dict[str, Any]:
    duration_s = max(duration_s, 1e-9)
    successful = [result for result in results if result.success]
    failed = [result for result in results if not result.success]
    ttfts = [result.ttft_ms for result in successful if result.ttft_ms is not None]
    tpots = [result.tpot_ms for result in successful if result.tpot_ms is not None]
    output_lens = [result.completion_tokens for result in successful if result.completion_tokens is not None]
    input_lens = [result.prompt_tokens for result in successful if result.prompt_tokens is not None]
    total_output = sum(output_lens)
    total_input = sum(input_lens)
    mean_ttft, median_ttft, p99_ttft = _metric_summary(ttfts)
    mean_tpot, median_tpot, p99_tpot = _metric_summary(tpots)

    workload = dict(prepared_workload)
    workload.update({
        "selected_requests": len(results),
        "output_tokens": output_tokens,
        "max_concurrency": max_concurrency,
    })
    errors = [
        {"index": result.index, "request_id": result.request_id, "error": result.error}
        for result in failed
    ]
    return {
        "backend": "openai-chat-sse",
        "num_prompts": len(results),
        "completed": len(successful),
        "failed": len(failed),
        "duration": round(duration_s, 6),
        "success_rate": len(successful) / len(results),
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_generated_tokens": total_output,
        "input_lens": input_lens,
        "output_lens": output_lens,
        "request_throughput": round(len(successful) / duration_s, 6),
        "output_throughput": round(total_output / duration_s, 6),
        "total_token_throughput": round((total_input + total_output) / duration_s, 6),
        "mean_ttft_ms": _rounded(mean_ttft),
        "median_ttft_ms": _rounded(median_ttft),
        "p99_ttft_ms": _rounded(p99_ttft),
        "mean_tpot_ms": _rounded(mean_tpot),
        "median_tpot_ms": _rounded(median_tpot),
        "p99_tpot_ms": _rounded(p99_tpot),
        "percentile_method": "linear interpolation at (n - 1) * q",
        "workload": workload,
        "input_workload": {
            "target_total_tokens": prepared_workload.get("target_input_tokens"),
            "target_image_tokens": prepared_workload.get("target_image_tokens"),
            "target_system_tokens": prepared_workload.get("target_system_tokens"),
            "num_images": prepared_workload.get("num_images"),
            "server_reported_prompt_tokens": total_input,
            "server_prompt_tokens_complete": len(input_lens) == len(successful),
        },
        "output_workload": {
            "requested_tokens_per_request": output_tokens,
            "generated_tokens": total_output,
            "completion_tokens_complete": len(output_lens) == len(successful),
        },
        "errors": errors,
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_benchmark(args: argparse.Namespace) -> tuple[dict[str, Any], list[RequestResult]]:
    prepared, prepared_workload = load_prepared_requests(args.requests)
    selected_count = len(prepared) if args.num_requests is None else args.num_requests
    if selected_count <= 0 or selected_count > len(prepared):
        raise ValueError(f"num-requests must be between 1 and the prepared count ({len(prepared)})")
    selected = prepared[:selected_count]
    output_tokens = args.output_tokens if args.output_tokens is not None else DEFAULT_OUTPUT_TOKENS
    if output_tokens <= 0:
        raise ValueError("output-tokens must be positive")
    if args.max_concurrency <= 0:
        raise ValueError("max-concurrency must be positive")
    request_rate = getattr(args, "request_rate", float("inf"))
    if not request_rate > 0:
        raise ValueError("request-rate must be positive or inf")
    model = getattr(args, "model", None)
    if model:
        selected = [PreparedRequest(req.request_id, model, req.messages) for req in selected]
    if args.timeout <= 0:
        raise ValueError("timeout must be positive")
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not api_key:
        raise ValueError(f"environment variable {args.api_key_env} is not set")

    # Validate the endpoint before creating workers; request errors still use a
    # sanitized form and never echo this URL or an Authorization value.
    _chat_url(args.url)
    started = time.monotonic()
    results: list[RequestResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_concurrency) as executor:
        futures = []
        for index, request in enumerate(selected):
            delay = started + index / request_rate - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            futures.append(executor.submit(
                execute_request,
                index,
                request,
                args.url,
                output_tokens=output_tokens,
                timeout_s=args.timeout,
                api_key=api_key,
            ))
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    duration = time.monotonic() - started
    results.sort(key=lambda result: result.index)
    summary = summarize(
        results,
        duration,
        prepared_workload=prepared_workload,
        output_tokens=output_tokens,
        max_concurrency=args.max_concurrency,
    )
    summary["offered_request_rate"] = None if request_rate == float("inf") else request_rate
    return summary, results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True, help="requests.json from prepare_business_mm_data.py")
    parser.add_argument("--url", default="http://127.0.0.1:8088", help="Service base URL or full chat completions URL")
    parser.add_argument("--output-tokens", type=int, help="Override max_tokens (default: 700)")
    parser.add_argument("--num-requests", type=int, help="Number of leading prepared requests (default: all)")
    parser.add_argument("--max-concurrency", type=int, default=8)
    parser.add_argument("--request-rate", type=float, default=float("inf"), help="Offered requests per second at fixed intervals")
    parser.add_argument("--model", help="Override the served model name from the prepared requests")
    parser.add_argument("--output", "--output-json", dest="output", type=Path, default=Path("business_mm_summary.json"))
    parser.add_argument("--details", "--details-json", dest="details", type=Path, default=Path("business_mm_details.json"))
    parser.add_argument("--timeout", type=float, default=600, help="Per-socket-operation timeout in seconds")
    parser.add_argument("--api-key-env", help="Optional environment variable containing an API key")
    parser.add_argument("--pd-role-url", nargs=2, action="append", metavar=("ROLE", "URL"))
    parser.add_argument("--pd-stage-profile", type=Path, help="Record Prefill and Decode counters around the timed benchmark")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.output.resolve() == args.details.resolve():
        print("error: output and details must be different files", flush=True)
        return 2
    stage_path = args.pd_stage_profile
    stage_metrics: dict[str, Any] = {}
    before: dict[str, Any] = {}
    if stage_path:
        from profile_qwen38_a3_pd import PORTS, read_metrics, summarize

        endpoints = PORTS
        if args.pd_role_url:
            endpoints = {}
            for name, url in args.pd_role_url:
                if not name.replace("-", "").isalnum() or name in endpoints:
                    raise ValueError("invalid or duplicate PD role name")
                parts = urllib.parse.urlsplit(url)
                endpoints[name] = urllib.parse.urlunsplit((parts.scheme, parts.netloc, "/metrics", "", ""))
        raw = stage_path.with_suffix("")
        try:
            raw.mkdir(parents=True, exist_ok=True)
            before = {role: read_metrics(port, raw / f"{role}-before.prom") for role, port in endpoints.items()}
        except (OSError, ValueError) as exc:
            stage_metrics["error"] = f"could not read initial PD metrics: {exc}"
    try:
        summary, results = run_benchmark(args)
        _write_json(args.output, summary)
        _write_json(args.details, {"requests": [result.as_dict() for result in results]})
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", flush=True)
        return 2
    if stage_path:
        try:
            if before:
                after = {role: read_metrics(port, raw / f"{role}-after.prom") for role, port in endpoints.items()}
                stage_metrics["roles"] = {role: summarize(before[role], after[role]) for role in endpoints}
            _write_json(stage_path, stage_metrics)
        except (OSError, ValueError) as exc:
            print(f"PD metrics unavailable: {exc}", file=sys.stderr)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False), flush=True)
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
