"""Local fake-SSE tests for the standalone business multimodal benchmark."""

from __future__ import annotations

import http.client
import json
import statistics
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from scripts import business_mm_bench as bench
from scripts.delayed_image_server import make_server

Event = dict[str, Any] | str
Responder = Callable[[dict[str, Any]], list[tuple[float, Event]] | int]


class FakeOpenAIServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, responder: Responder) -> None:
        super().__init__(("127.0.0.1", 0), FakeOpenAIHandler)
        self.responder = responder
        self.payloads: list[dict[str, Any]] = []
        self.payload_lock = threading.Lock()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class FakeOpenAIHandler(BaseHTTPRequestHandler):
    server: FakeOpenAIServer

    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        with self.server.payload_lock:
            self.server.payloads.append(payload)
        response = self.server.responder(payload)
        if isinstance(response, int):
            body = b"secret-response-body"
            self.send_response(response)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for delay, event in response:
            time.sleep(delay)
            data = event if isinstance(event, str) else json.dumps(event)
            self.wfile.write(f"data: {data}\r\n\r\n".encode("utf-8"))
            self.wfile.flush()
        self.close_connection = True


@contextmanager
def fake_openai(responder: Responder) -> Iterator[FakeOpenAIServer]:
    server = FakeOpenAIServer(responder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def chunk(*, content: str | None = None, reasoning: str | None = None) -> dict[str, Any]:
    delta: dict[str, Any] = {"role": "assistant"}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    return {"choices": [{"index": 0, "delta": delta}]}


def usage(completion_tokens: int) -> dict[str, Any]:
    return {
        "choices": [],
        "usage": {"prompt_tokens": 12000, "completion_tokens": completion_tokens},
    }


def content_response(completion_tokens: int = 3) -> list[tuple[float, Event]]:
    return [
        (0, chunk(content="")),  # role/empty-content delta is not a generated token
        (0.02, chunk(content="hello")),
        (0.03, chunk(content=" world")),
        (0, usage(completion_tokens)),
        (0, "[DONE]"),
    ]


def write_requests(path: Path, count: int = 2) -> None:
    document = {
        "model": "fake-qwen",
        "workload": {
            "target_input_tokens": 12000,
            "target_image_tokens": 3000,
            "target_system_tokens": 2000,
            "num_images": 15,
            "output_tokens": 700,
        },
        "requests": [
            {
                "id": f"synthetic-{index}",
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "payload-secret" if index == 1 else "ordinary request"},
                ],
            }
            for index in range(count)
        ],
    }
    path.write_text(json.dumps(document), encoding="utf-8")


def run_cli(server: FakeOpenAIServer, requests: Path, output: Path, details: Path, *extra: str) -> int:
    return bench.main([
        "--requests", str(requests),
        "--url", server.url,
        "--output", str(output),
        "--details", str(details),
        "--timeout", "5",
        *extra,
    ])


def test_content_ttft_qps_700_tokens_and_vllm_summary(tmp_path: Path) -> None:
    requests = tmp_path / "requests.json"
    output = tmp_path / "summary.json"
    details = tmp_path / "details.json"
    write_requests(requests)

    with fake_openai(lambda payload: content_response()) as server:
        exit_code = run_cli(
            server, requests, output, details,
            "--num-requests", "2", "--max-concurrency", "1",
        )

    assert exit_code == 0
    assert len(server.payloads) == 2
    for payload in server.payloads:
        assert payload["max_tokens"] == 700
        assert payload["stream"] is True
        assert payload["temperature"] == 0
        assert payload["ignore_eos"] is True
        assert payload["stream_options"] == {"include_usage": True}
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["completed"] == 2 and summary["failed"] == 0
    assert summary["success_rate"] == 1.0
    assert summary["request_throughput"] == pytest.approx(2 / summary["duration"], rel=1e-4)
    assert summary["output_throughput"] == pytest.approx(6 / summary["duration"], rel=1e-4)
    assert summary["total_output_tokens"] == summary["total_generated_tokens"] == 6
    assert summary["total_input_tokens"] == 24000
    assert summary["workload"]["target_input_tokens"] == 12000
    assert summary["output_workload"]["requested_tokens_per_request"] == 700

    request_details = json.loads(details.read_text(encoding="utf-8"))["requests"]
    assert all(item["ttft_ms"] > 0 for item in request_details)
    assert summary["mean_ttft_ms"] == pytest.approx(statistics.mean(item["ttft_ms"] for item in request_details))
    assert summary["median_ttft_ms"] == pytest.approx(statistics.median(item["ttft_ms"] for item in request_details))
    assert summary["mean_tpot_ms"] == pytest.approx(statistics.mean(item["tpot_ms"] for item in request_details))
    assert summary["median_tpot_ms"] == pytest.approx(statistics.median(item["tpot_ms"] for item in request_details))
    assert summary["p99_ttft_ms"] >= summary["median_ttft_ms"]
    assert summary["p99_tpot_ms"] >= summary["median_tpot_ms"]
    assert "messages" not in details.read_text(encoding="utf-8")
    assert "base64" not in details.read_text(encoding="utf-8")


@pytest.mark.parametrize("reasoning_field", ["reasoning_content", "reasoning"])
def test_reasoning_starts_ttft_and_last_generated_chunk_drives_tpot(tmp_path: Path, reasoning_field: str) -> None:
    requests = tmp_path / "requests.json"
    write_requests(requests, count=1)

    def responder(payload: dict[str, Any]) -> list[tuple[float, Event]]:
        return [
            (0.02, {"choices": [{"index": 0, "delta": {reasoning_field: "analyzing"}}]}),
            (0.15, chunk(content="answer")),
            (0, usage(2)),
            (0, "[DONE]"),
        ]

    with fake_openai(responder) as server:
        exit_code = run_cli(server, requests, tmp_path / "s.json", tmp_path / "d.json")

    assert exit_code == 0
    detail = json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))["requests"][0]
    assert detail["generated_chunks"] == 2
    assert detail["ttft_ms"] > 0 and detail["ttft_ms"] < detail["latency_ms"]
    # If reasoning were ignored, the sole content chunk would produce 0 ms TPOT.
    assert detail["tpot_ms"] >= 80


def test_one_token_response_is_excluded_from_tpot(tmp_path: Path) -> None:
    requests = tmp_path / "requests.json"
    write_requests(requests, count=1)
    response = [(0.01, chunk(content="only")), (0, usage(1)), (0, "[DONE]")]
    with fake_openai(lambda payload: response) as server:
        assert run_cli(server, requests, tmp_path / "s.json", tmp_path / "d.json") == 0
    summary = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    detail = json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))["requests"][0]
    assert detail["completion_tokens"] == 1 and detail["tpot_ms"] is None
    assert summary["mean_tpot_ms"] is None
    assert summary["median_tpot_ms"] is None and summary["p99_tpot_ms"] is None


def test_http_failure_writes_sanitized_results_and_returns_nonzero(tmp_path: Path) -> None:
    requests = tmp_path / "requests.json"
    output = tmp_path / "summary.json"
    details = tmp_path / "details.json"
    write_requests(requests)

    def responder(payload: dict[str, Any]) -> list[tuple[float, Event]] | int:
        if payload["messages"][1]["content"] == "payload-secret":
            return 500
        return content_response(completion_tokens=1)

    with fake_openai(responder) as server:
        exit_code = run_cli(server, requests, output, details, "--max-concurrency", "1")

    assert exit_code == 1
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["completed"] == 1 and summary["failed"] == 1
    assert summary["success_rate"] == 0.5 and summary["request_throughput"] > 0
    assert summary["errors"][0]["error"] == "HTTP 500"
    details_text = details.read_text(encoding="utf-8")
    assert "HTTP 500" in details_text
    assert "secret-response-body" not in details_text
    assert "payload-secret" not in details_text
    assert "messages" not in details_text and "base64" not in details_text


def test_output_override_and_num_requests(tmp_path: Path) -> None:
    requests = tmp_path / "requests.json"
    write_requests(requests, count=2)
    response = [(0, chunk(content="x")), (0, usage(1)), (0, "[DONE]")]
    with fake_openai(lambda payload: response) as server:
        exit_code = run_cli(
            server, requests, tmp_path / "s.json", tmp_path / "d.json",
            "--output-tokens", "17", "--num-requests", "1",
        )
    assert exit_code == 0 and len(server.payloads) == 1
    assert server.payloads[0]["max_tokens"] == 17
    summary = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert summary["num_prompts"] == 1 and summary["workload"]["output_tokens"] == 17


def test_p99_linear_interpolation_is_documented_and_deterministic() -> None:
    assert bench.linear_percentile([1.0, 2.0, 3.0, 4.0], 0.99) == pytest.approx(3.97)
    assert bench.linear_percentile([5.0], 0.99) == 5.0
    assert bench.linear_percentile([], 0.99) is None
    with pytest.raises(ValueError):
        bench.linear_percentile([1.0], 1.1)


def test_delayed_image_server_mime_delay_and_safe_paths(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image_bytes = b"\x89PNG\r\n\x1a\nsynthetic"
    (image_dir / "pixel.png").write_bytes(image_bytes)
    (tmp_path / "outside.png").write_bytes(b"must-not-be-served")
    server = make_server(image_dir, port=0, delay_ms=30)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/pixel.png"
        started = time.monotonic()
        with urllib.request.urlopen(url, timeout=2) as response:
            assert response.status == 200
            assert response.headers.get_content_type() == "image/png"
            assert response.read() == image_bytes
        assert time.monotonic() - started >= 0.02

        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=2)
        connection.request("GET", "/%2e%2e/outside.png")
        traversal = connection.getresponse()
        assert traversal.status in {403, 404}
        assert traversal.read() != b"must-not-be-served"
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
