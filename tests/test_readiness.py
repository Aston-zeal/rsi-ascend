"""Readiness and warm-up gates tested with an in-memory executor."""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path
from typing import Any

import pytest

from rsi_ascend.config import Config
from rsi_ascend.executor import ExecError, Executor
from rsi_ascend.readiness import ReadinessRunner


class FakeExecutor(Executor):
    """Script HTTP responses per endpoint and record every request."""

    def __init__(
        self,
        *,
        get_results: dict[str, list[int | Exception]] | None = None,
        post_results: list[tuple[int, str] | Exception] | None = None,
        files: dict[str, str | Exception] | None = None,
    ) -> None:
        self.get_results = {url: list(results) for url, results in (get_results or {}).items()}
        self.post_results = list(post_results or [])
        self.files = dict(files or {})
        self.get_calls: list[str] = []
        self.post_calls: list[dict[str, Any]] = []
        self.read_calls: list[str] = []

    def http_get(self, url: str, *, timeout_s: float = 5.0) -> tuple[int, str]:
        self.get_calls.append(url)
        results = self.get_results.get(url, [200])
        outcome = results.pop(0) if len(results) > 1 else results[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome, ""

    def http_post_json(
        self, url: str, payload: dict[str, Any], *, timeout_s: float = 30.0
    ) -> tuple[int, str]:
        self.post_calls.append(
            {"url": url, "payload": copy.deepcopy(payload), "timeout_s": timeout_s}
        )
        outcome = self.post_results.pop(0) if self.post_results else (200, '{"choices":[{}]}')
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def read_text(self, path: str, *, timeout_s: float = 60.0) -> str:
        self.read_calls.append(path)
        outcome = self.files.get(path, ExecError(f"missing: {path}"))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_cfg(**overrides: Any) -> Config:
    data: dict[str, Any] = {"model": {"path": "test-model"}}
    data.update(overrides)
    return Config(data)


def test_wait_ready_without_endpoints_preserves_launcher_only_gate() -> None:
    executor = FakeExecutor()
    assert ReadinessRunner(make_cfg(), executor, poll_interval_s=0).wait_ready(
        url_base="http://server:8000"
    ) == []
    assert executor.get_calls == []


def test_wait_ready_polls_until_every_component_is_ready() -> None:
    base = "http://server:8000/"
    prefill = "http://server:8000/prefill/health"
    decode = "http://server:8000/decode/health"
    router = "http://router:9000/ready"
    executor = FakeExecutor(
        get_results={
            prefill: [503, 200],
            decode: [200],
            router: [0, ExecError("starting"), 200],
        }
    )
    cfg = make_cfg(
        server={
            "launch_timeout_s": 1,
            "readiness": [
                {"name": "prefill", "url": "/prefill/health"},
                {"name": "decode", "url": "decode/health"},
                {"name": "router", "url": router},
            ],
        }
    )

    result = ReadinessRunner(cfg, executor, poll_interval_s=0).wait_ready(url_base=base)

    assert [entry["name"] for entry in result] == ["prefill", "decode", "router"]
    assert [entry["status"] for entry in result] == [200, 200, 200]
    assert [entry["attempts"] for entry in result] == [2, 1, 3]
    assert executor.get_calls == [prefill, decode, router, prefill, router, router]


def test_wait_ready_timeout_names_only_pending_components_and_includes_log() -> None:
    endpoints = [
        {"name": "prefill", "url": "/prefill"},
        {"name": "decode", "url": "/decode"},
        {"name": "router", "url": "/router"},
    ]
    executor = FakeExecutor(
        get_results={
            "http://server:8000/prefill": [200],
            "http://server:8000/decode": [503],
            "http://server:8000/router": [0],
        }
    )
    cfg = make_cfg(server={"launch_timeout_s": 0, "readiness": endpoints})

    with pytest.raises(TimeoutError) as caught:
        ReadinessRunner(cfg, executor, poll_interval_s=0).wait_ready(
            url_base="http://server:8000", log_tail="NPU initialization failed"
        )

    message = str(caught.value)
    assert "decode" in message and "router" in message
    assert "prefill (/prefill" not in message
    assert "NPU initialization failed" in message


def test_warmup_disabled_is_a_noop() -> None:
    executor = FakeExecutor()
    result = ReadinessRunner(
        make_cfg(warmup={"enabled": False, "multimodal": True}), executor, poll_interval_s=0
    ).warmup(url_base="http://server:8000")
    assert result["enabled"] is False
    assert result["total_requests"] == 0 and result["modality"] == "none"
    assert result["elapsed_s"] >= 0 and executor.post_calls == []


def test_text_warmup_sends_configured_number_of_openai_requests() -> None:
    executor = FakeExecutor()
    cfg = make_cfg(warmup={"requests": 2, "prompt": "Warm it", "max_tokens": 7})

    result = ReadinessRunner(cfg, executor, poll_interval_s=0).warmup(
        url_base="http://server:8000/"
    )

    assert result["text_requests"] == 2
    assert result["multimodal_requests"] == 0
    assert result["total_requests"] == 2 and result["modality"] == "text"
    assert len(executor.post_calls) == 2
    for call in executor.post_calls:
        assert call["url"] == "http://server:8000/v1/chat/completions"
        assert call["timeout_s"] == 120.0
        assert call["payload"] == {
            "model": "test-model",
            "messages": [{"role": "user", "content": "Warm it"}],
            "max_tokens": 7,
        }


def test_multimodal_warmup_uses_local_image_in_openai_content(tmp_path: Path) -> None:
    image = tmp_path / "pixel.png"
    image_bytes = b"\x89PNG\r\n\x1a\npixel"
    image.write_bytes(image_bytes)
    encoded = base64.b64encode(image_bytes).decode("ascii")
    executor = FakeExecutor()
    cfg = make_cfg(
        warmup={
            "requests": 1,
            "multimodal": True,
            "multimodal_requests": 1,
            "multimodal_prompt": "What is shown?",
            "image_path": str(image),
            "timeout_s": 9,
        }
    )

    result = ReadinessRunner(cfg, executor, poll_interval_s=0).warmup(
        url_base="http://server:8000"
    )

    assert result["total_requests"] == 2 and result["modality"] == "multimodal"
    multimodal_payload = executor.post_calls[1]["payload"]
    content = multimodal_payload["messages"][0]["content"]
    assert content == [
        {"type": "text", "text": "What is shown?"},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{encoded}"},
        },
    ]
    assert executor.post_calls[1]["timeout_s"] == 9.0


def test_multimodal_warmup_missing_image_fails_before_any_request(tmp_path: Path) -> None:
    executor = FakeExecutor()
    cfg = make_cfg(
        warmup={
            "multimodal": True,
            "image_path": str(tmp_path / "missing.png"),
        }
    )
    with pytest.raises(RuntimeError, match="could not read warm-up image"):
        ReadinessRunner(cfg, executor, poll_interval_s=0).warmup(
            url_base="http://server:8000"
        )
    assert executor.post_calls == []


def test_multimodal_http_error_never_leaks_base64_or_response_body(tmp_path: Path) -> None:
    image = tmp_path / "secret.png"
    image.write_bytes(b"secret-image-contents")
    encoded = base64.b64encode(image.read_bytes()).decode("ascii")
    executor = FakeExecutor(post_results=[(500, json.dumps({"echo": encoded}))])
    cfg = make_cfg(
        warmup={
            "requests": 0,
            "multimodal": True,
            "image_path": str(image),
        }
    )

    with pytest.raises(RuntimeError) as caught:
        ReadinessRunner(cfg, executor, poll_interval_s=0).warmup(
            url_base="http://server:8000"
        )
    message = str(caught.value)
    assert "HTTP 500" in message
    assert encoded not in message and "secret-image-contents" not in message


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ((503, "unavailable"), "HTTP 503"),
        ((200, "not-json"), "invalid JSON"),
        ((200, '{"choices": []}'), "non-empty choices"),
    ],
)
def test_warmup_response_gates_fail_fast(
    response: tuple[int, str], expected: str
) -> None:
    executor = FakeExecutor(post_results=[response, (200, '{"choices":[{}]}')])
    cfg = make_cfg(warmup={"requests": 1})
    with pytest.raises(RuntimeError, match=expected):
        ReadinessRunner(cfg, executor, poll_interval_s=0).warmup(
            url_base="http://server:8000"
        )
    assert len(executor.post_calls) == 1
