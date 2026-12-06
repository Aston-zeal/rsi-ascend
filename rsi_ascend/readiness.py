"""Deployment readiness gates and OpenAI-compatible warm-up requests."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

from .config import Config
from .executor import ExecError, Executor

DEFAULT_WARMUP_PROMPT = "Hello, warm up the server."
DEFAULT_MULTIMODAL_PROMPT = "Describe this image briefly."


def _join_url(url_base: str, path_or_url: str) -> str:
    """Resolve a configured path against the server base, preserving absolute URLs."""
    if path_or_url.startswith(("http://", "https://")):
        return path_or_url
    return f"{url_base.rstrip('/')}/{path_or_url.lstrip('/')}"


def _request_count(value: Any, setting: str) -> int:
    """Return a non-negative request count or raise a gate-specific error."""
    try:
        count = int(value)
    except (TypeError, ValueError):
        raise RuntimeError(f"{setting} must be a non-negative integer") from None
    if count < 0:
        raise RuntimeError(f"{setting} must be a non-negative integer")
    return count


class ReadinessRunner:
    """Wait for every configured component, then gate measurements on warm-up."""

    def __init__(self, cfg: Config, executor: Executor, *, poll_interval_s: float = 5.0) -> None:
        self.cfg = cfg
        self.executor = executor
        self.poll_interval_s = poll_interval_s

    def wait_ready(self, *, url_base: str, log_tail: str = "") -> list[dict[str, Any]]:
        """Poll all configured readiness endpoints until each returns HTTP 200.

        An absent ``server.readiness`` list deliberately performs no additional
        checks: the launcher's own health check remains the only readiness gate.
        """
        configured = self.cfg.get("server.readiness", []) or []
        endpoints: list[dict[str, Any]] = [
            {
                "name": str(item["name"]),
                "url": _join_url(url_base, str(item["url"])),
                "attempts": 0,
                "status": 0,
                "ready": False,
                "elapsed_s": 0.0,
            }
            for item in configured
        ]
        if not endpoints:
            return []

        started = time.monotonic()
        timeout_s = float(self.cfg.get("server.launch_timeout_s", 900))
        deadline = started + timeout_s
        while True:
            for endpoint in endpoints:
                if endpoint["ready"]:
                    continue
                endpoint["attempts"] += 1
                try:
                    status, _ = self.executor.http_get(endpoint["url"])
                except (ExecError, OSError):
                    # Starting components and SSH transports can fail transiently.
                    status = 0
                endpoint["status"] = status
                if status == 200:
                    endpoint["ready"] = True
                    endpoint["elapsed_s"] = time.monotonic() - started

            if all(endpoint["ready"] for endpoint in endpoints):
                return [
                    {
                        "name": endpoint["name"],
                        "url": endpoint["url"],
                        "status": 200,
                        "attempts": endpoint["attempts"],
                        "elapsed_s": endpoint["elapsed_s"],
                    }
                    for endpoint in endpoints
                ]

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                not_ready = [
                    f"{endpoint['name']} ({endpoint['url']}, last HTTP {endpoint['status']})"
                    for endpoint in endpoints
                    if not endpoint["ready"]
                ]
                tail = log_tail if log_tail else "<empty>"
                raise TimeoutError(
                    f"components not ready within {timeout_s:g} s: {', '.join(not_ready)}\n"
                    f"Log tail:\n{tail}"
                )
            time.sleep(min(self.poll_interval_s, remaining))

    def warmup(self, *, url_base: str) -> dict[str, Any]:
        """Send configured text and optional image+text chat requests.

        Response bodies are intentionally omitted from errors: an OpenAI server
        may echo a request, including its embedded image, in an error response.
        """
        started = time.monotonic()
        if not bool(self.cfg.get("warmup.enabled", True)):
            return {
                "enabled": False,
                "text_requests": 0,
                "multimodal_requests": 0,
                "total_requests": 0,
                "modality": "none",
                "elapsed_s": time.monotonic() - started,
            }

        text_requests = _request_count(self.cfg.get("warmup.requests", 3), "warmup.requests")
        multimodal = bool(self.cfg.get("warmup.multimodal", False))
        multimodal_requests = _request_count(
            self.cfg.get("warmup.multimodal_requests", 1), "warmup.multimodal_requests"
        ) if multimodal else 0
        model = str(self.cfg.get("warmup.model") or self.cfg.get("model.path") or "")
        if not model:
            raise RuntimeError("warmup.model or model.path is required for warm-up")
        max_tokens = int(self.cfg.get("warmup.max_tokens", 16))
        timeout_s = float(self.cfg.get("warmup.timeout_s", 120))
        url = _join_url(url_base, str(self.cfg.get("warmup.path", "/v1/chat/completions")))
        text_prompt = str(self.cfg.get("warmup.prompt", DEFAULT_WARMUP_PROMPT))

        image_data_url: str | None = None
        multimodal_prompt = str(
            self.cfg.get("warmup.multimodal_prompt", DEFAULT_MULTIMODAL_PROMPT)
        )
        if multimodal:
            # Prepare the image before any request so a missing file fails fast.
            image_data_url = self._image_data_url()

        for index in range(1, text_requests + 1):
            payload = self._chat_payload(model, text_prompt, max_tokens)
            self._post_and_validate(url, payload, timeout_s, "text", index)
        for index in range(1, multimodal_requests + 1):
            # ``image_data_url`` is populated above whenever this loop can run.
            assert image_data_url is not None
            payload = self._chat_payload(
                model, multimodal_prompt, max_tokens, image_data_url=image_data_url
            )
            self._post_and_validate(url, payload, timeout_s, "multimodal", index)

        return {
            "enabled": True,
            "text_requests": text_requests,
            "multimodal_requests": multimodal_requests,
            "total_requests": text_requests + multimodal_requests,
            "modality": "multimodal" if multimodal else "text",
            "elapsed_s": time.monotonic() - started,
        }

    def _image_data_url(self) -> str:
        """Read a local image and return its OpenAI data URL without logging bytes."""
        configured = self.cfg.get("warmup.image_path")
        if not configured:
            raise RuntimeError("warmup.image_path is required when warmup.multimodal=true")
        image_path = Path(str(configured)).expanduser()
        try:
            image_bytes = image_path.read_bytes()
        except OSError:
            raise RuntimeError(f"could not read warm-up image: {image_path}") from None
        extension = image_path.suffix.lower().lstrip(".")
        if not extension:
            raise RuntimeError("warmup.image_path must include an image file extension")
        encoded = base64.b64encode(image_bytes).decode("ascii")
        return f"data:image/{extension};base64,{encoded}"

    @staticmethod
    def _chat_payload(
        model: str, prompt: str, max_tokens: int, *, image_data_url: str | None = None
    ) -> dict[str, Any]:
        """Build an OpenAI chat payload with text or interleaved text and image."""
        content: str | list[dict[str, Any]] = prompt
        if image_data_url is not None:
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ]
        return {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
        }

    def _post_and_validate(
        self,
        url: str,
        payload: dict[str, Any],
        timeout_s: float,
        modality: str,
        request_number: int,
    ) -> None:
        """Execute one request and enforce HTTP, JSON, and choices gates."""
        label = f"{modality} warm-up request {request_number}"
        try:
            status, body = self.executor.http_post_json(url, payload, timeout_s=timeout_s)
        except Exception as exc:
            # Do not interpolate executor errors: they may contain the POST payload.
            raise RuntimeError(
                f"{label} failed before receiving a response ({type(exc).__name__})"
            ) from None
        if status != 200:
            raise RuntimeError(f"{label} returned HTTP {status}; expected HTTP 200")
        try:
            response = json.loads(body)
        except (TypeError, ValueError):
            raise RuntimeError(f"{label} returned invalid JSON") from None
        if not isinstance(response, dict) or not isinstance(response.get("choices"), list) or not response["choices"]:
            raise RuntimeError(f"{label} returned JSON without a non-empty choices list")
