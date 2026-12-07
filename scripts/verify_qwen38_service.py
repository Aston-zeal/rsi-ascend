#!/usr/bin/env python3
"""Warm up and verify the Qwen3.8-Flash-Next OpenAI-compatible service."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import time
import urllib.request
from pathlib import Path
from typing import Any


def post_json(url: str, payload: dict[str, Any], timeout: float) -> tuple[dict[str, Any], float]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - configured local service
        body = json.loads(response.read().decode("utf-8"))
    return body, time.monotonic() - started


def chat_payload(model: str, prompt: str, max_tokens: int, image: Path | None = None) -> dict[str, Any]:
    content: str | list[dict[str, Any]] = prompt
    if image is not None:
        mime = mimetypes.guess_type(image.name)[0] or "image/png"
        encoded = base64.b64encode(image.read_bytes()).decode("ascii")
        content = [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
            {"type": "text", "text": prompt},
        ]
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8088")
    parser.add_argument("--model", default="qwen3.8-flash-next")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/data/rsi-ascend/logs/verification.json"))
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--multimodal-max-tokens", type=int, default=256)
    args = parser.parse_args()

    with urllib.request.urlopen(f"{args.url}/v1/models", timeout=30) as response:  # noqa: S310
        models = json.loads(response.read().decode("utf-8"))

    results: list[dict[str, Any]] = []
    requests: list[tuple[str, Path | None]] = [("Hello, warm up the server.", None)] * 3
    if args.image:
        requests.append(("Describe this image briefly.", args.image))
    for index, (prompt, image) in enumerate(requests, 1):
        body, elapsed = post_json(
            f"{args.url}/v1/chat/completions",
            chat_payload(args.model, prompt, args.multimodal_max_tokens if image else args.max_tokens, image),
            args.timeout,
        )
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError(f"warm-up request {index} returned no choices")
        results.append({
            "index": index,
            "modality": "multimodal" if image else "text",
            "elapsed_s": round(elapsed, 3),
            "finish_reason": choices[0].get("finish_reason"),
            "content": (choices[0].get("message") or {}).get("content"),
            "usage": body.get("usage"),
        })
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)

    report = {"url": args.url, "model": args.model, "models": models, "warmup": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"verification={args.output}")


if __name__ == "__main__":
    main()
