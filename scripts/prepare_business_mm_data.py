#!/usr/bin/env python3
"""Prepare a reproducible Qwen business multimodal chat workload.

Run this inside the serving container, where the local model's transformers
processor and Pillow are available. Only short progress summaries are printed;
large prompts are written to requests.json, never to stdout.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

DEFAULT_SEED = 20261207

_SYSTEM_SENTENCES = (
    "You are the operations analysis assistant for a multi-site retail business.",
    "Use the supplied evidence carefully and keep factual observations separate from recommendations.",
    "Account for regional seasonality, inventory constraints, fulfilment capacity, and customer service impact.",
    "When several explanations are plausible, identify the decision-relevant uncertainty without inventing data.",
    "Organize the final response into findings, operational risks, recommended actions, and verification steps.",
    "Respect privacy and do not infer sensitive attributes about customers or employees.",
    "Treat every image as business evidence and compare trends across stores before drawing a conclusion.",
    "Use concise professional language while preserving important quantities, exceptions, and dependencies.",
)

_USER_SENTENCES = (
    "Review the attached dashboard images for the weekly trading and fulfilment meeting.",
    "Reconcile sales momentum with stock availability, staffing limits, delivery promises, and returns.",
    "Identify the most material exceptions and explain which visual evidence supports each observation.",
    "Compare the regions and channels, then prioritize actions by customer impact and implementation effort.",
    "Include an operating checklist for store leaders and a follow-up plan for the central support teams.",
    "Do not assume that a visible correlation proves causation; state what additional checks are needed.",
    "Consider both immediate remediation and structural changes that could prevent the issue next week.",
    "Keep the final answer focused on decisions that can be assigned, scheduled, and measured.",
)


@dataclass
class PromptMeasurement:
    """Token counts from one rendered prompt; null values are not estimates."""

    actual_input_tokens: int | None
    rendered_template_tokens: int
    image_tokens: int | None
    per_image_tokens: list[int] | None


class PromptMeasurer:
    """Render chat prompts and measure image-expanded input_ids with AutoProcessor."""

    def __init__(self, tokenizer: Any, processor: Any, num_images: int) -> None:
        self.tokenizer = tokenizer
        self.processor = processor
        self.num_images = num_images
        self.processor_warning: str | None = None
        self.template_backend = "AutoProcessor.apply_chat_template"

    def render(self, messages: list[dict[str, Any]], *, generation_prompt: bool) -> str:
        template = getattr(self.processor, "apply_chat_template", None)
        if template is None:
            template = self.tokenizer.apply_chat_template
            self.template_backend = "AutoTokenizer.apply_chat_template"
        rendered = template(messages, tokenize=False, add_generation_prompt=generation_prompt)
        if not isinstance(rendered, str):
            raise TypeError("the chat template did not return a string when tokenize=False")
        return rendered

    def text_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def rendered_tokens(self, rendered: str) -> int:
        return len(self.tokenizer.encode(rendered, add_special_tokens=False))

    def system_prompt_tokens(self, system_text: str, include_system: bool = True) -> int:
        if not include_system:
            return 0
        # Qwen's chat template requires a user query, so measure the incremental
        # contribution of system content against the same minimal user message.
        user = {"role": "user", "content": "Reply briefly."}
        with_system = [{"role": "system", "content": system_text}, user]
        return self.rendered_tokens(self.render(with_system, generation_prompt=False)) - self.rendered_tokens(
            self.render([user], generation_prompt=False)
        )

    def measure(self, messages: list[dict[str, Any]], images: list[Any]) -> PromptMeasurement:
        rendered = self.render(messages, generation_prompt=True)
        template_tokens = self.rendered_tokens(rendered)
        if self.processor_warning is not None:
            return PromptMeasurement(None, template_tokens, None, None)
        try:
            encoded = self.processor(
                text=[rendered],
                images=images or None,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"]
            actual = int(input_ids.shape[-1])
        except Exception as exc:  # processor capability differs across model releases
            self.processor_warning = f"AutoProcessor token measurement unavailable: {type(exc).__name__}"
            return PromptMeasurement(None, template_tokens, None, None)

        image_tokens: int | None = None
        per_image: list[int] | None = None
        if images:
            # The text template has one image placeholder per image. The processor
            # expands those placeholders; all other prompt tokens remain present.
            image_tokens = actual - template_tokens + len(images)
            if image_tokens < 0:
                image_tokens = None
            elif image_tokens % len(images) == 0:
                # Calibration and generated requests use equal-sized images, so an
                # exact division provides measured per-image placeholder lengths.
                per_image = [image_tokens // len(images)] * len(images)
        return PromptMeasurement(actual, template_tokens, image_tokens, per_image)


def _text_prefix(kind: str, request_index: int, length: int) -> str:
    sentences = _SYSTEM_SENTENCES if kind == "system" else _USER_SENTENCES
    chunks: list[str] = []
    current_length = 0
    segment = 0
    while current_length < length:
        sentence = sentences[segment % len(sentences)]
        chunk = (
            f"[{kind} case {request_index:05d} segment {segment:05d}] "
            f"{sentence} Evidence group {segment:04d} remains deterministic."
        )
        chunks.append(chunk)
        current_length += len(chunk) + 1
        segment += 1
    return " ".join(chunks)[:length]


def _fit_text(
    builder: Callable[[int], str],
    measure: Callable[[str], int],
    target_tokens: int,
) -> tuple[str, int]:
    """Binary-search a character prefix using measured tokens, not a chars/token guess."""
    if target_tokens <= 0:
        return "", measure("")

    low = 0
    high = max(512, target_tokens * 5)
    high_text = builder(high)
    high_count = measure(high_text)
    while high_count < target_tokens and high < 2_000_000:
        low = high + 1
        high *= 2
        high_text = builder(high)
        high_count = measure(high_text)

    best_text = high_text
    best_count = high_count
    best_distance = abs(high_count - target_tokens)
    empty_count = measure("")
    if abs(empty_count - target_tokens) < best_distance:
        best_text, best_count, best_distance = "", empty_count, abs(empty_count - target_tokens)

    # A character-granularity search normally reaches the exact token count; if
    # token boundaries make that impossible, retain the nearest measured prefix.
    for _ in range(18):
        if best_distance == 0 or low > high:
            break
        middle = (low + high) // 2
        text = builder(middle)
        count = measure(text)
        distance = abs(count - target_tokens)
        if distance < best_distance or (distance == best_distance and middle < len(best_text)):
            best_text, best_count, best_distance = text, count, distance
        if count < target_tokens:
            low = middle + 1
        else:
            high = middle - 1
    return best_text, best_count


def _make_image(image_module: Any, draw_module: Any, size: int, seed: int) -> Any:
    """Create a deterministic RGB PNG source using only simple raster shapes."""
    rng = random.Random(seed)
    background = tuple(rng.randrange(180, 246) for _ in range(3))
    image = image_module.new("RGB", (size, size), background)
    draw = draw_module.Draw(image)
    margin = max(2, size // 24)
    draw.rectangle(
        (margin, margin, size - margin - 1, size - margin - 1),
        outline=tuple(rng.randrange(20, 150) for _ in range(3)),
        width=max(1, size // 96),
    )
    for shape_index in range(5):
        color = tuple(rng.randrange(20, 230) for _ in range(3))
        x0 = rng.randrange(margin, max(margin + 1, size // 2))
        y0 = rng.randrange(margin, max(margin + 1, size // 2))
        x1 = rng.randrange(max(x0 + 1, size // 2), size - margin)
        y1 = rng.randrange(max(y0 + 1, size // 2), size - margin)
        if (shape_index + seed) % 2:
            draw.ellipse((x0, y0, x1, y1), fill=color)
        else:
            draw.rectangle((x0, y0, x1, y1), fill=color)
    return image


def _calibrate_image_size(
    measurer: PromptMeasurer,
    image_module: Any,
    draw_module: Any,
    num_images: int,
    image_token_target: int,
    seed: int,
) -> tuple[int, int | None, list[int] | None]:
    if num_images == 0:
        return 0, 0, []
    target_per_image = image_token_target / num_images
    best: tuple[float, int, int, list[int] | None] | None = None
    # Qwen image processors resize to patch/merge boundaries. Sampling those
    # boundaries avoids many equivalent sizes while allowing processor-specific
    # token counts rather than assuming a fixed formula.
    for size in range(56, 561, 28):
        images = [_make_image(image_module, draw_module, size, seed + i) for i in range(num_images)]
        messages = [{"role": "user", "content": [*_image_parts(num_images, placeholder=True), {"type": "text", "text": "Calibrate."}]}]
        measured = measurer.measure(messages, images)
        if measured.actual_input_tokens is None or measured.image_tokens is None:
            return 224, None, None
        average = measured.image_tokens / num_images
        candidate = (abs(average - target_per_image), size, measured.image_tokens, measured.per_image_tokens)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
        if average == target_per_image:
            break
    assert best is not None
    return best[1], best[2], best[3]


def _image_parts(num_images: int, *, placeholder: bool = False, urls: list[str] | None = None) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for index in range(num_images):
        if placeholder:
            # Local processor chat templates accept image placeholders; actual
            # pixel inputs are passed separately to AutoProcessor.
            parts.append({"type": "image"})
        else:
            assert urls is not None
            parts.append({"type": "image_url", "image_url": {"url": urls[index]}})
    return parts


def _request_messages(system_text: str, user_text: str, urls: list[str], *, local: bool) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if system_text:
        messages.append({"role": "system", "content": system_text})
    parts = _image_parts(len(urls), placeholder=local, urls=None if local else urls)
    parts.append({"type": "text", "text": user_text})
    messages.append({"role": "user", "content": parts})
    return messages


def _summary(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {"min": None, "mean": None, "max": None}
    return {"min": min(values), "mean": statistics.mean(values), "max": max(values)}


def prepare(args: argparse.Namespace) -> tuple[Path, Path]:
    try:
        from PIL import Image, ImageDraw
        from transformers import AutoProcessor, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("prepare_business_mm_data.py requires transformers and Pillow in the serving container") from exc

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    measurer = PromptMeasurer(tokenizer, processor, args.num_images)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = args.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    base_url = args.image_base_url.rstrip("/")

    image_size, calibrated_image_tokens, per_image_tokens = _calibrate_image_size(
        measurer, Image, ImageDraw, args.num_images, args.image_tokens, args.seed
    )

    system_text, measured_system_tokens = _fit_text(
        lambda length: _text_prefix("system", 0, length),
        lambda text: measurer.system_prompt_tokens(text, include_system=args.system_tokens > 0),
        args.system_tokens,
    )

    requests: list[dict[str, Any]] = []
    request_measurements: list[dict[str, Any]] = []
    for request_index in range(args.num_requests):
        filenames = [f"request_{request_index:05d}_image_{image_index:02d}.png" for image_index in range(args.num_images)]
        urls = [f"{base_url}/{filename}" for filename in filenames]
        images = [
            _make_image(
                Image,
                ImageDraw,
                image_size,
                args.seed + (request_index + 1) * 1_000_003 + image_index * 97,
            )
            for image_index in range(args.num_images)
        ]
        for image, filename in zip(images, filenames):
            image.save(image_dir / filename, format="PNG", compress_level=6)

        # Equal-sized images have a fixed processor expansion. Measure the empty-user
        # request once, then fit only the user text with the tokenizer instead of
        # running the full image processor for every binary-search iteration.
        base_measurement = measurer.measure(_request_messages(system_text, "", urls, local=True), images)
        if base_measurement.actual_input_tokens is not None:
            user_target = max(1, args.total_tokens - base_measurement.actual_input_tokens)
            user_text, fitted_user_tokens = _fit_text(
                lambda length: _text_prefix("business", request_index, length),
                measurer.text_tokens,
                user_target,
            )
            fitted_count = base_measurement.actual_input_tokens + fitted_user_tokens
        else:
            def measure_user(user_text: str) -> int:
                local_messages = _request_messages(system_text, user_text, urls, local=True)
                measured = measurer.measure(local_messages, images)
                # Fallback used only when input_ids cannot be obtained. Metadata
                # keeps actual_input_tokens null rather than calling this measured.
                return measured.rendered_template_tokens + args.image_tokens - len(images)

            user_text, fitted_count = _fit_text(
                lambda length: _text_prefix("business", request_index, length),
                measure_user,
                args.total_tokens,
            )
        local_messages = _request_messages(system_text, user_text, urls, local=True)
        final_measurement = measurer.measure(local_messages, images)
        openai_messages = _request_messages(system_text, user_text, urls, local=False)
        request_id = f"business-{request_index:05d}"
        requests.append({
            "id": request_id,
            "model": args.served_model_name,
            "messages": openai_messages,
            "max_tokens": args.output_tokens,
            "temperature": 0,
            "ignore_eos": True,
        })
        request_measurements.append({
            "request_id": request_id,
            "actual_input_tokens": final_measurement.actual_input_tokens,
            "estimated_input_tokens": None if final_measurement.actual_input_tokens is not None else fitted_count,
            "system_prompt_tokens": measured_system_tokens,
            "system_text_tokens": measurer.text_tokens(system_text),
            "user_text_tokens": measurer.text_tokens(user_text),
            "image_tokens": final_measurement.image_tokens,
            "num_images": len(images),
            "output_tokens": args.output_tokens,
        })
        if request_index == 0 or (request_index + 1) % 10 == 0 or request_index + 1 == args.num_requests:
            print(
                f"prepared={request_index + 1}/{args.num_requests} "
                f"input_tokens={final_measurement.actual_input_tokens if final_measurement.actual_input_tokens is not None else 'unmeasured'}",
                flush=True,
            )

    workload = {
        "num_requests": args.num_requests,
        "num_images": args.num_images,
        "target_input_tokens": args.total_tokens,
        "target_image_tokens": args.image_tokens,
        "target_system_tokens": args.system_tokens,
        "output_tokens": args.output_tokens,
    }
    request_document = {
        "format_version": 1,
        "model": args.served_model_name,
        "workload": workload,
        "requests": requests,
    }
    requests_path = args.output_dir / "requests.json"
    requests_path.write_text(json.dumps(request_document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    actual_inputs = [item["actual_input_tokens"] for item in request_measurements if item["actual_input_tokens"] is not None]
    actual_images = [item["image_tokens"] for item in request_measurements if item["image_tokens"] is not None]
    metadata = {
        "format_version": 1,
        "model_path": str(args.model_path),
        "served_model_name": args.served_model_name,
        "seed": args.seed,
        "workload": workload,
        "image_base_url": args.image_base_url,
        "image_directory": "images",
        "image_size": {"width": image_size, "height": image_size} if args.num_images else None,
        "calibrated_image_tokens_per_request": calibrated_image_tokens,
        "per_image_tokens": per_image_tokens,
        "measurement": {
            "actual_input_tokens_available": len(actual_inputs) == args.num_requests,
            "method": "AutoProcessor input_ids on rendered chat template with images and add_generation_prompt=True",
            "system_method": measurer.template_backend + " followed by AutoTokenizer with add_special_tokens=False",
            "per_image_method": "equal-sized image placeholder expansion from AutoProcessor input_ids",
            "processor_warning": measurer.processor_warning,
            "note": "Null token fields are unmeasured; estimated_input_tokens is never an actual processor count.",
        },
        "actual_input_tokens": _summary(actual_inputs),
        "actual_image_tokens": _summary(actual_images),
        "system_prompt_tokens": measured_system_tokens,
        "requests": request_measurements,
    }
    metadata_path = args.output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"requests_json={requests_path}", flush=True)
    print(f"metadata_json={metadata_path}", flush=True)
    return requests_path, metadata_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", "--model", dest="model_path", required=True, help="Local model directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-base-url", required=True, help="HTTP(S) URL prefix served by delayed_image_server.py")
    parser.add_argument("--served-model-name", default="qwen3.8-flash-next")
    parser.add_argument("--num-images", type=int, default=15)
    parser.add_argument("--total-tokens", type=int, default=12000)
    parser.add_argument("--image-tokens", type=int, default=3000)
    parser.add_argument("--system-tokens", type=int, default=2000)
    parser.add_argument("--output-tokens", type=int, default=700)
    parser.add_argument("--num-requests", type=int, default=100)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if args.num_images < 0 or args.num_requests <= 0:
        parser.error("num-images must be non-negative and num-requests must be positive")
    if min(args.total_tokens, args.image_tokens, args.system_tokens, args.output_tokens) < 0 or args.output_tokens == 0:
        parser.error("token targets must be non-negative and output-tokens must be positive")
    if args.system_tokens + args.image_tokens >= args.total_tokens:
        parser.error("total-tokens must exceed system-tokens plus image-tokens")
    parsed_url = urllib.parse.urlsplit(args.image_base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        parser.error("image-base-url must be an absolute HTTP(S) URL")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    prepare(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
