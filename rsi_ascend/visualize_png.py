"""Optional PNG rendering of TTFT/TPOT/QPS charts using Pillow.

The HTML report remains dependency-free. PNG output is intended for chat display,
slides and documents. It is enabled by the ``visual`` extra or an existing Pillow.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .state import load_state
from .visualize import build_visualization_data


def _font(size: int, bold: bool = False) -> Any:
    from PIL import ImageFont

    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _load_data(work_dir: Path) -> dict[str, Any]:
    state = load_state(work_dir / "state.json")
    summary_path = work_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    events_path = work_dir / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()] if events_path.is_file() else []
    return build_visualization_data(state, events, summary)


def render_metric_png(data: dict[str, Any], out: Path | str) -> Path:
    """Render the metric series into one PNG and return its path."""
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError("PNG visualization requires Pillow; install rsi-ascend[visual] or `pip install Pillow`") from exc

    width, height = 1600, 1370
    image = Image.new("RGB", (width, height), "#0b1220")
    draw = ImageDraw.Draw(image)
    title = _font(30, True)
    heading = _font(20, True)
    body = _font(15)
    small = _font(13)
    draw.text((50, 28), "RSI Ascend tuning metrics", font=title, fill="#e5edf8")
    draw.text(
        (50, 72),
        f"{data.get('session_id')} · {data.get('model')} · {data.get('hardware')}",
        font=body,
        fill="#94a3b8",
    )
    gain = data.get("total_gain_pct")
    if gain is not None:
        draw.text((1250, 38), f"primary gain {gain:+.2f}%", font=heading, fill="#34d399" if gain >= 0 else "#fb7185")

    specs = [
        ("ttft_avg", 50, 140, 720, 300, "#38bdf8"),
        ("ttft_p50", 830, 140, 720, 300, "#818cf8"),
        ("tpot_avg", 50, 460, 720, 300, "#a78bfa"),
        ("tpot_p50", 830, 460, 720, 300, "#f472b6"),
        ("qps", 50, 780, 1500, 350, "#34d399"),
    ]
    series_data = data.get("series", {})
    per_card = bool(series_data.get("qps_per_card", {}).get("points")) or data.get("metric") == "qps_per_card"
    if per_card:
        specs[-1] = ("qps", 50, 780, 720, 350, "#34d399")
        specs.append(("qps_per_card", 830, 780, 720, 350, "#67e8f9"))

    for key, x, y, panel_w, panel_h, color in specs:
        series = series_data.get(key, {})
        points = series.get("points", [])
        draw.rounded_rectangle((x, y, x + panel_w, y + panel_h), radius=16, fill="#111b2e", outline="#26344b")
        label = "QPS per card" if key == "qps_per_card" else series.get("label", key)
        unit = series.get("unit", "")
        digits = 4 if key == "qps_per_card" else 2
        draw.text((x + 24, y + 18), label, font=heading, fill="#e5edf8")
        if points:
            first, latest = points[0]["value"], points[-1]["value"]
            delta = ((latest - first) / first * 100) if first else 0.0
            draw.text((x + 24, y + 49), f"{first:.{digits}f} -> {latest:.{digits}f} {unit} ({delta:+.2f}%)", font=small, fill="#94a3b8")
        else:
            draw.text((x + 24, y + 49), "not collected", font=small, fill="#94a3b8")
            continue

        left, top = x + 62, y + 88
        right, bottom = x + panel_w - 26, y + panel_h - 48
        values = [value for point in points for value in (point["value"], *(point.get("rounds") or []))]
        low, high = min(values), max(values)
        if low == high:
            step = max(abs(high) * 0.1, 0.0001) if key == "qps_per_card" else 1.0
            low = max(0.0, low - step)
            high += step
        padding = (high - low) * 0.10
        low = max(0.0, low - padding)
        high += padding

        def px(index: int) -> float:
            return left + (right - left) * (0.5 if len(points) == 1 else index / (len(points) - 1))

        def py(value: float) -> float:
            return top + (bottom - top) * (high - value) / (high - low)

        for tick in range(5):
            yy = top + (bottom - top) * tick / 4
            draw.line((left, yy, right, yy), fill="#26344b", width=1)
            value = high - (high - low) * tick / 4
            tick_digits = digits if key == "qps_per_card" else 1
            draw.text((x + 8, yy - 8), f"{value:.{tick_digits}f}", font=small, fill="#94a3b8")

        line_points = [(px(index), py(point["value"])) for index, point in enumerate(points)]
        if len(line_points) > 1:
            draw.line(line_points, fill=color, width=4, joint="curve")
        for index, point in enumerate(points):
            # Repeated benchmark rounds are light dots around the median point.
            rounds = point.get("rounds") or []
            for round_index, round_value in enumerate(rounds):
                jitter = (round_index - (len(rounds) - 1) / 2) * 5
                xx, yy = px(index) + jitter, py(round_value)
                draw.ellipse((xx - 3, yy - 3, xx + 3, yy + 3), fill="#94a3b8")
            xx, yy = px(index), py(point["value"])
            point_color = "#fb7185" if point.get("status") == "REVERT" else "#fbbf24" if point.get("status") == "STACK" else color
            draw.ellipse((xx - 7, yy - 7, xx + 7, yy + 7), fill=point_color, outline="#0b1220", width=2)
            label_point = str(point.get("label", ""))
            text_width = draw.textlength(label_point, font=small)
            draw.text((xx - text_width / 2, bottom + 12), label_point, font=small, fill="#94a3b8")

    draw.text((50, 1170), "Lines: per-candidate medians. Gray dots: repeated benchmark rounds.", font=body, fill="#94a3b8")
    draw.text((50, 1202), "TTFT avg/p50 and TPOT avg/p50 are distinct measurements; QPS uses request_tps.", font=body, fill="#94a3b8")
    draw.text((50, 1260), "Simulation data" if "simulation" in str(data.get("session_id", "")).lower() else "Recorded session data", font=small, fill="#64748b")
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, format="PNG")
    return target


def write_metric_png(work_dir: Path | str, *, out: Path | str | None = None) -> Path:
    """Read a recorded session and write ``tuning-metrics.png`` beside its report."""
    work_dir = Path(work_dir).expanduser().resolve()
    target = Path(out) if out else work_dir / "tuning-metrics.png"
    if not target.is_absolute():
        target = work_dir / target
    return render_metric_png(_load_data(work_dir), target)
