"""PNG rendering smoke test for the metric charts."""

from pathlib import Path

import pytest

pytest.importorskip("PIL")

from rsi_ascend.visualize_png import render_metric_png


def test_png_contains_a_rendered_chart_image(tmp_path: Path):
    series = {}
    for key in ("ttft_avg", "ttft_p50", "tpot_avg", "tpot_p50", "qps", "qps_per_card"):
        series[key] = {
            "label": key,
            "unit": "ms" if key != "qps" else "requests/s",
            "points": [
                {"label": "baseline", "value": 100.0, "status": "BASELINE", "rounds": [99.0, 101.0]},
                {"label": "c1-001", "value": 110.0, "status": "KEEP", "rounds": [109.0, 111.0]},
            ],
        }
    out = render_metric_png({"session_id": "test", "series": series}, tmp_path / "metrics.png")
    payload = out.read_bytes()
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    assert out.stat().st_size > 10000
