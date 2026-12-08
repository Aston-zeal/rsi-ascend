"""Offline tests for the self-contained tuning visualization."""

import json
import base64
from pathlib import Path

from rsi_ascend.state import KEEP, REVERT, AttemptRecord, MeasurementRecord, SessionState, StackStep
from rsi_ascend.visualize import build_visualization_data, render_html, write_visualization


def measurement(value: float, label: str) -> MeasurementRecord:
    return MeasurementRecord(
        label,
        "fp",
        {
            "output_tps": value,
            "request_tps": value / 10,
            "qps_per_card": value / 160,
            "ttft_avg_ms": 100.0,
            "ttft_p50_ms": 90.0,
            "tpot_avg_ms": 20.0,
            "tpot_p50_ms": 18.0,
        },
        True,
        0.8,
        rounds=[{"request_tps": value / 10, "ttft_avg_ms": 100.0, "ttft_p50_ms": 90.0, "tpot_avg_ms": 20.0, "tpot_p50_ms": 18.0}],
    )


def sample_state() -> SessionState:
    state = SessionState("viz", created_unix=1000.0, budget_minutes=60)
    state.identity = {"model": "m", "hardware": "Ascend910B4"}
    state.baseline = measurement(100.0, "baseline").__dict__
    state.attempts = [
        AttemptRecord("c1-001", 1, "FRAMEWORK", "explore_config", "batch", KEEP, "ok", "config", 5.0, candidate=measurement(105.0, "c1-001")),
        AttemptRecord("c1-002", 1, "KERNEL", "delegate_kernel", "bad", REVERT, "regressed", "kernel", -4.0, candidate=measurement(96.0, "c1-002")),
    ]
    state.current_metric = 105.0
    state.phase_history = [{"phase": "PRELUDE", "started": 1000.0, "ended": 1002.0, "duration_s": 2.0, "cycle": 1}]
    state.stack = [StackStep("batch", "config", {}, "fp", KEEP, 5.0)]
    state.profile = {"top_kernels": [{"name": "attention", "pct": 45.0, "priority": 10.4}]}
    return state


def test_data_model_contains_points_attempts_phases_and_kernels():
    data = build_visualization_data(sample_state(), [{"seq": 1, "event": "judged", "status": "KEEP"}], {})
    assert data["baseline"] == 100.0
    assert [point["value"] for point in data["points"]] == [100.0, 105.0, 96.0]
    assert data["status_counts"] == {"KEEP": 1, "REVERT": 1}
    assert data["phases"][0]["duration_s"] == 2.0
    assert data["kernels"][0]["name"] == "attention"
    assert data["series"]["ttft_avg"]["points"][0]["value"] == 100.0
    assert data["series"]["ttft_p50"]["points"][0]["value"] == 90.0
    assert data["series"]["qps"]["points"][1]["value"] == 10.5
    assert data["series"]["qps"]["points"][1]["rounds"] == [10.5]
    assert data["series"]["qps_per_card"]["points"][1]["value"] == 105.0 / 160
    assert data["attempts"][0]["metrics"]["qps_per_card"] == 105.0 / 160
    assert data["events"][0]["event"] == "judged"


def test_html_is_self_contained_and_escapes_script_breakout():
    state = sample_state()
    state.attempts[0].name = '</script><script>alert("x")</script>'
    html = render_html(build_visualization_data(state, [], {}))
    assert '<script type="application/json" id="report-data">' in html
    assert '<script>alert("x")</script>' not in html
    assert "https://" not in html  # no external resources
    assert "RSI Ascend" in html
    assert 'id="series-qps_per_card"' in html


def test_write_visualization_from_recorded_files(tmp_path: Path):
    state = sample_state()
    state.save(tmp_path / "state.json")
    (tmp_path / "summary.json").write_text(json.dumps({"primary_metric": "output_tps", "baseline": 100.0, "final": 105.0}), encoding="utf-8")
    (tmp_path / "events.jsonl").write_text('{"seq":1,"event":"judged","status":"KEEP"}\n', encoding="utf-8")
    out = write_visualization(tmp_path)
    assert out == tmp_path / "tuning-report.html"
    text = out.read_text(encoding="utf-8")
    assert "主指标变化" in text and "实验明细" in text and "协调器事件" in text


def test_png_can_be_embedded_in_html():
    encoded = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
    html = render_html(build_visualization_data(sample_state(), [], {}), png_base64=encoded)
    assert f"data:image/png;base64,{encoded}" in html
    assert "统计图总览" in html
