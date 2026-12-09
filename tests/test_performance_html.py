import json
from pathlib import Path

from rsi_ascend.capacity import analyze as capacity
from rsi_ascend.performance_html import write_performance
from rsi_ascend.roofline import analyze as roofline


def test_combined_report_keeps_units_and_source_labels(tmp_path):
    hardware = json.loads((Path(__file__).resolve().parents[1] / "examples/roofline.synthetic.json").read_bytes())
    hardware["samples"][0]["id"] = "<expert>"
    roof = roofline(hardware)
    point = {"offered_rps": 1.9, "rounds": [{"completed": 100, "duration_s": 61,
             "success_rate": 1, "ttft_p50_ms": 390, "tpot_avg_ms": 13}] * 2}
    cap = capacity([point], cards=8, ttft=550, tpot=9)
    page = tmp_path / "performance.html"
    write_performance(page, cap, roof)
    html = page.read_text(encoding="utf-8")
    for field in ("QPS / 物理卡", "13.00 / 9.00 ms", "吞吐上限 TOP/s", "运算强度", "54.1%", "synthetic", "&lt;expert&gt;"):
        assert field in html
    assert "<expert>" not in html and "https://" not in html


def test_missing_roof_does_not_render_a_numeric_ceiling(tmp_path):
    page = tmp_path / "report.html"
    write_performance(page, roof={"status": "insufficient_evidence"})
    html = page.read_text(encoding="utf-8")
    assert "当前上限待测" in html and "<svg " not in html
