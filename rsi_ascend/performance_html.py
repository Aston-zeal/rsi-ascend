"""Offline capacity and single-die roofline report. All measurements remain in their own units."""
import math
from html import escape

from .util import write_text_atomic


def text(value):
    return escape(str(value))


def num(value, digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"


def table(headings, rows):
    head = "".join(f"<th>{text(h)}</th>" for h in headings)
    body = "".join("<tr>" + "".join(f"<td>{text(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def capacity_panel(cap):
    labels = {"pass": "达标", "fail": "越线", "mixed": "轮次不一致", "unreplicated": "待复测"}
    parts = ["<h2>业务容量</h2><div class='cards'>"]
    for key, title in [("highest_verified_pass_qps_per_card", "已验证达标 · 最高"),
                       ("lowest_observed_fail_qps_per_card", "已观测越线 · 最低"),
                       ("estimated_capacity_qps_per_card", "容量边界 · 插值估计")]:
        parts.append(f"<article>{title}<strong>{num(cap[key], 4)}</strong>QPS / 物理卡</article>")
    parts.append("</div><h3>各发送速率下的延迟</h3><p>每档取正式轮次中的最大值。竖线表示严格达标门限；条长按对应指标门限归一化。</p>")
    fields = [("ttft_p50_ms", "TTFT p50"), ("tpot_avg_ms", "TPOT avg")]
    ratios = [p["worst_round"][k] / cap["limits"][k] for p in cap["curve"] for k, _ in fields]
    scale = max([1.25, *ratios]) * 1.05
    for point in cap["curve"]:
        parts.append(f"<h4>{num(point['offered_rps'])} 请求/秒 · {text(point['rounds'])} 轮</h4>")
        for key, name in fields:
            v, limit = point["worst_round"][key], cap["limits"][key]
            parts.append(f"<div class='bar'><span>{name}</span><div class='track'><i class='{'miss' if v >= limit else 'ok'}' style='width:{100*v/limit/scale:.3f}%'></i>"
                         f"<b style='left:{100/scale:.3f}%'></b></div><span>{num(v)} / {num(limit)} ms</span></div>")
    parts.append(table(["整机发送 RPS", "完成 QPS/物理卡 · 中位数", "完成 QPS/物理卡 · 范围", "判定"],
                       [[num(p["offered_rps"]), num(p["completed_qps_per_card"], 4),
                         " – ".join(num(v, 4) for v in p["completed_qps_range"]), labels[p["status"]]] for p in cap["curve"]]))
    if cap["estimated_capacity_qps_per_card"] is None:
        parts.append("<p>现有负载点尚未形成可插值的容量边界。</p>")
    if cap.get("next_offered_rps") is not None:
        parts.append(f"<p>建议下一档整机发送速率 <strong>{num(cap['next_offered_rps'])} 请求/秒</strong>。</p>")
    return "".join(parts)


def roof_chart(roof):
    samples = roof["samples"]
    ridge = roof["ridge_ops_per_byte"]
    peak = roof["hardware"]["peak_tops"]
    xmin = math.floor(math.log10(min([ridge, *(s["ops_per_byte"] for s in samples)]))) - 1
    xmax = math.ceil(math.log10(max([ridge, *(s["ops_per_byte"] for s in samples)]))) + 1
    start = peak * 10**xmin / ridge
    rates = [s["achieved_tops"] for s in samples if "achieved_tops" in s]
    ymin = math.floor(math.log10(min([start, peak, *rates])))
    ymax = max(ymin + 1, math.ceil(math.log10(max([peak, *rates]))) + 1)
    def x(v):
        return 78 + 560 * (math.log10(v) - xmin) / (xmax - xmin)
    def y(v):
        return 215 - 186 * (math.log10(v) - ymin) / (ymax - ymin)
    parts = ["<svg viewBox='0 0 690 267' role='img' aria-label='双对数 Roofline 算子吞吐上限图'>"]
    for i in range(xmin, xmax + 1, max(1, math.ceil((xmax-xmin)/7))):
        px = x(10**i)
        parts.append(f"<path d='M{px} 27 V215' class='grid'/><text x='{px}' y='235' text-anchor='middle'>1e{i}</text>")
    for i in range(ymin, ymax + 1, max(1, math.ceil((ymax-ymin)/6))):
        py = y(10**i)
        parts.append(f"<path d='M78 {py} H638' class='grid'/><text x='70' y='{py+4}' text-anchor='end'>1e{i}</text>")
    parts.append(f"<path d='M78 {y(start)} L{x(ridge)} {y(peak)} H638' stroke='#086859' fill='none' stroke-width='3'/>")
    for s in samples:
        for key, color in [("ceiling_tops", "#086859"), ("achieved_tops", "#b75126")]:
            if key in s:
                parts.append(f"<circle cx='{x(s['ops_per_byte'])}' cy='{y(s[key])}' r='4' fill='{color}'><title>{text(s['id'])} · {key} {num(s[key])} TOP/s</title></circle>")
    parts.append("<text x='8' y='16'>TOP/s</text><text x='355' y='260' text-anchor='middle'>运算强度（ops/byte）</text></svg>")
    return "".join(parts)


def roof_panel(roof):
    parts = ["<h2>算子上限 · 单 die Roofline</h2>"]
    if not roof or roof.get("status") != "modeled":
        parts.append("<h3>当前上限待测</h3><p>需要同一精度、同一 die 的计算峰值和 HBM 带宽，以及同一次算子调用的运算数和 HBM 读写字节。对照实测还需该调用的设备耗时。</p>")
    else:
        hw = roof["hardware"]
        parts.append(f"<p>{text(hw['soc'])} · {text(hw['dtype'])} · {text(hw['kind'])} · 计算峰值 {num(hw['peak_tops'])} TOP/s · HBM {num(hw['hbm_gbps'])} GB/s。峰值来源：{text(hw['source'])}</p>")
        parts.extend([roof_chart(roof), "<p>绿线与绿点为模型上限，橙点为样本耗时折算的吞吐。两轴均为对数刻度。</p>"])
        rows = []
        for s in roof["samples"]:
            rows.append([s["id"], s.get("rank", "—"), s["traffic_kind"], s["limiting_roof"],
                         num(s["ceiling_tops"], 3), num(s["roof_time_us"], 3), num(s.get("duration_us"), 3),
                         "核对模型口径" if s.get("above_model_ceiling") else
                         (f"{100*s['fraction_of_roof']:.1f}%" if "fraction_of_roof" in s else "—")])
        parts.append(table(["算子样本", "Rank", "访存口径", "限制侧", "吞吐上限 TOP/s", "理想下限 μs", "样本耗时 μs", "达到上限"], rows))
    parts.append("<p>吞吐上限 = min(计算峰值，HBM 带宽 × 运算强度)。理想耗时下限 = max(计算耗时，HBM 访存耗时)。端到端 TPOT 还受集合通信、调度、重叠和 MTP 影响。</p>")
    return "".join(parts)


STYLE = """*{box-sizing:border-box}body{margin:0;background:#f2f5f4;color:#172c2c;font:16px/1.55 system-ui,sans-serif}
main{max-width:1060px;margin:auto;padding:32px 18px}header,section{background:white;padding:clamp(18px,4vw,38px);margin-bottom:16px;border:1px solid #d9e4e1;border-radius:12px}
header{border-top:5px solid #086859}h1,h2,h3,h4,p{margin:0 0 12px}h2{font-size:23px}h3,h4{margin-top:20px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:10px}article{background:#edf5f2;padding:14px;color:#38574e}
article strong{display:block;font-size:28px;color:#124e43}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:10px;text-align:left;border-bottom:1px solid #dce7e5}th{background:#eff5f4}
.bar{display:grid;grid-template-columns:76px 1fr 150px;align-items:center;gap:8px;margin:6px 0;font-size:14px}.track{position:relative;height:12px;background:#edf1f0}.track i{height:100%;display:block}.track b{position:absolute;top:-3px;height:18px;border-left:2px solid #172c2c}.ok{background:#238a75}.miss{background:#b75126}svg{width:100%;max-width:800px}.grid{stroke:#d4e1dd}.scroll,svg{margin:12px 0}svg text{font-size:12px;fill:#3d544f}summary{cursor:pointer}code{overflow-wrap:anywhere}@media print{section,header{break-inside:avoid}body{background:white}}"""


def write_performance(path, capacity=None, roof=None, *, context="", callsite=None):
    sections = []
    if capacity:
        sections.append(capacity_panel(capacity))
        if not context:
            context = f"{capacity['physical_cards']} 张物理卡 · {capacity.get('data_kind', '归档业务压测')}"
    sections.append(roof_panel(roof))
    if callsite and callsite.get("production"):
        timings = [r["median_device_us"] for r in callsite["production"]]
        rows = [[r["calls"], num(r["median_device_us"], 3), r["rank"], r["input_shapes"]]
                for r in callsite["production"]]
        sections.append(f"<h2>{text(callsite['operator'])} · 归档实测</h2><p>按 rank 和输入形状分组，融合算子设备耗时中位数为 <strong>{num(min(timings), 3)} – {num(max(timings), 3)} μs</strong>。内部专家 GEMM 需要独立计时。</p>"
                        + table(["调用数", "设备耗时中位数 μs", "Rank", "输入形状"], rows))
    write_text_atomic(path, "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                      f"<title>Ascend 推理性能评估</title><style>{STYLE}</style><main><header><h1>Ascend 推理性能评估</h1><p>{text(context)}</p></header>"
                      + "".join(f"<section>{s}</section>" for s in sections) + "</main></html>")
