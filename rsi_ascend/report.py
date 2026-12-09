"""The session report: ``report.md`` for people and ``summary.json`` for tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .measurement import gain_pct
from .config import Config
from .state import KEEP, STACK, SessionState
from .util import fmt_duration, write_json_atomic, write_text_atomic


def measurement_card_hours(cfg: Config, state: SessionState, counter: str) -> float | None:
    seconds = state.counters.get(counter)
    cards = cfg.get("server.total_cards")
    if seconds is None or not cards or cfg.get("server.kind") == "mock":
        return None
    return round(seconds * cards / 3600, 6)


def build_summary(cfg: Config, state: SessionState, *, stop_reason: str | None) -> dict[str, Any]:
    metric = str(cfg.get("objective.primary_metric", "output_tps"))
    baseline_record = state.baseline_record
    baseline = baseline_record.primary(metric) if baseline_record else None
    current = state.current_metric
    total_gain = None
    if baseline and current is not None:
        total_gain = gain_pct(current, baseline, metric=metric)
    final_record = state.current_record or {}
    accuracy_measured = final_record.get("accuracy") is not None or bool(final_record.get("accuracy_details"))
    return {
        "session_id": state.session_id,
        "model": cfg.get("model.path"),
        "hardware": state.identity.get("hardware"),
        "framework_version": state.identity.get("framework_version"),
        "precision": state.identity.get("precision"),
        "primary_metric": metric,
        "baseline": baseline,
        "final": current,
        "total_gain_pct": None if total_gain is None else round(total_gain, 3),
        "baseline_runtime_digests": baseline_record.runtime_digests if baseline_record else {},
        "final_runtime_digests": final_record.get("runtime_digests", {}),
        "decode_route": state.memory.get("decode_route"),
        "decode_promotion": state.memory.get("decode_promotion"),
        "slo_capacity": state.memory.get("slo_capacity"),
        "target_contract": state.memory.get("target_contract"),
        "measurement_runs": state.counters.get("measurement_runs"),
        "measurement_card_hours": measurement_card_hours(cfg, state, "measurement_seconds"),
        "first_gain_measurement_card_hours": measurement_card_hours(cfg, state, "first_gain_measurement_seconds"),
        "baseline_accuracy": state.baseline_accuracy,
        "final_accuracy": state.current_accuracy,
        "final_accuracy_measured": accuracy_measured,
        "baseline_accuracy_details": state.baseline_accuracy_details,
        "final_accuracy_details": state.current_accuracy_details or final_record.get("accuracy_details"),
        "baseline_metrics": baseline_record.median if baseline_record else {},
        "final_metrics": final_record.get("median", {}),
        "final_slo_ok": final_record.get("slo_ok"),
        "cycles": len(state.cycles),
        "attempts": len(state.attempts),
        "kept_steps": sum(1 for step in state.stack if step.verdict == KEEP),
        "carried_steps": sum(1 for step in state.stack if step.verdict == STACK),
        "elapsed_min": round(state.elapsed_charged_sec / 60, 1),
        "stop_reason": stop_reason,
    }


def write_report(cfg: Config, state: SessionState, work_dir: Path, *, stop_reason: str | None) -> dict[str, Any]:
    summary = build_summary(cfg, state, stop_reason=stop_reason)
    summary_path = work_dir / "summary.json"
    report_path = work_dir / "report.md"
    if capacity := summary.get("slo_capacity"):
        from .performance_html import write_performance
        roof = state.memory.get("capacity_roofline")
        write_performance(work_dir / "performance.html", capacity, roof)
        summary["performance_html"] = "performance.html"
    write_json_atomic(summary_path, summary)
    write_text_atomic(report_path, render_markdown(cfg, state, summary))
    return {**summary, "report_path": str(report_path), "summary_path": str(summary_path)}


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(cfg: Config, state: SessionState, summary: dict[str, Any]) -> str:
    metric = summary["primary_metric"]
    lines: list[str] = []
    lines.append(f"# vLLM-Ascend 调优报告：{state.session_id}")
    lines.append("")
    lines.append("## 结论")
    lines.append("")
    gain = summary["total_gain_pct"]
    if summary["final"] is None:
        lines.append("本次会话没有得到任何有效测量，请先查看下方“失败的实验”里的原因。")
    else:
        lines.append(
            f"- 主指标 `{metric}`：出厂基线 **{_fmt(summary['baseline'])}** → 最终 **{_fmt(summary['final'])}**"
            f"（{gain if gain is None else f'{gain:+.2f}'}%）"
        )
        if not summary.get("baseline_accuracy_details"):
            accuracy_note = "" if summary.get("final_accuracy_measured") else "（最终变更未单独测精度，沿用基线值）" if summary["final_accuracy"] is not None else ""
            lines.append(f"- 精度：基线 {_fmt(summary['baseline_accuracy'], 4)}，最终 {_fmt(summary['final_accuracy'], 4)}{accuracy_note}（容差 {cfg.get('objective.accuracy.tolerance')}）")
        lines.append(f"- 共 {summary['cycles']} 个迭代周期、{summary['attempts']} 次实验，保留 {summary['kept_steps']} 个变更，耗时 {fmt_duration(state.elapsed_charged_sec)}")
    lines.append(f"- 结束原因：{summary['stop_reason'] or '—'}")
    lines.append("")

    baseline_metrics = summary.get("baseline_metrics") or {}
    final_metrics = summary.get("final_metrics") or {}
    if "qps_per_card" in baseline_metrics or "qps_per_card" in final_metrics:
        lines.extend(["## PD 业务性能", "", "| 指标 | 基线 | 最终 |", "|---|---:|---:|"])
        for field, label, digits in (
            ("request_tps", "总 QPS（requests/s）", 4),
            ("qps_per_card", "单卡 QPS（requests/s/card）", 4),
            ("ttft_p50_ms", "TTFT p50（ms）", 2),
            ("tpot_avg_ms", "TPOT avg（ms）", 2),
        ):
            lines.append(f"| {label} | {_fmt(baseline_metrics.get(field), digits)} | {_fmt(final_metrics.get(field), digits)} |")
        lines.append("")
        if summary.get("final_slo_ok") is not None:
            lines.append("最终业务 SLO 已达标。" if summary["final_slo_ok"] else "当前保留的优化尚未达到全部业务 SLO。")
            lines.append("")

    baseline_details = summary.get("baseline_accuracy_details") or {}
    final_details = summary.get("final_accuracy_details") or {}
    if baseline_details or final_details:
        lines.extend(["## 分项精度", "", "| 评测 | 基线 | 最终 | 允许下降 |", "|---|---:|---:|---:|"])
        tolerances = cfg.get("objective.accuracy.tolerances") or {}
        for name in sorted(baseline_details.keys() | final_details.keys()):
            tolerance = tolerances.get(name, cfg.get("objective.accuracy.tolerance"))
            lines.append(f"| {name} | {_fmt(baseline_details.get(name), 4)} | {_fmt(final_details.get(name), 4)} | {_fmt(tolerance, 4)} |")
        lines.append("")

    lines.append("## 最终生效的配置")
    lines.append("")
    if state.stack:
        lines.append("| # | 变更 | 类型 | 判定 | 相对上一版的收益 |")
        lines.append("|---|---|---|---|---|")
        for index, step in enumerate(state.stack, 1):
            verdict = "已验证" if step.verdict == KEEP else "未单独验证（随堆栈整体验证）"
            lines.append(f"| {index} | `{step.name}` | {step.lever} | {verdict} | {step.gain_pct:+.2f}% |")
    else:
        lines.append("没有保留任何变更，最终配置即出厂基线配置。")
    lines.append("")

    lines.append("## 全部实验")
    lines.append("")
    lines.append("| 编号 | 阶段 | 实验 | 类型 | 结果 | 收益 | 原因 |")
    lines.append("|---|---|---|---|---|---|---|")
    for attempt in state.attempts:
        gain = "" if attempt.gain_pct is None else f"{attempt.gain_pct:+.2f}%"
        reason = (attempt.rule + "：" if attempt.rule else "") + attempt.reason
        lines.append(f"| {attempt.id} | {attempt.phase} | `{attempt.name}` | {attempt.lever or '—'} | {attempt.status} | {gain} | {reason.replace('|', '/')} |")
    lines.append("")

    if state.cycles:
        lines.append("## 迭代周期")
        lines.append("")
        lines.append("| 周期 | 起始指标 | 结束指标 | 周期收益 | 已用时间 |")
        lines.append("|---|---|---|---|---|")
        for cycle in state.cycles:
            gain = "" if cycle.get("gain_pct") is None else f"{cycle['gain_pct']:+.2f}%"
            lines.append(f"| {cycle['cycle']} | {_fmt(cycle.get('start_metric'))} | {_fmt(cycle.get('end_metric'))} | {gain} | {cycle.get('elapsed_min', 0)} 分钟 |")
        lines.append("")

    profile = state.profile or {}
    if profile.get("heads"):
        lines.append("## 内核热点（最近一次 profiling）")
        lines.append("")
        lines.append("| 内核 | 占 NPU 时间 | 建议优先级 |")
        lines.append("|---|---|---|")
        for row in (profile.get("top_kernels") or [])[:10]:
            pct = row.get("pct")
            # Amdahl estimate of what a 1.3x faster kernel would buy for the whole step.
            priority = row.get("priority") if row.get("priority") is not None else (pct * (1 - 1 / 1.3) if isinstance(pct, (int, float)) else None)
            lines.append(f"| `{row.get('name')}` | {_fmt(pct, 1)}% | {_fmt(priority, 1)} |")
        lines.append("")

    if state.memory.get("sweep"):
        lines.append("## 多工况验证")
        lines.append("")
        lines.append("| 工况 | 主指标 | 满足 SLO |")
        lines.append("|---|---|---|")
        for row in state.memory["sweep"]:
            value = (row.get("median") or {}).get(metric)
            lines.append(f"| `{row.get('point')}` | {_fmt(value)} | {row.get('slo_ok')} |")
        lines.append("")

    if capacity := state.memory.get("slo_capacity"):
        lines.extend(["## SLO 容量估算", "",
                      f"最高已验证达标 QPS/物理卡：{_fmt(capacity['highest_verified_pass_qps_per_card'], 4)}",
                      f"最低观测未达标 QPS/物理卡：{_fmt(capacity['lowest_observed_fail_qps_per_card'], 4)}",
                      f"边界插值估计 QPS/物理卡：{_fmt(capacity['estimated_capacity_qps_per_card'], 4)}",
                      f"负载扫描状态：{capacity['status']}（{capacity['data_kind']}）", ""])

    if state.kb_hit:
        lines.append("## 知识库")
        lines.append("")
        lines.append(f"本次会话开始时命中了相似历史配置（置信度 {state.kb_hit.get('confidence')}）。会话结束时，本次的实验结论已写回知识库。")
        lines.append("")

    lines.append("## 环境")
    lines.append("")
    host = {k: v for k, v in (state.host or {}).items() if k != "raw" and v is not None}
    for key, value in host.items():
        lines.append(f"- {key}: `{value}`")
    lines.append(f"- 预算：{cfg.get('session.budget_minutes')} 分钟；工作负载：输入 {cfg.get('workload.input_len')} / 输出 {cfg.get('workload.output_len')} tokens，{cfg.get('workload.num_prompts')} 条请求")
    lines.append("")
    return "\n".join(lines) + "\n"
