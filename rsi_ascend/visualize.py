"""Render a self-contained interactive HTML report from a recorded tuning session."""

from __future__ import annotations

import json
import statistics
import base64
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .state import SessionState, load_state
from .util import write_text_atomic


def _metric(state: SessionState, summary: dict[str, Any]) -> str:
    return str(summary.get("primary_metric") or "output_tps")


# Latency percentiles are kept distinct: P50 is never inferred from P99.
SERIES_SPECS = (
    ("ttft_avg", "TTFT avg", "ttft_avg_ms", "ms"),
    ("ttft_p50", "TTFT p50", "ttft_p50_ms", "ms"),
    ("tpot_avg", "TPOT avg", "tpot_avg_ms", "ms"),
    ("tpot_p50", "TPOT p50", "tpot_p50_ms", "ms"),
    ("qps", "QPS", "request_tps", "requests/s"),
    ("qps_per_card", "单卡 QPS", "qps_per_card", "requests/s/card"),
)


def _round_values(record: Any, key: str) -> list[float]:
    if record is None:
        return []
    values = [row.get(key) for row in record.rounds if isinstance(row.get(key), (int, float))]
    return [float(value) for value in values]


def _record_value(record: Any, key: str) -> float | None:
    if record is None:
        return None
    value = record.median.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    values = _round_values(record, key)
    if values:
        return float(statistics.median(values))
    if key == "request_tps":
        completed = record.median.get("completed")
        duration = record.median.get("duration_s")
        if isinstance(completed, (int, float)) and isinstance(duration, (int, float)) and duration > 0:
            return float(completed / duration)
    return None


def build_visualization_data(state: SessionState, events: list[dict[str, Any]], summary: dict[str, Any]) -> dict[str, Any]:
    """Convert the state and event log into a small, JSON-safe view model."""
    metric = _metric(state, summary)
    baseline = state.baseline_record.primary(metric) if state.baseline_record else None
    attempts: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    if baseline is not None:
        points.append({"label": "baseline", "value": baseline, "status": "BASELINE", "name": "stock baseline"})
    for attempt in state.attempts:
        candidate = attempt.candidate
        value = candidate.primary(metric) if candidate else None
        item = {
            "id": attempt.id,
            "name": attempt.name,
            "intent": attempt.intent_type,
            "lever": attempt.lever,
            "phase": attempt.phase,
            "cycle": attempt.cycle,
            "status": attempt.status,
            "gain_pct": attempt.gain_pct,
            "reason": attempt.reason,
            "rule": attempt.rule,
            "value": value,
            "metrics": {key: _record_value(candidate, field) for key, _label, field, _unit in SERIES_SPECS},
            "unix": attempt.unix,
            "logs": candidate.logs if candidate else None,
        }
        attempts.append(item)
        if value is not None and attempt.status in ("KEEP", "STACK", "REVERT"):
            points.append({"label": attempt.id, "value": value, "status": attempt.status, "name": attempt.name})
    series: dict[str, Any] = {}
    records = [("baseline", "stock baseline", "BASELINE", state.baseline_record)]
    records.extend(
        (attempt.id, attempt.name, attempt.status, attempt.candidate)
        for attempt in state.attempts
        if attempt.candidate is not None and attempt.status in ("KEEP", "STACK", "REVERT")
    )
    for key, label, field, unit in SERIES_SPECS:
        series_points = []
        for record_label, name, status, record in records:
            value = _record_value(record, field)
            if value is None:
                continue
            series_points.append({
                "label": record_label,
                "name": name,
                "status": status,
                "value": value,
                "rounds": _round_values(record, field),
            })
        series[key] = {"label": label, "unit": unit, "field": field, "points": series_points}
    phase_colors = {
        "PRELUDE": "#64748b",
        "ENABLEMENT": "#f59e0b",
        "FRAMEWORK": "#38bdf8",
        "KERNEL": "#a78bfa",
        "SWEEP": "#34d399",
        "CYCLE_END": "#fbbf24",
        "CLOSE": "#94a3b8",
    }
    phases = []
    for item in state.phase_history:
        started = float(item.get("started") or state.created_unix)
        ended = item.get("ended")
        ended_value = float(ended) if ended is not None else float(item.get("started") or started)
        phases.append({
            "phase": item.get("phase"),
            "cycle": item.get("cycle"),
            "reason": item.get("reason"),
            "duration_s": max(0.0, float(item.get("duration_s", ended_value - started))),
            "color": phase_colors.get(str(item.get("phase")), "#94a3b8"),
        })
    kernels = [
        {"name": row.get("name"), "pct": row.get("pct"), "priority": row.get("priority")}
        for row in (state.profile or {}).get("top_kernels", [])
    ]
    status_counts: dict[str, int] = {}
    for attempt in attempts:
        status_counts[attempt["status"]] = status_counts.get(attempt["status"], 0) + 1
    compact_events = []
    for event in events[-300:]:
        compact_events.append({
            "seq": event.get("seq"),
            "event": event.get("event"),
            "phase": event.get("phase"),
            "name": event.get("name") or event.get("label"),
            "attempt": event.get("attempt"),
            "status": event.get("status"),
            "gain_pct": event.get("gain_pct"),
            "reason": event.get("reason") or event.get("error"),
        })
    return {
        "session_id": state.session_id,
        "model": summary.get("model") or state.identity.get("model"),
        "hardware": summary.get("hardware") or state.identity.get("hardware"),
        "framework_version": summary.get("framework_version") or state.identity.get("framework_version"),
        "precision": summary.get("precision") or state.identity.get("precision"),
        "metric": metric,
        "baseline": summary.get("baseline", baseline),
        "final": summary.get("final", state.current_metric),
        "total_gain_pct": summary.get("total_gain_pct"),
        "stop_reason": summary.get("stop_reason") or state.stop_reason,
        "cycles": summary.get("cycles", len(state.cycles)),
        "attempt_count": summary.get("attempts", len(attempts)),
        "kept_steps": summary.get("kept_steps", sum(1 for step in state.stack if step.verdict == "KEEP")),
        "elapsed_min": summary.get("elapsed_min", round(state.elapsed_charged_sec / 60, 1)),
        "points": points,
        "series": series,
        "attempts": attempts,
        "phases": phases,
        "stack": [
            {
                "name": step.name,
                "lever": step.lever,
                "verdict": step.verdict,
                "gain_pct": step.gain_pct,
                "change": {k: v for k, v in step.change.items() if k in ("worktree", "remote_worktree", "backend", "kernel")},
            }
            for step in state.stack
        ],
        "kernels": kernels,
        "status_counts": status_counts,
        "events": compact_events,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def _safe_json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def render_html(data: dict[str, Any], *, png_base64: str | None = None) -> str:
    """Render a standalone HTML document; all dynamic values stay JSON/text, never raw HTML."""
    title = f"RSI Ascend · {data.get('session_id', 'session')}"
    template = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{color-scheme:dark;--bg:#0b1220;--panel:#111b2e;--line:#26344b;--text:#e5edf8;--muted:#94a3b8;--accent:#67e8f9;--keep:#34d399;--stack:#fbbf24;--revert:#fb7185;--denied:#f59e0b;--info:#94a3b8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}main{max-width:1440px;margin:auto;padding:28px}h1{font-size:26px;margin:0 0 6px}h2{font-size:18px;margin:0 0 14px}h3{font-size:15px;margin:0 0 10px}.muted{color:var(--muted)}.sub{margin-bottom:22px;color:var(--muted)}.grid{display:grid;grid-template-columns:repeat(12,1fr);gap:16px}.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px;min-width:0}.span12{grid-column:span 12}.span8{grid-column:span 8}.span6{grid-column:span 6}.span4{grid-column:span 4}.span3{grid-column:span 3}.kpi{font-size:26px;font-weight:700;margin-top:4px}.kpi-label{color:var(--muted);font-size:12px}.positive{color:var(--keep)}.negative{color:var(--revert)}svg{max-width:100%;height:auto;display:block}.chart-wrap{overflow:auto}.attempt-tools{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px}input,select{background:#0b1526;border:1px solid var(--line);color:var(--text);border-radius:8px;padding:8px 10px}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:9px 8px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted);font-size:12px;font-weight:600}td.reason{max-width:420px;color:var(--muted)}.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;background:#26344b}.badge.KEEP{color:var(--keep)}.badge.STACK{color:var(--stack)}.badge.REVERT{color:var(--revert)}.badge.DENIED{color:var(--denied)}.badge.INFO{color:var(--info)}.badge.ERROR{color:var(--revert)}.timeline{display:flex;gap:4px;min-height:54px;align-items:stretch}.phase{min-width:44px;border-radius:8px;padding:8px;color:#07111f;font-size:11px;overflow:hidden}.phase strong{display:block;font-size:11px}.phase small{opacity:.8}.legend{display:flex;gap:12px;flex-wrap:wrap;color:var(--muted);font-size:12px}.dot{width:9px;height:9px;border-radius:50%;display:inline-block;margin-right:4px}.bar-row{display:grid;grid-template-columns:minmax(160px,1fr) 60px 2fr;gap:10px;align-items:center;margin:9px 0}.bar-track{height:10px;background:#0b1526;border-radius:99px;overflow:hidden}.bar-fill{height:100%;background:linear-gradient(90deg,#38bdf8,#a78bfa);border-radius:99px}.event{display:grid;grid-template-columns:44px 150px 1fr;gap:10px;padding:8px 0;border-bottom:1px solid var(--line)}.event .name{color:var(--muted)}.empty{color:var(--muted);padding:20px 0}.footer{margin-top:18px;color:var(--muted);font-size:12px}@media(max-width:980px){.span8,.span6,.span4,.span3{grid-column:span 12}main{padding:16px}.event{grid-template-columns:40px 110px 1fr}th:nth-child(7),td.reason{display:none}}
</style>
</head>
<body><main>
<header><h1>RSI Ascend 调优过程</h1><div class="sub" id="session-meta"></div></header>
<section class="grid" id="kpis"></section>
__PNG_SECTION__
<section class="grid" style="margin-top:16px">
  <div class="card span8"><h2>主指标变化</h2><div class="legend" id="chart-legend"></div><div class="chart-wrap" id="metric-chart"></div></div>
  <div class="card span6"><h2>TTFT avg</h2><div class="muted" id="series-ttft_avg-meta"></div><div class="chart-wrap" id="series-ttft_avg"></div></div>
  <div class="card span6"><h2>TTFT p50</h2><div class="muted" id="series-ttft_p50-meta"></div><div class="chart-wrap" id="series-ttft_p50"></div></div>
  <div class="card span6"><h2>TPOT avg</h2><div class="muted" id="series-tpot_avg-meta"></div><div class="chart-wrap" id="series-tpot_avg"></div></div>
  <div class="card span6"><h2>TPOT p50</h2><div class="muted" id="series-tpot_p50-meta"></div><div class="chart-wrap" id="series-tpot_p50"></div></div>
  <div class="card span12"><h2>QPS（requests/s）</h2><div class="muted" id="series-qps-meta"></div><div class="chart-wrap" id="series-qps"></div></div>
  <div class="card span12" id="per-card-panel" hidden><h2>单卡 QPS（requests/s/card）</h2><div class="muted" id="series-qps_per_card-meta"></div><div class="chart-wrap" id="series-qps_per_card"></div></div>
  <div class="card span4"><h2>实验结果分布</h2><div id="status-chart"></div></div>
  <div class="card span12"><h2>阶段时间线</h2><div class="timeline" id="phase-timeline"></div><div class="legend" id="phase-legend" style="margin-top:10px"></div></div>
  <div class="card span12"><h2>实验明细</h2><div class="attempt-tools"><input id="attempt-search" placeholder="搜索实验 / 原因 / 类型"><select id="attempt-status"><option value="">全部状态</option></select></div><div style="overflow:auto"><table><thead><tr><th>编号</th><th>实验</th><th>类型</th><th>阶段</th><th>结果</th><th>收益</th><th>原因</th><th>日志</th></tr></thead><tbody id="attempts"></tbody></table></div></div>
  <div class="card span6"><h2>最终保留的优化堆栈</h2><div id="stack"></div></div>
  <div class="card span6"><h2>内核热点</h2><div id="kernels"></div></div>
  <div class="card span12"><h2>协调器事件</h2><div id="events"></div></div>
</section>
<div class="footer" id="footer"></div>
</main>
<script type="application/json" id="report-data">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('report-data').textContent);
const $=id=>document.getElementById(id);
const fmt=(v,d=2)=>v===null||v===undefined?'—':Number(v).toFixed(d);
const esc=v=>String(v??'');
const metricDigits=D.metric==='qps_per_card'?4:2;
const svgTags=new Set(['svg','line','text','polyline','circle','title']);
function el(tag,attrs={},text){const n=svgTags.has(tag)?document.createElementNS('http://www.w3.org/2000/svg',tag):document.createElement(tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n}
$('session-meta').textContent=`${D.session_id} · ${D.model} · ${D.hardware} · ${D.framework_version||'unknown'} · ${D.precision||''}`;
$('footer').textContent=`生成时间 ${D.generated_at} · 结束原因：${D.stop_reason||'—'} · 数据来自 state.json / events.jsonl`;
const kpi=[['基线',fmt(D.baseline,metricDigits)],['最终',fmt(D.final,metricDigits)],['总收益',D.total_gain_pct===null?'—':`${D.total_gain_pct>=0?'+':''}${fmt(D.total_gain_pct)}%`],['实验数',D.attempt_count],['保留变更',D.kept_steps],['周期',D.cycles],['耗时',`${D.elapsed_min} min`]];
for(const [label,value] of kpi){const card=el('div',{class:'card span3'});card.append(el('div',{class:'kpi-label'},label),el('div',{class:'kpi'+(label==='总收益'?(D.total_gain_pct>=0?' positive':' negative'):'')},String(value)));$('kpis').append(card)}
function metricChart(){const root=$('metric-chart');root.replaceChildren();const pts=D.points;if(!pts.length){root.append(el('div',{class:'empty'},'没有可用测量点'));return}const W=820,H=300,P=46;const values=pts.map(p=>p.value);let lo=Math.min(...values),hi=Math.max(...values);if(lo===hi){const step=metricDigits===4?Math.max(Math.abs(hi)*0.1,0.0001):1;lo=Math.max(0,lo-step);hi+=step}const x=i=>P+(W-2*P)*(pts.length===1?0.5:i/(pts.length-1));const y=v=>P+(H-2*P)*(hi-v)/(hi-lo);const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':'主指标变化'});
for(let i=0;i<=4;i++){const yy=P+(H-2*P)*i/4;svg.append(el('line',{x1:P,x2:W-P,y1:yy,y2:yy,stroke:'#26344b'}));svg.append(el('text',{x:6,y:yy+4,fill:'#94a3b8','font-size':11},fmt(hi-(hi-lo)*i/4,metricDigits===4?4:0)))}
svg.append(el('polyline',{points:pts.map((p,i)=>`${x(i)},${y(p.value)}`).join(' '),fill:'none',stroke:'#67e8f9','stroke-width':2.5}));
pts.forEach((p,i)=>{const c=el('circle',{cx:x(i),cy:y(p.value),r:6,fill:p.status==='REVERT'?'#fb7185':p.status==='STACK'?'#fbbf24':'#34d399',stroke:'#0b1220','stroke-width':2});c.append(el('title',{},`${p.label} · ${p.name}\n${fmt(p.value,metricDigits)} · ${p.status}`));svg.append(c);if(pts.length<=12||i%Math.ceil(pts.length/12)===0)svg.append(el('text',{x:x(i),y:H-10,fill:'#94a3b8','font-size':10,'text-anchor':'middle'},p.label))});root.append(svg);const legend=$('chart-legend');for(const [name,color] of [['KEEP','#34d399'],['STACK','#fbbf24'],['REVERT','#fb7185']]){const item=el('span',{},'');item.append(el('span',{class:'dot',style:`background:${color}`}),document.createTextNode(name));legend.append(item)}}metricChart();
function seriesChart(key){const spec=D.series[key],root=$(`series-${key}`),meta=$(`series-${key}-meta`);const pts=spec.points;root.replaceChildren();if(!pts.length){root.append(el('div',{class:'empty'},'未采集该指标'));meta.textContent='';return}const first=pts[0].value,last=pts[pts.length-1].value,digits=key==='qps_per_card'?4:2;meta.textContent=`${spec.unit} · 基线 ${fmt(first,digits)} → 最新 ${fmt(last,digits)}${first?`（${last>=first?'+':''}${fmt((last-first)/first*100)}%）`:''}`;
const W=640,H=260,P=58,values=pts.flatMap(p=>[p.value,...(p.rounds||[])]);let lo=Math.min(...values),hi=Math.max(...values);if(lo===hi){const step=digits===4?Math.max(Math.abs(hi)*0.1,0.0001):1;lo=Math.max(0,lo-step);hi+=step}const x=i=>P+(W-2*P)*(pts.length===1?0.5:i/(pts.length-1));const y=v=>P+(H-2*P)*(hi-v)/(hi-lo);const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':spec.label});for(let i=0;i<=4;i++){const yy=P+(H-2*P)*i/4;svg.append(el('line',{x1:P,x2:W-P,y1:yy,y2:yy,stroke:'#26344b'}));svg.append(el('text',{x:4,y:yy+4,fill:'#94a3b8','font-size':10},fmt(hi-(hi-lo)*i/4,digits===4?4:1)))}svg.append(el('polyline',{points:pts.map((p,i)=>`${x(i)},${y(p.value)}`).join(' '),fill:'none',stroke:'#67e8f9','stroke-width':2.5}));
pts.forEach((p,i)=>{(p.rounds||[]).forEach((v,j)=>{const jitter=(j-((p.rounds.length-1)/2))*5;const dot=el('circle',{cx:x(i)+jitter,cy:y(v),r:3,fill:'#94a3b8',opacity:.4});dot.append(el('title',{},`${p.label} 第${j+1}次测量：${fmt(v,digits)} ${spec.unit}`));svg.append(dot)});const c=el('circle',{cx:x(i),cy:y(p.value),r:5,fill:p.status==='REVERT'?'#fb7185':p.status==='STACK'?'#fbbf24':'#34d399',stroke:'#0b1220','stroke-width':2});c.append(el('title',{},`${p.label} · ${p.name}\n中位数 ${fmt(p.value,digits)} ${spec.unit}\n${p.status}`));svg.append(c);svg.append(el('text',{x:x(i),y:H-8,fill:'#94a3b8','font-size':9,'text-anchor':'middle'},p.label))});root.append(svg)}
const perCard=D.series.qps_per_card.points.length>0||D.metric==='qps_per_card';
$('per-card-panel').hidden=!perCard;
['ttft_avg','ttft_p50','tpot_avg','tpot_p50','qps',...(perCard?['qps_per_card']:[])].forEach(seriesChart);
function statusChart(){const root=$('status-chart');const entries=Object.entries(D.status_counts);if(!entries.length){root.append(el('div',{class:'empty'},'没有实验'));return}const colors={KEEP:'#34d399',STACK:'#fbbf24',REVERT:'#fb7185',DENIED:'#f59e0b',ERROR:'#fb7185',INFO:'#94a3b8'};for(const [status,count] of entries){const row=el('div',{class:'bar-row'});row.append(el('span',{},status),el('strong',{},String(count)));const track=el('div',{class:'bar-track'});track.append(el('div',{class:'bar-fill',style:`width:${count/Math.max(...entries.map(e=>e[1]))*100}%;background:${colors[status]||'#94a3b8'}`}));row.append(track);root.append(row)}}statusChart();
function phases(){const root=$('phase-timeline');if(!D.phases.length){root.append(el('div',{class:'empty'},'没有阶段记录'));return}const total=D.phases.reduce((a,p)=>a+p.duration_s,0)||1;D.phases.forEach(p=>{const width=Math.max(5,p.duration_s/total*100);const node=el('div',{class:'phase',style:`background:${p.color};flex:${width} 1 0`,title:`${p.phase} · ${fmt(p.duration_s,2)}s\n${p.reason||''}`});node.append(el('strong',{},p.phase),el('small',{},`${fmt(p.duration_s,2)}s`));root.append(node)});const legend=$('phase-legend');D.phases.forEach(p=>{const item=el('span',{},'');item.append(el('span',{class:'dot',style:`background:${p.color}`}),document.createTextNode(`${p.phase} (C${p.cycle})`));legend.append(item)})}phases();
function logCell(a){if(!a.logs)return '—';return `${a.logs.collected||0} 采集 / ${a.logs.failed||0} 失败`}
function attemptRows(){const query=$('attempt-search').value.toLowerCase(),status=$('attempt-status').value;const body=$('attempts');body.replaceChildren();const rows=D.attempts.filter(a=>(!status||a.status===status)&&(!query||`${a.id} ${a.name} ${a.reason} ${a.lever} ${a.intent}`.toLowerCase().includes(query)));for(const a of rows){const tr=document.createElement('tr');const values=[a.id,a.name,a.lever||a.intent,a.phase];values.forEach(v=>tr.append(el('td',{},esc(v))));const badge=el('span',{class:`badge ${a.status}`},a.status);const td=document.createElement('td');td.append(badge);tr.append(td);tr.append(el('td',{class:a.gain_pct>=0?'positive':'negative'},a.gain_pct===null?'—':`${a.gain_pct>=0?'+':''}${fmt(a.gain_pct)}%`));tr.append(el('td',{class:'reason',title:a.reason||''},a.reason||'—'));tr.append(el('td',{},logCell(a)));body.append(tr)}if(!rows.length)body.append(el('tr',{},''));}
const statuses=[...new Set(D.attempts.map(a=>a.status))];statuses.forEach(s=>$('attempt-status').append(el('option',{value:s},s)));$('attempt-search').addEventListener('input',attemptRows);$('attempt-status').addEventListener('change',attemptRows);attemptRows();
function stack(){const root=$('stack');if(!D.stack.length){root.append(el('div',{class:'empty'},'没有保留变更'));return}const table=el('table');table.append(el('tr',{},''));const header=el('tr');['变更','类型','判定','收益'].forEach(v=>header.append(el('th',{},v)));table.append(header);D.stack.forEach(s=>{const row=el('tr');[s.name,s.lever,s.verdict,`${s.gain_pct>=0?'+':''}${fmt(s.gain_pct)}%`].forEach(v=>row.append(el('td',{},String(v))));table.append(row)});root.append(table)}stack();
function kernels(){const root=$('kernels');if(!D.kernels.length){root.append(el('div',{class:'empty'},'没有 profiling 热点'));return}D.kernels.forEach(k=>{const row=el('div',{class:'bar-row'});row.append(el('span',{title:k.name},k.name),el('strong',{},`${fmt(k.pct,1)}%`));const track=el('div',{class:'bar-track'});track.append(el('div',{class:'bar-fill',style:`width:${Math.min(100,k.pct||0)}%`}));row.append(track);root.append(row)})}kernels();
function events(){const root=$('events');if(!D.events.length){root.append(el('div',{class:'empty'},'没有事件'));return}D.events.forEach(e=>{const row=el('div',{class:'event'});row.append(el('span',{class:'muted'},String(e.seq??'')),el('span',{},e.event||''),el('span',{class:'name'},e.reason||e.name||e.attempt||''));root.append(row)})}events();
</script></body></html>'''
    png_section = ""
    if png_base64:
        png_section = (
            '<section class="card" style="margin-top:16px"><h2>统计图总览</h2>'
            '<div class="muted" style="margin-bottom:12px">内嵌 PNG：TTFT、TPOT、总 QPS 及有记录时的单卡 QPS。</div>'
            f'<img src="data:image/png;base64,{png_base64}" alt="TTFT / TPOT / QPS 调优统计图" '
            'style="display:block;width:100%;height:auto;border-radius:10px">'
            '</section>'
        )
    return template.replace("__TITLE__", title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")).replace("__DATA__", _safe_json(data)).replace("__PNG_SECTION__", png_section)


def write_visualization(work_dir: Path | str, *, out: Path | str | None = None, png_path: Path | str | None = None) -> Path:
    """Read a session's saved state and event log and write ``tuning-report.html``."""
    work_dir = Path(work_dir).expanduser().resolve()
    state = load_state(work_dir / "state.json")
    summary_path = work_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    events_path = work_dir / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()] if events_path.is_file() else []
    data = build_visualization_data(state, events, summary)
    target = Path(out) if out else work_dir / "tuning-report.html"
    if not target.is_absolute():
        target = work_dir / target
    png_base64 = base64.b64encode(Path(png_path).read_bytes()).decode("ascii") if png_path else None
    write_text_atomic(target, render_html(data, png_base64=png_base64))
    return target
