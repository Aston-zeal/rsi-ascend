"""Estimate a finite-workload SLO crossing from repeated completed-request measurements."""
import hashlib
import json
import math
from collections import defaultdict
from statistics import median

from .util import write_json_atomic


METRICS = ("ttft_p50_ms", "tpot_avg_ms")


def positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def analyze(points, *, cards, ttft, tpot):
    if type(cards) is not int or cards < 1:
        raise ValueError("physical_cards must be a positive integer")
    limits = dict(zip(METRICS, [positive(ttft, "TTFT limit"), positive(tpot, "TPOT limit")]))
    grouped = defaultdict(list)
    for point in points:
        rate = positive(point["offered_rps"], "offered RPS")
        if not point["rounds"]:
            raise ValueError("empty load point")
        grouped[rate].extend(point["rounds"])
    curve = []
    for rate, rounds in sorted(grouped.items()):
        qps, failures = [], []
        for row in rounds:
            n = row["completed"]
            if type(n) is not int or n <= 0:
                raise ValueError("positive completed request count required")
            qps.append(n / positive(row["duration_s"], "wall duration") / cards)
            failed = [m for m in METRICS if positive(row[m], m) >= limits[m]]
            success = row.get("success_rate")
            if type(success) not in (float, int) or not 0 <= success <= 1:
                raise ValueError("missing or invalid request success rate")
            if success < 1:
                failed.append("request_completion")
            failures.append(failed)
        verdict = "pass" if not any(failures) else "fail" if all(failures) else "mixed"
        curve.append({"offered_rps": rate, "rounds": len(rounds),
                      "status": verdict if len(rounds) >= 2 else "unreplicated",
                      "completed_qps_per_card": median(qps), "completed_qps_range": [min(qps), max(qps)],
                      "worst_round": {m: max(r[m] for r in rounds) for m in METRICS},
                      "failed_gates_by_round": failures})
    passes = [p for p in curve if p["status"] == "pass"]
    misses = [p for p in curve if p["status"] == "fail"]
    report = {"physical_cards": cards, "limits": limits, "curve": curve,
              "highest_verified_pass_qps_per_card": max((p["completed_qps_range"][0] for p in passes), default=None),
              "lowest_observed_fail_qps_per_card": min((p["completed_qps_range"][0] for p in misses), default=None),
              "estimated_capacity_qps_per_card": None, "next_offered_rps": None}
    uncertain = next((p for p in curve if p["status"] in ("mixed", "unreplicated")), None)
    if uncertain:
        report.update(status=uncertain["status"], next_offered_rps=uncertain["offered_rps"])
    elif passes and misses:
        low, high = passes[-1], misses[0]
        if low["offered_rps"] >= high["offered_rps"]:
            report.update(status="nonmonotonic")
            return report
        report.update(status="bracketed", offered_rps_bracket=[low["offered_rps"], high["offered_rps"]],
                      next_offered_rps=(low["offered_rps"] + high["offered_rps"]) / 2)
        if (high["completed_qps_per_card"] <= low["completed_qps_per_card"]
                or any(a["completed_qps_per_card"] > b["completed_qps_per_card"]
                       for a, b in zip(curve, curve[1:]))
                or any("request_completion" in f for f in high["failed_gates_by_round"])):
            return report
        crossings = {}
        for m in METRICS:
            a, b = low["worst_round"][m], high["worst_round"][m]
            if b >= limits[m]:
                crossings[m] = (limits[m] - a) / (b - a)
        if crossings:
            fraction = min(crossings.values())
            report["limiting_metrics"] = [m for m, f in crossings.items() if math.isclose(f, fraction)]
            report["estimated_capacity_qps_per_card"] = low["completed_qps_per_card"] + fraction * (
                high["completed_qps_per_card"] - low["completed_qps_per_card"])
    elif passes:
        report.update(status="only_pass", next_offered_rps=passes[-1]["offered_rps"] * 2)
    elif misses:
        report.update(status="only_fail", next_offered_rps=misses[0]["offered_rps"] / 2)
    else:
        report.update(status="no_data")
    return report


def archive_report(doc, control, cards, ttft, tpot):
    points = []
    ids = set()
    for r in doc["runs"]:
        if r["kernel"] != control:
            continue
        identity = (r["stage"], r["run"])
        if identity in ids:
            raise ValueError("duplicate benchmark round")
        ids.add(identity)
        n = r["completed"]
        if (n + r["failed"] != 100 or r["failed"] < 0 or r["total_input_tokens"] != 12000*n
                or r["total_output_tokens"] != 700*n or doc["images_per_request"] != 15):
            raise ValueError("archive round differs from the fixed 100-request multimodal fixture")
        measured = n / positive(r["duration_s"], "wall duration") / cards
        if not math.isclose(measured, r["completed_rps_per_physical_card"], abs_tol=1e-6):
            raise ValueError("physical-card count differs from archived completed throughput")
        points.append({"offered_rps": r["offered_rps"], "rounds": [{
            "completed": n, "duration_s": r["duration_s"], "success_rate": n / 100,
            "ttft_p50_ms": r["median_ttft_ms"], "tpot_avg_ms": r["mean_tpot_ms"]}]})
    if not points:
        raise ValueError("no benchmark rounds for the selected control")
    report = analyze(points, cards=cards, ttft=ttft, tpot=tpot)
    report["identity"] = {k: doc[k] for k in ("model", "topology", "max_concurrency", "request_file_sha256")}
    report["identity"]["kernel_sha256"] = doc["kernel_sha256"][control]
    return report


def command(args):
    try:
        raw = args.input.read_bytes()
        result = archive_report(json.loads(raw), args.control, args.cards, args.ttft_ms, args.tpot_ms)
        result["archive_sha256"] = hashlib.sha256(raw).hexdigest()
        write_json_atomic(args.out, result)
        if getattr(args, "html", None):
            from .performance_html import write_performance
            identity = result["identity"]
            write_performance(args.html, result, context=f"{identity['model']} · {identity['topology']} · {args.cards} 张物理卡")
    except (KeyError, TypeError, ValueError, OSError, ZeroDivisionError) as exc:
        raise SystemExit(f"invalid capacity evidence: {exc}") from exc
