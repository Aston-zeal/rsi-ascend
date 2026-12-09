"""Single-die compute/HBM roofline. Decimal TOP/s and GB/s; a MAC counts as two ops."""
import hashlib
import json
import math
from pathlib import Path

from .util import write_json_atomic


def positive(row, key, *, integer=False):
    value = row.get(key)
    if (type(value) not in ((int,) if integer else (float, int))
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{key} must be a finite positive {'integer' if integer else 'number'}")
    return value


def label(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing {key}")
    return value


def analyze(doc):
    hw = doc["hardware"]
    for key in ("soc", "dtype", "source"):
        label(hw, key)
    if hw.get("scope") != "die" or hw.get("kind") not in ("specified", "calibrated", "synthetic"):
        raise ValueError("provide per-die specified, calibrated or synthetic hardware ceilings")
    peak = positive(hw, "peak_tops")
    bandwidth = positive(hw, "hbm_gbps")
    ridge = 1000 * peak / bandwidth
    rows = []
    ids = set()
    for sample in doc["samples"]:
        name = label(sample, "id")
        if name in ids or sample.get("dtype") != hw["dtype"] or sample.get("scope") != "die":
            raise ValueError("sample ids must be unique and scope and dtype must match hardware")
        ids.add(name)
        if sample.get("traffic_kind") not in ("measured", "modeled", "synthetic"):
            raise ValueError("declare the basis of the HBM byte count")
        label(sample, "source")
        if ("gemms" in sample) == ("ops" in sample):
            raise ValueError("provide either ops or a list of GEMM shapes")
        if "gemms" in sample:
            ops = sum(2 * positive(g, "m", integer=True) * positive(g, "n", integer=True)
                      * positive(g, "k", integer=True) for g in sample["gemms"])
            if not ops:
                raise ValueError("empty GEMM list")
        else:
            ops = positive(sample, "ops", integer=True)
        traffic = positive(sample, "hbm_bytes", integer=True)
        compute_us = ops / (peak * 1e6)
        memory_us = traffic / (bandwidth * 1000)
        floor = max(compute_us, memory_us)
        intensity = ops / traffic
        row = {"id": name, "source": sample["source"], "traffic_kind": sample["traffic_kind"],
               "ops": ops, "hbm_bytes": traffic, "ops_per_byte": intensity,
               "compute_us": compute_us, "hbm_us": memory_us, "roof_time_us": floor,
               "ceiling_tops": min(peak, bandwidth * intensity / 1000),
               "limiting_roof": "balanced" if math.isclose(compute_us, memory_us) else
               ("compute" if compute_us > memory_us else "hbm")}
        if "duration_us" in sample:
            duration = positive(sample, "duration_us")
            row.update(duration_us=duration, achieved_tops=ops / (duration * 1e6),
                       fraction_of_roof=floor / duration,
                       above_model_ceiling=duration < floor and not math.isclose(duration, floor))
        if "rank" in sample:
            row["rank"] = label(sample, "rank")
        rows.append(row)
    if not rows:
        raise ValueError("provide at least one operator sample")
    return {"status": "modeled", "hardware": hw, "ridge_ops_per_byte": ridge, "samples": rows}


def read_report(path, *, replay=None):
    raw = Path(path).read_bytes()
    doc = json.loads(raw)
    report = analyze(doc)
    report["input_sha256"] = hashlib.sha256(raw).hexdigest()
    if replay is not None:
        business = replay["business"]
        if (doc.get("kernel_sha256") != business["kernel_sha256"]
                or doc.get("workload_sha256") != business["fixture_sha256"]
                or report["hardware"]["soc"] != "Ascend910_9391"
                or report["hardware"]["dtype"] != "int8"):
            raise ValueError("roofline identities must match the archived W8A8 kernel, workload and SoC")
        ranks = {r["rank"] for r in replay["per_rank"]}
        if any(s.get("rank") not in ranks for s in report["samples"]):
            raise ValueError("each replay roofline sample needs its archived rank")
    return report


def command(args):
    try:
        report = read_report(args.input)
        write_json_atomic(args.out, report)
        if getattr(args, "html", None):
            from .performance_html import write_performance
            write_performance(args.html, roof=report, context=f"{report['hardware']['soc']} · 单 die 算子评估")
    except (KeyError, ValueError, TypeError, OSError) as exc:
        raise SystemExit(f"invalid roofline input: {exc}") from exc
