"""Compare sampled EP8 expert-token counts with the archived control probe, one call at a time."""
import hashlib
import json
import re
import struct
from pathlib import Path

from .probe_contract import verify_contract
from .util import write_json_atomic

RANKS = range(8)


def counts(values):
    if not isinstance(values, list) or len(values) != 64 or any(
        type(v) is not int or not 0 <= v <= 2**31 - 1 for v in values
    ):
        raise ValueError("expected 64 nonnegative int32 counts in local expert order")
    return values


def read_json(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def compare_routing(bundle, expected, capture_path, probe_dir):
    verify_contract(bundle, expected)
    contract, actual = read_json(bundle / "callsite-contract.json")
    if actual != expected or contract.get("calls_with_covered_shape") is None:
        raise ValueError("comparison requires the pinned contract of a recognized EP8 generator")
    capture, capture_hash = read_json(capture_path)
    provenance, provenance_hash = read_json(probe_dir / "provenance.json")
    for item in (capture, provenance):
        if item.get("contract_sha256") != expected or item.get("control_object_sha256") != contract["control_object_sha256"]:
            raise ValueError("routing input is for a different contract or operator")
    if capture.get("workload_sha256") != contract["workload_sha256"]:
        raise ValueError("production workload digest mismatch")
    if provenance.get("leg") not in ("A1", "A2"):
        raise ValueError("expected measurements from a control probe leg")

    shapes = {r: set() for r in RANKS}
    for row in contract["production"]:
        label = re.search(r"(?:^|_)ep([0-7])(?:_|$)", row["rank"])
        if not label:
            raise ValueError("production rank lacks an EP8 index")
        if row["shape_in_probe"]:
            shapes[int(label[1])].add(row["input_shapes"])

    cases = [tuple(c) for c in contract["probe_cases"]]
    probes = {case: [] for case in cases}
    hashes = {}
    for rank in RANKS:
        records, hashes[str(rank)] = read_json(probe_dir / f"rank-{rank}.json")
        if hashes[str(rank)] != provenance["probe_rank_sha256"].get(str(rank)):
            raise ValueError(f"control probe file digest mismatch on EP rank {rank}")
        if len(records) != len(cases) or {(r["rows"], r["skew"]) for r in records} != set(cases):
            raise ValueError(f"incomplete probe cases on EP rank {rank}")
        for row in records:
            vector = counts(row.get("tokens_per_local_expert"))
            if hashlib.sha256(struct.pack("<64i", *vector)).hexdigest() != row["counts_digest"]:
                raise ValueError(f"expert vector disagrees with probe digest on EP rank {rank}")
            probes[row["rows"], row["skew"]].append(vector)
    for (rows, skew), vectors in probes.items():
        if sum(map(sum, vectors)) != (rows - (2 if skew else 0)) * len(RANKS) * 10:
            raise ValueError("probe totals disagree with the generated top-k routing and mask")

    results = []
    ids = set()
    for call in capture["calls"]:
        call_id = call["id"]
        if not isinstance(call_id, str) or not call_id or call_id in ids:
            raise ValueError("each synchronized production call needs a unique id")
        ids.add(call_id)
        shape = call["input_shapes"]
        if not all(shape in allowed for allowed in shapes.values()):
            raise ValueError(f"shape outside archived probe coverage in {call_id}")
        rows = int(shape.split(",", 1)[0])
        by_rank = call["tokens_per_local_expert"]
        if set(by_rank) != {str(rank) for rank in RANKS}:
            raise ValueError(f"incomplete EP8 group in {call_id}")
        observed = [counts(by_rank[str(rank)]) for rank in RANKS]
        total = sum(map(sum, observed))
        if total % 10 or total > rows * len(RANKS) * 10:
            raise ValueError(f"production counts inconsistent with 8 ranks and top-k 10 in {call_id}")
        comparisons = []
        for (m, skew), reference in probes.items():
            if m != rows:
                continue
            reference_total = sum(map(sum, reference))
            by_ep = []
            for rank, (a, b) in enumerate(zip(observed, reference)):
                by_ep.append({"ep": rank, "production_tokens": sum(a), "probe_tokens": sum(b),
                              "production_nonempty": sum(x > 0 for x in a), "probe_nonempty": sum(x > 0 for x in b),
                              "absolute_count_difference": sum(abs(x-y) for x,y in zip(a,b))})
            delta = sum(r["absolute_count_difference"] for r in by_ep)
            comparisons.append({"skew": skew, "relative_count_distance": delta / (total + reference_total),
                                "exact_counts": delta == 0, "per_ep": by_ep})
        results.append({"id": call_id, "input_shapes": shape, "comparisons": comparisons})
    if not results:
        raise ValueError("no sampled production calls")
    kinds = {capture.get("data_kind"), provenance.get("data_kind")}
    kind = "synthetic" if "synthetic" in kinds else "measured" if kinds == {"measured"} else "unspecified"
    return {"data_kind": kind, "contract_sha256": expected,
            "production_capture_sha256": capture_hash, "probe_provenance_sha256": provenance_hash,
            "probe_rank_sha256": hashes, "sampled_calls": len(results),
            "calls_with_exact_count_match": sum(any(c["exact_counts"] for c in r["comparisons"]) for r in results),
            "calls": results}


def compare_command(args):
    try:
        report = compare_routing(Path(args.bundle), args.sha256, Path(args.production), Path(args.control_probe))
        write_json_atomic(args.out, report)
    except (KeyError, ValueError, OSError, TypeError) as exc:
        raise SystemExit(f"routing comparison failed: {exc}") from exc
    print(f"Exact expert counts for {report['calls_with_exact_count_match']}/{report['sampled_calls']} sampled calls.")
