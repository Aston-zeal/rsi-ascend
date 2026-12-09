"""Synthetic EP8 routing example for the local comparison CLI. No NPU or serving process."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

from rsi_ascend.probe_contract import digest
from rsi_ascend.routing_evidence import compare_routing
from rsi_ascend.util import write_json_atomic


def generate(bundle, out):
    contract = json.loads((bundle / "callsite-contract.json").read_bytes())
    sha = digest(bundle / "callsite-contract.json")
    identity = {"contract_sha256": sha, "control_object_sha256": contract["control_object_sha256"],
                "data_kind": "synthetic"}
    probe = out / "control-probe"
    probe.mkdir(parents=True, exist_ok=False)
    rank_hashes = {}
    for rank in range(8):
        samples = []
        for m, skew in contract["probe_cases"]:
            offset = 20 if skew else 0
            counts = [0] * 64
            counts[offset:offset + 10] = [m - (2 if skew else 0)] * 10
            samples.append({"rows": m, "skew": skew, "tokens_per_local_expert": counts,
                            "counts_digest": hashlib.sha256(struct.pack("<64i", *counts)).hexdigest()})
        path = probe / f"rank-{rank}.json"
        write_json_atomic(path, samples)
        rank_hashes[str(rank)] = digest(path)
    write_json_atomic(probe / "provenance.json", {**identity, "leg": "A1", "probe_rank_sha256": rank_hashes})
    calls = []
    shape = next(r["input_shapes"] for r in contract["production"] if r["input_shapes"].startswith("14,"))
    for name, offset in [("same-counts", 0), ("different-experts", 10)]:
        vector = [0] * 64
        vector[offset:offset + 10] = [14] * 10
        calls.append({"id": name, "input_shapes": shape,
                      "tokens_per_local_expert": {str(r): vector for r in range(8)}})
    capture = out / "synthetic-calls.json"
    write_json_atomic(capture, {**identity, "workload_sha256": contract["workload_sha256"], "calls": calls})
    report = compare_routing(bundle, sha, capture, probe)
    write_json_atomic(out / "routing-comparison.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = generate(args.bundle, args.out)
    print(f"Synthetic exact matches: {result['calls_with_exact_count_match']}/{result['sampled_calls']}")
