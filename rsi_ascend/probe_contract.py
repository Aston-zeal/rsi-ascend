"""Record which dimensions of an archived CloudMoeFusion call the standalone probe covers."""
import hashlib
import json
from pathlib import Path

from .compare_moe_probe import CASES
from .util import write_json_atomic


# The dimensions and routing formula below describe this exact archived generator.
KNOWN_GENERATOR = "fddff30d8b85e84be0b127d4e6b085ea9095799ab059d79dc766f7b13ef97d85"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def callsite_contract(result, operators, generator_sha):
    known = generator_sha == KNOWN_GENERATOR
    shapes = {
        f"{m},2560;64,2560,1280;64,640,2560;{m},10;64,1280;64,2560;{m},10;{m}"
        for m, _ in CASES
    } if known else set()
    samples = []
    for export, rank in sorted(operators["ranks"].items()):
        for op in rank["hot_groups"]:
            if op["op"] == "CloudMoeFusion":
                samples.append({"rank": export.split("/")[0], "input_shapes": op["shape"].strip('"'),
                                "calls": op["count"], "median_device_us": op["median_us"],
                                "shape_in_probe": op["shape"].strip('"') in shapes if known else None})
    matched = sum(s["calls"] for s in samples if s["shape_in_probe"]) if known else None
    return {"operator": "CloudMoeFusion", "archive_generator_sha256": generator_sha,
            "control_object_sha256": result["business"]["kernel_sha256"],
            "workload_sha256": result["business"]["fixture_sha256"],
            "production": samples, "recorded_calls": sum(s["calls"] for s in samples),
            "calls_with_covered_shape": matched, "probe_cases": list(CASES),
            "routing": {"production": None, "probe": "generated top-k routing, uniform and biased scores with two masked rows" if known else None},
            "runtime_tensor_strides": {"production": None},
            "latency_comparison": {"production_unit": "median device task duration per rank and shape (us)",
                                   "matched_control_probe_timings_us": None},
            "evidence_needed": ["per-rank per-expert routed token counts and active masks from the service",
                                "runtime tensor strides at the service call",
                                "paired control probe timings at the service shape, rank mapping and routing distribution"]}


def freeze_contract(bundle, contract, files):
    contract["frozen_files"] = {name: digest(bundle / name) for name in sorted(files)}
    path = bundle / "callsite-contract.json"
    write_json_atomic(path, contract)
    return digest(path)


def verify_contract(bundle, expected):
    path = bundle / "callsite-contract.json"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("call-site contract digest mismatch")
    for name, sha in json.loads(data)["frozen_files"].items():
        file = (bundle / name).resolve()
        if not file.is_relative_to(bundle.resolve()) or not file.is_file() or digest(file) != sha:
            raise ValueError(f"frozen probe input differs: {name}")


def verify_command(args):
    try:
        verify_contract(Path(args.bundle), args.sha256)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print("Verified frozen probe inputs.")
