import json
from pathlib import Path

import pytest

from rsi_ascend.roofline import analyze, read_report


def example():
    return json.loads((Path(__file__).resolve().parents[1] / "examples/roofline.synthetic.json").read_bytes())


def test_single_die_gemm_and_decimal_units():
    report = analyze(example())
    row, = report["samples"]
    assert report["ridge_ops_per_byte"] == 100
    assert row["ops"] == 33554432 and row["limiting_roof"] == "hbm"
    assert row["hbm_us"] == pytest.approx(1.081344)
    assert row["fraction_of_roof"] == pytest.approx(.540672)
    assert row["achieved_tops"] == pytest.approx(16.777216)


@pytest.mark.parametrize(("ops", "roof"), [(200_000_000, "compute"), (100_000_000, "balanced")])
def test_compute_roof_and_inconsistent_duration(ops, roof):
    doc = example()
    row = doc["samples"][0]
    del row["gemms"]
    row.update(ops=ops, hbm_bytes=1_000_000, duration_us=.25)
    result, = analyze(doc)["samples"]
    assert result["limiting_roof"] == roof and result["above_model_ceiling"]
    assert result["ceiling_tops"] == 100


@pytest.mark.parametrize("field,value", [("scope", "card"), ("dtype", "fp16"), ("hbm_bytes", 0),
                                         ("duration_us", float("nan"))])
def test_reject_mixed_scope_or_bad_units(field, value):
    doc = example()
    doc["samples"][0][field] = value
    with pytest.raises(ValueError):
        analyze(doc)


def test_replay_binds_samples_to_archive(tmp_path):
    doc = example()
    doc.update(kernel_sha256="k", workload_sha256="w")
    doc["hardware"]["soc"] = "Ascend910_9391"
    doc["samples"][0]["rank"] = "ep0"
    path = tmp_path / "input.json"
    path.write_text(json.dumps(doc))
    replay = {"business": {"kernel_sha256": "k", "fixture_sha256": "w"}, "per_rank": [{"rank": "ep0"}]}
    assert read_report(path, replay=replay)["status"] == "modeled"
    replay["per_rank"] = [{"rank": "ep1"}]
    with pytest.raises(ValueError, match="rank"):
        read_report(path, replay=replay)
