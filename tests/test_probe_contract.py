import pytest
from types import SimpleNamespace

from rsi_ascend.loop import Coordinator, CoordinatorError
from rsi_ascend.probe_contract import KNOWN_GENERATOR, callsite_contract, digest, freeze_contract, verify_contract


def test_coverage_uses_all_arguments_and_call_counts():
    shape = "14,2560;64,2560,1280;64,640,2560;14,10;64,1280;64,2560;14,10;14"
    groups = [{"op": "CloudMoeFusion", "shape": s, "count": n, "median_us": 210}
              for s, n in [(shape, 12), (shape.replace("14,10", "14,8"), 3)]]
    result = {"business": {"kernel_sha256": "control", "fixture_sha256": "requests"}}
    ops = {"ranks": {"rank0/export": {"hot_groups": groups}}}
    contract = callsite_contract(result, ops, KNOWN_GENERATOR)
    assert contract["calls_with_covered_shape"] == 12 and contract["recorded_calls"] == 15
    assert contract["routing"]["production"] is None
    assert callsite_contract(result, ops, "unknown")["calls_with_covered_shape"] is None


def test_independently_pinned_contract_rejects_changed_probe_and_rewritten_manifest(tmp_path):
    (tmp_path / "probe.py").write_bytes(b"baseline")
    sha = freeze_contract(tmp_path, {}, ["probe.py"])
    verify_contract(tmp_path, sha)
    (tmp_path / "probe.py").write_bytes(b"changed")
    with pytest.raises(ValueError, match="probe.py"):
        verify_contract(tmp_path, sha)
    freeze_contract(tmp_path, {}, ["probe.py"])
    with pytest.raises(ValueError, match="contract digest"):
        verify_contract(tmp_path, sha)


def test_coordinator_checks_optional_routing_report(tmp_path):
    contract = {"sha256": freeze_contract(tmp_path, {}, [])}
    context = SimpleNamespace(probe_bundle=tmp_path, decode_decision={"callsite_contract": contract})
    Coordinator._verify_probe_bundle(context)
    report = tmp_path / "routing-comparison.json"
    report.write_text('{"data_kind":"synthetic"}')
    contract["routing_comparison"] = {"file": report.name, "sha256": digest(report)}
    Coordinator._verify_probe_bundle(context)
    report.write_text('{"data_kind":"measured"}')
    with pytest.raises(CoordinatorError, match="routing comparison"):
        Coordinator._verify_probe_bundle(context)
    report.unlink()
    with pytest.raises(CoordinatorError, match="routing-comparison.json"):
        Coordinator._verify_probe_bundle(context)
