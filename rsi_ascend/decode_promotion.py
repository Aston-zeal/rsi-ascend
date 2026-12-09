"""Qualify a retained decode stack for reuse using independent serving launches."""
import math
from dataclasses import asdict
from statistics import mean

from .state import MeasurementRecord
from .intents import Intent
from .mtp_trial import verification
from .util import fingerprint


def valid_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def leg_problem(record, cfg, expected, baseline):
    if record.error or record.stack_fingerprint != expected["stack_fingerprint"]:
        return record.error or "loaded a different stack"
    if (not all(expected["runtime_digests"].get(k) for k in ("workload", "operator"))
            or record.runtime_digests != expected["runtime_digests"]):
        return "runtime workload or binary identity changed"
    floor = cfg.get("objective.min_round_qps_per_card", 0.2)
    limit = cfg.get("slo.ttft_p50_ms", 550)
    if not record.rounds:
        return "missing benchmark rounds"
    for row in record.rounds:
        qps, ttft, tpot = (row.get(k) for k in ("qps_per_card", "ttft_p50_ms", "tpot_avg_ms"))
        if (row.get("success_rate") != 1 or not all(valid_number(v) for v in (qps, ttft, tpot))
                or floor is None or limit is None or qps < floor or not 0 < ttft < limit or tpot <= 0):
            return "round failed completion, QPS, TTFT or TPOT gate"
    value = record.primary("tpot_avg_ms")
    if not valid_number(value) or value <= 0:
        return "missing aggregate TPOT"
    if "depth" in expected:
        observed = verification(record.rounds, expected["depth"])
        if not observed or observed["roles"] != expected["roles"]:
            return "effective MTP depth or participating decode roles changed"
    for suite in ("gpqa", "mme"):
        value = (record.accuracy_details or {}).get(suite)
        ref = (baseline or {}).get(suite)
        if not valid_number(value) or not valid_number(ref) or value < ref:
            return f"{suite} missing or below baseline"
    return None


def qualify(coordinator, control, candidate, expected, baseline):
    state = coordinator.state
    key = fingerprint([state.session_id, control, candidate, expected, baseline,
                       state.memory.get("target_contract"), [s.fingerprint for s in state.stack]])
    journal = state.memory.get("decode_promotion")
    if journal is None or journal["identity"] != key:
        journal = {"identity": key, "legs": [], "status": "pending"}
        state.memory["decode_promotion"] = journal
        coordinator._save()
    for index, leg in enumerate("ABBA"):
        if journal["status"] != "pending":
            break
        if index < len(journal["legs"]):
            continue
        cost = coordinator.budget.expected_cost_s(Intent("rebaseline"))
        if coordinator.budget.remaining_session_s() < cost * (4 - index):
            journal.update(status="unconfirmed", reason="remaining session budget cannot cover the paired launches")
            coordinator._save()
            break
        label = f"promotion-{key[:12]}-{index + 1}-{leg}"
        record = coordinator.measurer.measure(control if leg == "A" else candidate, label,
                                              needs_accuracy=True, out_dir=coordinator._out_dir(label), resume_key=key)
        coordinator._update_round_cost(record)
        problem = leg_problem(record, coordinator.cfg, expected[leg], baseline)
        journal["legs"].append(asdict(record))
        if problem:
            journal.update(status="unconfirmed", reason=f"{label}: {problem}")
        coordinator._save()
    if journal["status"] == "pending":
        a1, b1, b2, a2 = [MeasurementRecord(**r) for r in journal["legs"]]
        for a, b in ((a1, b1), (a2, b2)):
            if (b.primary("tpot_avg_ms") >= a.primary("tpot_avg_ms")
                    or any(b.accuracy_details[s] < a.accuracy_details[s] for s in ("gpqa", "mme"))):
                journal.update(status="unconfirmed", reason="paired TPOT gain or accuracy did not repeat")
                break
        else:
            journal.update(status="promoted", metric=mean(r.primary("tpot_avg_ms") for r in (b1, b2)))
        coordinator._save()
    return journal
