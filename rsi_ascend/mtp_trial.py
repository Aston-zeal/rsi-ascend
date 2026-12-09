"""Evidence for a one-variable Decode MTP depth comparison on the A3 PD launcher."""
import math

DEPTH_ENV = "RSI_PD_DECODE_MTP_TOKENS"


def verification(rounds, depth):
    """Pool counter deltas, checking the effective fixed depth in every timed round."""
    if not rounds or type(depth) is not int or not 1 <= depth <= 5:
        return None
    drafts = accepted = 0
    decode_roles = None
    for row in rounds:
        round_drafts = 0
        roles = set()
        for role, stage in (row.get("pd_stages") or {}).items():
            if not role.startswith("decode"):
                continue
            counts = stage.get("counters", {})
            values = [counts.get("spec_decode_num_" + key + "_total") for key in ("drafts", "draft_tokens", "accepted_tokens")]
            roles.add(role)
            if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
                return None
            n, proposed, used = values
            if proposed != n * depth or used > proposed:
                return None
            round_drafts += n
            accepted += used
        if decode_roles is not None and roles != decode_roles:
            return None
        decode_roles = roles
        if not round_drafts:
            return None
        drafts += round_drafts
    return {"depth": depth, "verifications": drafts, "tokens_per_verify": 1 + accepted / drafts,
            "accepted_fraction": accepted / (depth * drafts), "roles": sorted(decode_roles)}


def choose_depth(decision, record, stack, cfg):
    business = decision["business"]
    depth = business.get("draft_depth")
    if depth not in (1, 2, 3, 4, 5):
        return None, "archive lacks a supported control depth"
    depth = int(depth)
    if str(stack["env"].get(DEPTH_ENV, 3)) != str(depth):
        return None, "active Decode depth does not match the archived control"
    if not cfg.get("levers.speculative", True):
        return None, "speculative lever disabled"
    if record.get("slo_ok") is True:
        return None, "control already meets the configured performance target"
    if not {"gpqa", "mme"}.issubset(record.get("accuracy_details") or {}):
        return None, "depth comparison needs measured GPQA and MME controls"
    observed = verification(record.get("rounds"), depth)
    if not observed:
        return None, "missing or inconsistent control verification counters"
    expected_roles = {entry["name"] for entry in cfg.get("server.readiness", [])
                      if entry["name"].startswith("decode")}
    if expected_roles and set(observed["roles"]) != expected_roles:
        return None, (f"Decode counter coverage differs from target: expected {sorted(expected_roles)}, "
                      f"observed {observed['roles']}")
    trial = decision.get("mtp_trial", {}).get("depth") if decision.get("priority") == "mtp" else depth + 1
    if trial not in (1, 2, 3, 4, 5) or trial == depth:
        return None, "no eligible alternate depth on the PD launcher"
    if decision.get("priority") != "mtp":
        # Prefix acceptance is monotone by token position. With unchanged verify cost,
        # P(accepting the extra position) cannot exceed the current mean acceptance.
        fraction = observed["accepted_fraction"]
        optimistic_pct = 100 * fraction / (observed["tokens_per_verify"] + fraction)
        if optimistic_pct <= cfg.get("measurement.noise_pct", 3):
            return None, "even the fixed-cost optimistic token gain is inside measurement noise"
    return {**observed, "trial_depth": int(trial)}, "measured control supports a depth-only comparison"
