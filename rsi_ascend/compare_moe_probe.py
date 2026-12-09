"""Compare A1/B1/B2/A2 outputs from the archived EP8 direct operator probe."""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import median


CASES = ((4, False), (8, False), (8, True), (14, False), (14, True), (16, False))


def compare(root):
    cases = CASES
    reference = {}
    reports = {}
    for leg in ("A1", "B1", "B2", "A2"):
        samples = {case: [] for case in cases}
        for rank in range(8):
            rows = json.loads((root / leg / f"rank-{rank}.json").read_text())
            if len(rows) != len(cases) or {(r["rows"], r["skew"]) for r in rows} != set(cases):
                raise ValueError(f"{leg} rank {rank} has missing or repeated cases")
            for row in rows:
                case = row["rows"], row["skew"]
                digests = row["active_output_digest"], row["counts_digest"]
                if not all(isinstance(d, str) and re.fullmatch("[0-9a-f]{64}", d) for d in digests):
                    raise ValueError(f"{leg} rank {rank} case {case} has invalid probe digests")
                if reference.setdefault((rank, case), digests) != digests:
                    raise ValueError(f"{leg} rank {rank} case {case} differs from control")
                times = row["times_us"]
                if len(times) != 9 or not all(math.isfinite(t) and t > 0 for t in times):
                    raise ValueError(f"incomplete device timings in {leg}, rank {rank}, case {case}")
                samples[case].append(median(times))
        reports[leg] = {str(case): max(values) for case, values in samples.items()}
    separated = all(max(reports[b][str(case)] for b in ("B1", "B2")) <
                    min(reports[a][str(case)] for a in ("A1", "A2")) for case in cases if case[0] == 14)
    return {"all_rank_digests_match": True, "max_rank_median_us": reports, "target_cases_separate": separated}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    verdict = compare(parser.parse_args().result_root)
    print(json.dumps(verdict, indent=2))
    raise SystemExit(0 if verdict["target_cases_separate"] else 1)
