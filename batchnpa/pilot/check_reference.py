"""Cross-check saved rational enclosures against a separate projector-basis SDP."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import cvxpy as cp
import numpy as np

from .certificate import dual_feasible, strategy_lower
from .reference import reference_value


def check(path, solver, tolerance):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("comparison tolerance must be finite and nonnegative")
    checked = 0
    largest_miss = 0.0
    largest_estimate_difference = 0.0
    for line in path.read_text().splitlines():
        row = json.loads(line)
        value = reference_value(np.asarray(row["weights"]), solver)
        lo, hi = (Fraction(row[k]) for k in ("lower", "upper"))
        half = [[Fraction(v) / 2 for v in pair] for pair in row["weights"]]
        dual = tuple(map(Fraction, row["dual_diagonal"]))
        if hi != sum(dual) or not dual_feasible(half, dual):
            raise ValueError(f"invalid dual certificate at instance {row['index']}")
        if lo != strategy_lower(half, Fraction(row["alice_overlap"])):
            raise ValueError(f"invalid lower bound at instance {row['index']}")
        if lo > hi:
            raise ValueError(f"reversed interval at instance {row['index']}")
        largest_miss = max(largest_miss, float(lo) - value, value - float(hi))
        largest_estimate_difference = max(
            largest_estimate_difference, abs(row["estimate"] - value)
        )
        checked += 1
    if not checked:
        raise ValueError("expected at least one certificate record")
    return {
        "reference": solver,
        "cvxpy": cp.__version__,
        "instances": checked,
        "comparison_tolerance": tolerance,
        "max_distance_outside_interval": largest_miss,
        "max_abs_admm_reference_difference": largest_estimate_difference,
        "passed": largest_miss <= tolerance,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--solver", choices=["SCS", "MOSEK"], default="SCS")
    parser.add_argument("--tolerance", type=float, default=2e-6)
    args = parser.parse_args()
    result = check(args.records, args.solver, args.tolerance)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
