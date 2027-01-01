"""Re-solve each projector relaxation at a tight SCS tolerance and compare it with its certified bound."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import cvxpy as cp
import scs

from .hierarchy import solve_family


def check(path, tolerance, comparison_tolerance):
    if not tolerance > 0 or not comparison_tolerance >= 0:
        raise ValueError("tolerances must be positive and nonnegative")
    runs = json.loads(Path(path).read_text())["runs"]
    if not runs:
        raise ValueError("expected at least one record")
    rows = []
    for run in runs:
        bound = Fraction(run["upper_numerator"], run["upper_denominator"])
        fresh = solve_family(run["family"], run["level"], tolerance)
        slack = float(bound) - fresh["scs_estimate"]
        rows.append({"family": run["family"], "level": run["level"],
                     "certified_bound": float(bound), "solver": fresh["solver"],
                     "scs_estimate": fresh["scs_estimate"], "slack": slack})
    worst = min(row["slack"] for row in rows)
    return {"scs_version": scs.__version__, "cvxpy": cp.__version__,
            "scs_tolerance": tolerance, "comparison_tolerance": comparison_tolerance,
            "runs": rows, "smallest_slack": worst,
            "passed": worst >= -comparison_tolerance}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-12,
                        help="SCS tolerance of the fresh solve")
    parser.add_argument("--comparison-tolerance", type=float, default=1e-7,
                        help="allowed amount by which the SCS value may exceed the bound")
    args = parser.parse_args()
    result = check(args.records, args.tolerance, args.comparison_tolerance)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
