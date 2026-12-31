"""Compare certified values with MOSEK on random instances, without a local licence.

    python -m batchnpa.bench.mosek_check --server http://solve.mosek.com:30080

MOSEK runs a public OptServer for demonstrations; the random SDPs are sent there and solved
remotely. This checks *values* (MOSEK's dual goes through our certificate, and must stay above our
proven lower bound). Timings from it mean nothing and are not reported. With a licence, leave out
--server and use bench.solvers for a timing comparison.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default=None)
    p.add_argument("--cases", default="1:20,1+AB:30,2:12")
    p.add_argument("--tol", type=float, default=1e-9)
    p.add_argument("--seed", type=int, default=77)
    p.add_argument("--out", type=Path, default=Path("results/pasc27/validation/mosek_check.json"))
    args = p.parse_args(argv)
    if args.server:
        os.environ["BATCHNPA_MOSEK_SERVER"] = args.server
    from . import solvers as S
    from ..builder import I3322_SCENARIO, i3322, objective_matrices, random_batch
    from ..builder.objectives import cg_group_map
    from ..certify import certify_batch, certify_interval
    from ..solvers.ipm_native import make_ipm
    rows = []
    for case in args.cases.split(","):
        level, B = case.rsplit(":", 1)
        S._B.clear()
        S._init("mosek", level, args.tol)
        ms = S._B["ms"]
        cg = np.concatenate([i3322()[None], random_batch(I3322_SCENARIO, int(B) - 1, seed_base=args.seed)])
        C, off = objective_matrices(ms, cg)
        w = cg @ cg_group_map(ms)
        up_m = certify_batch(ms, C, off, np.stack([S._mosek(ms, v) for v in w]))["bound"]
        s = make_ipm(ms, args.tol)
        r = s.solve(C, off)
        lo, up = certify_interval(ms, C, w, off, r.y, r.Y, s.G0, s.mu0)
        rel = 1 + np.abs(lo)
        rows.append({"level": level, "instances": int(B), "mosek_below_our_lower_bound": int((up_m < lo).sum()),
                     "mosek_excess_median": float(np.median((up_m - lo) / rel)),
                     "mosek_excess_max": float(((up_m - lo) / rel).max()),
                     "our_width_median": float(np.median((up - lo) / rel)), "our_width_max": float(((up - lo) / rel).max()),
                     "i3322_mosek": float(up_m[0]), "i3322_ours": [float(lo[0]), float(up[0])]})
        print(rows[-1], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"remote": bool(args.server), "tol": args.tol, "rows": rows}, indent=1) + "\n")
    return rows


if __name__ == "__main__":
    main()
