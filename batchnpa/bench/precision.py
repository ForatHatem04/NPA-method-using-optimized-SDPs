"""Mixed precision in the interior-point solvers: FP32 until a relative gap, then FP64.

    python -m batchnpa.bench.precision
    python -m batchnpa.bench.precision --backend jax --out results/pasc27/precision/<gpu>.json

For every size and switching gap: certified throughput (solve time), iterations in each precision,
width of the proven interval, and the same with a census target (stop once the bound proves that
there is no advantage). ``proven`` is the fraction of target stops whose FP64 certificate meets the
target; it must be 1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=("native", "jax"), default="native")
    p.add_argument("--cases", default="1:12000,1+AB:8000,2:2400,1+AB+AAB+ABB:200,3:30")
    p.add_argument("--gaps", default="0,1e-2,1e-3,1e-4", help="0 = FP64 only")
    p.add_argument("--out", type=Path, default=Path("results/pasc27/precision/cpu_m4.json"))
    args = p.parse_args(argv)
    from ..builder import (I3322_SCENARIO as sc, build_moment_structure, correlator_marginal_batch,
                           deterministic_points, objective_matrices)
    from ..builder.objectives import cg_group_map
    from ..certify import certify_batch, certify_interval
    device = None
    if args.backend == "jax":
        import jax
        jax.config.update("jax_enable_x64", True)
        from ..solvers.ipm_jax import BatchedIPMJax
        device = jax.devices()[0].device_kind
        make = lambda ms, gap: BatchedIPMJax(ms, single_gap=gap)
    else:
        from ..solvers.ipm_native import NativeIPM
        make = lambda ms, gap: NativeIPM(ms, single_gap=gap)
    rows = []
    for case in args.cases.split(","):
        level, B = case.rsplit(":", 1)
        ms, B = build_moment_structure(sc, level), int(B)
        cg = correlator_marginal_batch(sc, B, 0.25)
        C, off = objective_matrices(ms, cg)
        v = cg @ deterministic_points(sc).T
        target = v.max(1) + 1e-4 * (v.max(1) - v.min(1))
        for gap in map(float, args.gaps.split(",")):
            s = make(ms, gap)
            s.solve(C, off)                                  # compile, warm up
            best = lambda **k: min((s.solve(C, off, **k) for _ in range(3)), key=lambda r: r.solve_time)
            r, q = best(), best(target=target)
            lo, up = certify_interval(ms, C, cg @ cg_group_map(ms), off, r.y, r.Y, s.G0, s.mu0)
            hit = q.meta["target_reached"]
            proven = certify_batch(ms, C, off, q.Y)["bound"][hit] <= target[hit]
            w = (up - lo) / (1 + np.abs(lo))
            rows.append({"level": level, "n": ms.n, "batch": B, "fp32_until_gap": gap,
                         "solves_per_s": B / r.solve_time, "iters": float(r.iters.mean()),
                         "iters_fp32": float(r.meta["iters_fp32"].mean()), "on_host": r.meta.get("on_host"),
                         "stage_s": r.meta.get("stage_s"), "width_median": float(np.median(w)),
                         "width_max": float(w.max()), "target_solves_per_s": B / q.solve_time,
                         "target_proven": float(proven.mean()) if hit.any() else None})
            print(rows[-1], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"backend": args.backend, "device": device, "rows": rows}, indent=1) + "\n")
    return rows


if __name__ == "__main__":
    main()
