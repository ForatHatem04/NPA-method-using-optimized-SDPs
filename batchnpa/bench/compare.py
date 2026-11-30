"""Check certified bounds against a reference solver on the same instances.

    MOSEKLM_LICENSE_FILE=/path/to/mosek.lic \
        python -m batchnpa.bench.compare --batch 50 --solver MOSEK

For every (scenario, level) it solves a random batch with batched ADMM,
certifies it, solves each instance with the reference solver, and reports:
  * violations: instances whose certified bound is below the reference value
    by more than the reference tolerance (must be 0);
  * the excess bound - reference (how tight the certificate is);
  * times, with the reference solver's thread count stated.
"""
from __future__ import annotations

import argparse
import dataclasses
import json

import numpy as np

from ..builder import (CGLMP3_SCENARIO, CHSH_SCENARIO, I3322_SCENARIO, build_moment_structure,
                       objective_matrices, random_batch)
from ..certify import certify_batch
from .runlog import append_run
from ..solvers import ADMMSettings, reference

CASES = [
    ("chsh", CHSH_SCENARIO, "1"), ("chsh", CHSH_SCENARIO, "1+AB"), ("chsh", CHSH_SCENARIO, "2"),
    ("i3322", I3322_SCENARIO, "1"), ("i3322", I3322_SCENARIO, "1+AB"), ("i3322", I3322_SCENARIO, "2"),
    ("cglmp3", CGLMP3_SCENARIO, "1"), ("cglmp3", CGLMP3_SCENARIO, "1+AB"),
    ("cglmp3", CGLMP3_SCENARIO, "2"),
]


def ref_kwargs(solver: str, threads: int, tol: float) -> dict:
    if solver == "MOSEK":
        return {"mosek_params": {"MSK_IPAR_NUM_THREADS": threads,
                                 "MSK_DPAR_INTPNT_CO_TOL_REL_GAP": tol,
                                 "MSK_DPAR_INTPNT_CO_TOL_PFEAS": tol,
                                 "MSK_DPAR_INTPNT_CO_TOL_DFEAS": tol}}
    if solver == "CLARABEL":
        return {"tol_gap_rel": tol, "tol_feas": tol, "max_threads": threads}
    return {"eps": tol}


def compare_case(name, sc, level, batch, seed, solver, threads, ref_tol, settings, backend, dtype):
    ms = build_moment_structure(sc, level)
    C, off = objective_matrices(ms, random_batch(sc, batch, seed_base=seed))
    if backend == "jax":
        import jax.numpy as jnp
        from ..solvers.admm_jax import BatchedADMM
        res = BatchedADMM(ms, settings, dtype=getattr(jnp, dtype)).solve(C, off)
    else:
        from ..solvers import admm_numpy
        res = admm_numpy.solve(ms, C, off, settings, dtype=getattr(np, dtype))
    cert = certify_batch(ms, C, off, res.dual_matrix)
    ref, ref_t = reference.solve_batch(ms, C, off, solver, **ref_kwargs(solver, threads, ref_tol))
    # Reference tolerance is relative; allow it on the scale of the value.
    allowed = ref_tol * np.maximum(1.0, np.abs(ref)) * 10
    excess = cert["bound"] - ref
    return {
        "case": name, "level": ms.level, "n": ms.n, "batch": batch,
        "violations": int(np.sum(excess < -allowed)),
        "min_excess": float(excess.min()),
        "median_excess": float(np.median(excess)),
        "max_excess": float(excess.max()),
        "admm_converged": float(res.converged.mean()),
        "admm_iters_median": float(np.median(res.iters)),
        "admm_solve_s": res.solve_time,
        "ref_solver": solver, "ref_threads": threads,
        "ref_total_s": float(ref_t.sum()),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--solver", default="MOSEK", choices=["MOSEK", "CLARABEL", "SCS"])
    p.add_argument("--ref-threads", type=int, default=1)
    p.add_argument("--ref-tol", type=float, default=1e-8)
    p.add_argument("--backend", default="jax", choices=["jax", "numpy"])
    p.add_argument("--dtype", default="float32")
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--cases", default="all", help="comma list like chsh:1,i3322:2 or 'all'")
    p.add_argument("--log", nargs="?", const="", default=None, metavar="PATH",
                   help="append this run to the run log (default docs/runs/runs.jsonl)")
    p.add_argument("--label", default="", help="short free-text tag stored with the logged run")
    args = p.parse_args(argv)

    cases = CASES if args.cases == "all" else [
        c for c in CASES if f"{c[0]}:{c[2]}" in args.cases.split(",")]
    st = ADMMSettings(tol=args.tol, max_iter=args.max_iter)
    rows = []
    for name, sc, level in cases:
        row = compare_case(name, sc, level, args.batch, args.seed, args.solver, args.ref_threads,
                           args.ref_tol, st, args.backend, args.dtype)
        rows.append(row)
        print(json.dumps(row), flush=True)
    bad = sum(r["violations"] for r in rows)
    print(f"# total violations: {bad}")
    if args.log is not None:
        rid = append_run("compare", {"args": vars(args), "admm": dataclasses.asdict(st)},
                         {"total_violations": bad, "cases": rows},
                         label=args.label, path=args.log or None, argv=argv)
        print(f"# logged run {rid}")
    return rows


if __name__ == "__main__":
    main()
