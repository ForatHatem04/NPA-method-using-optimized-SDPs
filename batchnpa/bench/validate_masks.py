"""Masked BatchNPA against standalone small SDPs (Clarabel), on random row subsets.

    python -m batchnpa.bench.validate_masks --out results/pasc27/validation

1000 subsets of the 21 level-2 candidates for I3322 (stratified over k = 0..21) and 200 for
three random 3322 expressions, all containing the level-1 rows. Every instance is solved
twice: alone, as an SDP built only from its rows (lattice.small_sdp, proven interval), and
in one masked batch of the 28-row template. Gate: every certificate is valid and the median
error is below 1e-6.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

_S: dict = {}


def _init(cgs, tol):
    from ..builder import I3322_SCENARIO, build_moment_structure
    from ..lattice.small_sdp import SubsetSolver
    ms = build_moment_structure(I3322_SCENARIO, "2")
    _S.update(ms=ms, solvers=[SubsetSolver(ms, c, tol) for c in cgs])


def _ref(job):
    e, masks = job
    t0 = time.perf_counter()
    r = _S["solvers"][e].solve(masks)
    return r["lower"], r["upper"], time.perf_counter() - t0


def reference(cgs, expr, masks, workers, tol=1e-9, chunk=10):
    """Proven intervals from standalone solves in a process pool, and the wall time."""
    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor
    from ..solvers.reference import THREAD_ENV
    os.environ.update({k: "1" for k in THREAD_ENV})
    jobs = [np.flatnonzero(expr == e)[s:s + chunk] for e in np.unique(expr)
            for s in range(0, int((expr == e).sum()), chunk)]
    lo, up = np.empty(len(expr)), np.empty(len(expr))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init,
                             initargs=(cgs, tol)) as ex:
        list(ex.map(_ref, [(0, masks[:1])] * workers))              # start-up, not timed
        t0 = time.perf_counter()
        res = list(ex.map(_ref, [(int(expr[j[0]]), masks[j]) for j in jobs]))
        wall = time.perf_counter() - t0
    for j, (a, b, _) in zip(jobs, res):
        lo[j], up[j] = a, b
    return lo, up, wall


def instances(n_i3322=1000, n_random=200, seed=0):
    from ..builder import I3322_SCENARIO, i3322, random_batch
    from ..lattice.symmetry import popcount
    rng = np.random.default_rng(seed)
    cgs = np.concatenate([i3322()[None], random_batch(I3322_SCENARIO, 3, seed_base=1000)])
    k = np.concatenate([np.arange(n_i3322) % 22, rng.integers(0, 22, n_random)])
    bits = np.array([sum(1 << int(j) for j in rng.choice(21, kk, replace=False)) for kk in k],
                    dtype=np.uint32)
    assert np.array_equal(popcount(bits), k)
    expr = np.concatenate([np.zeros(n_i3322, int), 1 + np.arange(n_random) % 3])
    return cgs, expr, bits, k


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("results/pasc27/validation"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--solver", default="native", choices=["admm", "native", "ipm", "ipm-jax"],
                   help="admm: one masked batch over --workers CPU devices; native: C kernel, all cores; ipm: NumPy on "
                        "one thread; ipm-jax: one masked batch of the full template, one device")
    p.add_argument("--tol", type=float, default=1e-8)
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--n-random", type=int, default=200)
    p.add_argument("--dtype", default="float64")
    p.add_argument("--average", default="inside", choices=["inside", "all"])
    p.add_argument("--slots", type=int, default=256)
    args = p.parse_args(argv)
    from ..parallel.devices import batch_devices, configure_cpu_devices
    configure_cpu_devices(args.workers)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from ..builder import I3322_SCENARIO, build_moment_structure, masks_from_bits, objective_matrices
    from ..solvers import ADMMSettings
    from ..solvers.admm_jax import BatchedADMM

    cgs, expr, bits, k = instances(args.n, args.n_random)
    ms = build_moment_structure(I3322_SCENARIO, "2")
    masks = masks_from_bits(ms, bits)
    lo, up, t_ref = reference(cgs, expr, masks, args.workers)
    C, off = objective_matrices(ms, cgs[expr])
    if args.solver == "admm":
        st = ADMMSettings(tol=args.tol, max_iter=args.max_iter, slots=args.slots, fallback_after=None,
                          mask_average=args.average)
        solver = BatchedADMM(ms, st, dtype=getattr(jnp, args.dtype), devices=batch_devices("all"))
        solver._masked = True
        solver.warmup(len(expr))
        res, cert, tm = solver.solve_certify(C, off, mask=masks)
        total = tm["total_s"]
    else:
        from ..certify import certify_batch
        from ..solvers.ipm import BatchedIPM
        from ..solvers.ipm_jax import BatchedIPMJax
        from ..solvers.ipm_native import NativeIPM
        solver = {"ipm": BatchedIPM, "ipm-jax": BatchedIPMJax, "native": NativeIPM}[args.solver](ms, args.tol)
        if args.solver == "ipm-jax":
            solver.solve(C, off, masks)                             # compile
        t0 = time.perf_counter()
        res = solver.solve(C, off, masks)
        cert = certify_batch(ms, C, off, res.Y, mask=masks, workers=1)
        total = time.perf_counter() - t0
    U = cert["bound"]
    # the true value lies in [lo, up]: a certificate below lo would be a proven contradiction
    err = np.maximum(np.maximum(U - up, lo - U), 0) + (up - lo)     # worst case over [lo, up]
    s = {"instances": len(expr), "settings": {k_: str(v) for k_, v in vars(args).items() if k_ != "out"},
         "valid_fraction": float((U >= lo).mean()), "error_median": float(np.median(err)),
         "error_p99": float(np.percentile(err, 99)), "error_max": float(err.max()),
         "reference_width_max": float((up - lo).max()), "converged": float(res.converged.mean()),
         "iters_median": float(np.median(res.iters)), "iters_max": int(res.iters.max()),
         "masked_batch_s": total, "masked_bounds_per_s": len(expr) / total,
         "reference_s": t_ref, "reference_bounds_per_s": len(expr) / t_ref}
    s["gate_passed"] = bool(s["valid_fraction"] == 1.0 and s["error_median"] < 1e-6)
    print(json.dumps(s, indent=1))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"summary_{args.solver}.json").write_text(json.dumps(s, indent=1) + "\n")
    with open(args.out / f"instances_{args.solver}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["expression", "bits", "k", "batch_upper", "ref_lower", "ref_upper", "error",
                    "iters", "converged"])
        for i in range(len(expr)):
            w.writerow([["i3322", "random1", "random2", "random3"][expr[i]], int(bits[i]), int(k[i]),
                        repr(float(U[i])), repr(float(lo[i])), repr(float(up[i])), f"{err[i]:.3e}",
                        int(res.iters[i]), bool(res.converged[i])])
    return s


if __name__ == "__main__":
    main()
