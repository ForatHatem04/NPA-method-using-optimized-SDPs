"""Solve and certify one batch, print a JSON summary.

    python -m batchnpa.bench.run --family chsh --level 1 --batch 1000
    python -m batchnpa.bench.run --family random --scenario 3,3,2,2 --level 1+AB --batch 4096
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np

from ..builder import Scenario, build_moment_structure, family_batch, objective_matrices
from ..certify import certify_batch
from .runlog import append_run
from ..solvers import ADMMSettings


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", default="chsh", choices=["chsh", "i3322", "cglmp3", "random"])
    p.add_argument("--scenario", default="2,2,2,2",
                   help="inputs_a,inputs_b,outputs_a,outputs_b (for --family random)")
    p.add_argument("--level", default="1")
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backend", default="jax", choices=["jax", "numpy"])
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--check-every", type=int, default=50)
    p.add_argument("--workers", type=int, default=None, help="certification threads")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--devices", default="1",
                   help="split each batch over devices: 1, all, or a count (GPUs, or CPU devices)")
    p.add_argument("--cpu-devices", default=None,
                   help="expose the CPU as N JAX devices ('auto' = usable cores); use with --devices all")
    p.add_argument("--log", nargs="?", const="", default=None, metavar="PATH",
                   help="append this run to the run log (default docs/runs/runs.jsonl)")
    p.add_argument("--label", default="", help="short free-text tag stored with the logged run")
    args = p.parse_args(argv)

    if args.cpu_devices:
        from ..parallel.devices import configure_cpu_devices
        configure_cpu_devices(args.cpu_devices)
    sc = Scenario(*map(int, args.scenario.split(",")))
    sc, cg = family_batch(args.family, args.batch, seed_base=args.seed, scenario=sc)
    t0 = time.perf_counter()
    ms = build_moment_structure(sc, args.level)
    C, offset = objective_matrices(ms, cg)
    build_time = time.perf_counter() - t0
    st = ADMMSettings(tol=args.tol, max_iter=args.max_iter, check_every=args.check_every)

    if args.backend == "jax":
        import jax
        if args.dtype == "float64":
            jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        from ..solvers.admm_jax import BatchedADMM
        from ..parallel.devices import batch_devices
        solver = BatchedADMM(ms, st, dtype=getattr(jnp, args.dtype), devices=batch_devices(args.devices))
        run = lambda: solver.solve(C, offset)
    else:
        from ..solvers import admm_numpy
        run = lambda: admm_numpy.solve(ms, C, offset, st, dtype=getattr(np, args.dtype))

    solve_times, cert_times = [], []
    for _ in range(args.repeats):
        res = run()
        t1 = time.perf_counter()
        cert = certify_batch(ms, C, offset, res.dual_matrix, workers=args.workers)
        cert_times.append(time.perf_counter() - t1)
        solve_times.append(res.solve_time)

    gap = cert["bound"] - res.primal_value
    total = float(np.median(solve_times)) + float(np.median(cert_times))
    summary = {
        "family": args.family, "scenario": list(map(int, args.scenario.split(",")))
        if args.family == "random" else [sc.inputs_a, sc.inputs_b, sc.outputs_a, sc.outputs_b],
        "level": ms.level, "n": ms.n, "groups": ms.G, "batch": args.batch,
        **res.meta,
        "build_time_s": build_time,
        "compile_time_s": res.compile_time,
        "solve_time_s_median": float(np.median(solve_times)),
        "certify_time_s_median": float(np.median(cert_times)),
        "certified_bounds_per_s": args.batch / total if total > 0 else None,
        "converged_fraction": float(res.converged.mean()),
        "iters_median": float(np.median(res.iters)),
        "iters_max": int(res.iters.max()),
        "bound_first": float(cert["bound"][0]),
        "primal_first": float(res.primal_value[0]),
        "gap_median": float(np.median(gap)),
        "gap_max": float(gap.max()),
    }
    print(json.dumps(summary, indent=2))
    if args.log is not None:
        rid = append_run("run", {"args": vars(args), "admm": dataclasses.asdict(st)}, summary,
                         label=args.label, path=args.log or None, argv=argv)
        print(f"# logged run {rid}")
    return summary


if __name__ == "__main__":
    main()
