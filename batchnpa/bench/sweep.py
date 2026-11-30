"""Benchmark sweep: cases x batch sizes x precisions, one log record per config.

    python -m batchnpa.bench.sweep --preset quick --log --label t4-colab
    python -m batchnpa.bench.sweep --cases i3322:1+AB,cglmp3:2 --batches 256,1024,4096 \\
        --dtypes float32,float64 --repeats 5 --log --label a100-cluster

Each configuration solves the same random instances (seed base + i) ``repeats``
times after an untimed compile, then certifies them once on the CPU. Reported:
median solve time, certification time, certified bounds/s, GPU energy per bound
(NVML), peak device memory, iterations, and convergence. A batch that runs out of
memory is recorded as such and larger batches for that case are skipped.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np

PRESETS = {
    # ~minutes on a T4: enough to see the batch-size curve and FP32 vs FP64.
    "quick": dict(cases="chsh:1,i3322:1+AB,cglmp3:1+AB,i3322:2",
                  batches="64,256,1024,4096", dtypes="float32,float64", repeats=3,
                  projections="eigh,poly-single,poly-single-tf32,warm16,screen16"),
    # full grid for the paper/poster
    "full": dict(cases="chsh:1,chsh:2,i3322:1,i3322:1+AB,i3322:2,cglmp3:1,cglmp3:1+AB,cglmp3:2",
                 batches="16,64,256,1024,4096,16384", dtypes="float32,float64", repeats=5,
                 projections="eigh,poly-single,poly-single-tf32,warm16,screen16"),
}
# PSD projection variants (FP32 solver state). Poly variants are skipped for float64.
PROJECTIONS = {
    "eigh": {},
    "poly-single": dict(psd_projection="poly-single", matmul_precision="highest"),
    "poly-single-tf32": dict(psd_projection="poly-single", matmul_precision="default"),
    "warm16": dict(psd_projection="poly-single", matmul_precision="highest",
                   warm_projection="poly-half", warm_poly_dtype="float16", warm_iters=100),
    # coarse certified bounds for screening: FP16 polynomial, fixed 300 iterations
    "screen16": dict(psd_projection="poly-half", poly_dtype="float16", max_iter=300),
}
SCENARIOS = {"chsh": (2, 2, 2, 2), "i3322": (3, 3, 2, 2), "cglmp3": (2, 2, 3, 3)}


def _peak_mem(dev):
    try:
        st = dev.memory_stats()
        return None if not st else st.get("peak_bytes_in_use")
    except Exception:
        return None


def run_config(name, level, B, dtype, proj, args, ms_cache, solver_cache):
    import jax
    import jax.numpy as jnp
    from ..builder import Scenario, build_moment_structure, objective_matrices, random_batch
    from ..certify import certify_batch
    from ..solvers import ADMMSettings
    from ..solvers.admm_jax import BatchedADMM
    from .energy import GPUEnergy

    sc = Scenario(*SCENARIOS[name])
    key = (name, level)
    if key not in ms_cache:
        ms_cache[key] = build_moment_structure(sc, level)
    ms = ms_cache[key]
    C, off = objective_matrices(ms, random_batch(sc, B, seed_base=args.seed))
    kw = {"max_iter": args.max_iter, **PROJECTIONS[proj]}
    st = ADMMSettings(tol=args.tol, check_every=args.check_every, **kw)
    skey = (name, level, dtype, proj)
    if skey not in solver_cache:
        from ..parallel.devices import batch_devices
        solver_cache[skey] = BatchedADMM(ms, st, dtype=getattr(jnp, dtype),
                                         devices=batch_devices(args.devices))
    solver = solver_cache[skey]

    compile_s = solver.compile(B)
    solver.solve(C[:B], off)  # warm-up (first transfer, autotuning)
    times, energy = [], []
    with GPUEnergy() as e_all:
        for _ in range(args.repeats):
            res = solver.solve(C, off)
            times.append(res.solve_time)
    if e_all.joules is not None:
        energy = e_all.joules / args.repeats
    t0 = time.perf_counter()
    cert = certify_batch(ms, C, off, res.dual_matrix, workers=args.workers)
    cert_s = time.perf_counter() - t0

    solve_med = float(np.median(times))
    return {
        "case": name, "level": ms.level, "n": ms.n, "groups": ms.G, "batch": B, "dtype": dtype,
        "projection": proj, "admm": dataclasses.asdict(st),
        "device": str(jax.devices()[0].device_kind),
        "n_devices": solver.ndev,
        "compile_s": compile_s,
        "solve_s_median": solve_med,
        "solve_s_min": float(np.min(times)), "solve_s_max": float(np.max(times)),
        "certify_s": cert_s,
        "solve_bounds_per_s": B / solve_med,
        "certified_bounds_per_s": B / (solve_med + cert_s),
        "gpu_joules_per_solve": energy if energy != [] else None,
        "gpu_joules_per_bound": (energy / B) if energy != [] else None,
        "energy_method": e_all.method,
        "peak_device_bytes": _peak_mem(jax.devices()[0]),
        "converged_fraction": float(res.converged.mean()),
        "iters_median": float(np.median(res.iters)),
        "iters_p90": float(np.percentile(res.iters, 90)),
        "iters_max": int(res.iters.max()),
        "certified_excess_median": float(np.median(cert["bound"] - res.primal_value)),
        "bound_median": float(np.median(cert["bound"])),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(PRESETS), default=None,
                   help="defaults for --cases/--batches/--dtypes/--repeats (explicit flags win)")
    p.add_argument("--cases", default=None, help="comma list of family:level, e.g. i3322:1+AB")
    p.add_argument("--batches", default=None, help="comma list of batch sizes")
    p.add_argument("--dtypes", default=None, help="float32,float64")
    p.add_argument("--repeats", type=int, default=None)
    p.add_argument("--projections", default=None,
                   help=f"comma list from {sorted(PROJECTIONS)} (default from preset)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--check-every", type=int, default=50)
    p.add_argument("--workers", type=int, default=None, help="certification threads")
    p.add_argument("--devices", default="1",
                   help="split each batch over devices: 1, all, or a count (GPUs, or CPU devices)")
    p.add_argument("--cpu-devices", default=None,
                   help="expose the CPU as N JAX devices ('auto' = usable cores); use with --devices all")
    p.add_argument("--log", nargs="?", const="", default=None, metavar="PATH")
    p.add_argument("--label", default="")
    args = p.parse_args(argv)
    preset = PRESETS[args.preset or "quick"]
    for k in ("cases", "batches", "dtypes", "repeats", "projections"):
        if getattr(args, k) is None:
            setattr(args, k, preset[k])

    if args.cpu_devices:
        from ..parallel.devices import configure_cpu_devices
        configure_cpu_devices(args.cpu_devices)
    dtypes = args.dtypes.split(",")
    import jax
    if "float64" in dtypes:
        jax.config.update("jax_enable_x64", True)
    from ..solvers import ADMMSettings
    from .runlog import append_run

    cases = [c.split(":") for c in args.cases.split(",")]
    batches = sorted(int(b) for b in args.batches.split(","))
    print(f"# devices: {[f'{d} {d.device_kind}' for d in jax.devices()]}", flush=True)
    ms_cache, solver_cache, rows = {}, {}, []
    projections = args.projections.split(",")
    combos = [(d, pj) for d in dtypes for pj in projections if d == "float32" or pj == "eigh"]
    for name, level in cases:
        for dtype, proj in combos:
            for B in batches:
                try:
                    row = run_config(name, level, B, dtype, proj, args, ms_cache, solver_cache)
                except Exception as exc:  # typically out of device memory
                    msg = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
                    row = {"case": name, "level": level, "batch": B, "dtype": dtype,
                           "projection": proj, "error": msg}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    break  # larger batches will fail too
                rows.append(row)
                print(f"{name:7s} {row['level']:5s} n={row['n']:2d} {dtype:7s} {proj:16s} B={B:6d} "
                      f"solve={row['solve_s_median']:8.3f}s cert={row['certify_s']:6.3f}s "
                      f"bounds/s={row['certified_bounds_per_s']:10.1f} "
                      f"J/bound={row['gpu_joules_per_bound'] if row['gpu_joules_per_bound'] is not None else float('nan'):.3g} "
                      f"it={row['iters_median']:.0f}/{row['iters_max']} conv={row['converged_fraction']:.2f}",
                      flush=True)

    if args.log is not None:
        st = ADMMSettings(tol=args.tol, max_iter=args.max_iter, check_every=args.check_every)
        rid = append_run("sweep", {"args": vars(args), "admm": dataclasses.asdict(st)}, rows,
                         label=args.label, path=args.log or None, argv=argv)
        print(f"# logged run {rid}")
    return rows


if __name__ == "__main__":
    main()
