"""Same-hardware CPU baseline: MOSEK on every core vs. BatchNPA on the same cores.

    python -m batchnpa.bench.cpu_baseline --cases i3322:1+AB,cglmp3:1+AB,i3322:2 \\
        --batch 1024 --cores auto --log --label cpu-baseline-<machine>

Answers "these SDPs are independent, so why not run MOSEK on many cores?". For
every case both solvers get the *same* random instances and the *same* cores:

* Reference: a pool of ``--cores`` worker processes, each running the
  reference solver single-threaded (``MSK_IPAR_NUM_THREADS=1``, BLAS threads 1)
  on one instance at a time. This is the best way to use MOSEK for many small
  SDPs. Each worker builds one parameterized CVXPY problem and only swaps the
  objective, so CVXPY's model compilation is paid once per worker, not per
  instance. Pool start-up and that one-off compilation are timed separately and
  excluded from the throughput.
* BatchNPA: the CPU exposed as ``--cores`` JAX devices, the batch split over
  them, FP32 ADMM with compaction, then the FP64 certificate. The throughput
  includes certification (same definition as ``bench.sweep``); compilation is
  timed separately and excluded.

Per case it reports bounds/s for both, the speedup, CPU energy per bound (Intel
RAPL, Linux, if readable), optional $ per 10^6 bounds (``--usd-per-hour``), and
a correctness check on the shared instances: violations (certified bound below
the reference value, must be 0) and the excess bound - reference.

The reference solver can be slow at higher levels: ``--ref-batch`` solves only
the first N instances with it (throughput is per instance, so it stays
comparable; the correctness check covers those N).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time

import numpy as np

from .compare import CASES, ref_kwargs

_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def cgroup_cpus() -> float | None:
    """CPU quota of this container (cgroup v2 cpu.max or v1 cfs files), or None."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        return None if quota == "max" else int(quota) / int(period)
    except (OSError, ValueError):
        pass
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        p = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        return q / p if q > 0 else None
    except (OSError, ValueError):
        return None


def usable_cores() -> int:
    """Cores this process may use: the affinity mask, capped by a container quota
    (cloud containers often see every host core but may only use a few)."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    q = cgroup_cpus()
    return max(1, min(n, int(q))) if q else n


def _case(spec: str):
    for name, sc, level in CASES:
        if f"{name}:{level}" == spec:
            return name, sc, level
    raise SystemExit(f"unknown case {spec!r}; choose from "
                     + ", ".join(f"{n}:{l}" for n, _, l in CASES))


def _instances(sc, level, batch, seed):
    from ..builder import build_moment_structure, objective_matrices, random_batch
    ms = build_moment_structure(sc, level)
    C, off = objective_matrices(ms, random_batch(sc, batch, seed_base=seed))
    return ms, np.asarray(C, dtype=np.float64), np.asarray(off, dtype=np.float64)


# ---------------------------------------------------------------- reference pool
_W: dict = {}


def _worker_init(sc, level, solver, kwargs):
    """Build one parameterized problem per worker and solve it once (warm-up)."""
    import cvxpy as cp
    from ..builder import build_moment_structure

    ms = build_moment_structure(sc, level)
    n = ms.n
    X = cp.Variable((n, n), symmetric=True)
    Cp = cp.Parameter((n, n))
    cons = [X >> 0]
    first: dict = {}
    for i in range(n):
        for j in range(i, n):
            g = int(ms.cls[i, j])
            if ms.fixed_mask[g]:
                cons.append(X[i, j] == ms.fixed_vals[g])
            elif g in first:
                cons.append(X[i, j] == X[first[g]])
            else:
                first[g] = (i, j)
    prob = cp.Problem(cp.Maximize(cp.sum(cp.multiply(Cp, X))), cons)
    _W.update(prob=prob, C=Cp, solver=solver, kwargs=kwargs)
    Cp.value = np.eye(n)
    prob.solve(solver=solver, **kwargs)  # compile once; later solves reuse it


def _worker_ready(_):
    time.sleep(0.2)  # long enough that every worker starts and initializes
    return os.getpid()


def _worker_solve(chunk):
    out = []
    prob, Cp = _W["prob"], _W["C"]
    for idx, C, off in chunk:
        Cp.value = C
        t0 = time.perf_counter()
        try:
            v = prob.solve(solver=_W["solver"], **_W["kwargs"])
            status = prob.status
        except Exception as e:  # noqa: BLE001 - record and keep going
            v, status = float("nan"), f"error: {type(e).__name__}"
        wall = time.perf_counter() - t0
        st = getattr(prob, "solver_stats", None)
        solver_s = getattr(st, "solve_time", None) if st is not None else None
        out.append((idx, float(v) + off if v is not None else float("nan"), wall,
                    solver_s, str(status)))
    return out


def run_reference(sc, level, C, off, cores, solver, ref_tol, chunk):
    """Solve every instance with `cores` single-threaded worker processes."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    kwargs = ref_kwargs(solver, 1, ref_tol)
    saved = {k: os.environ.get(k) for k in _THREAD_ENV}
    os.environ.update({k: "1" for k in _THREAD_ENV})  # inherited by the spawned workers
    try:
        t0 = time.perf_counter()
        pool = ProcessPoolExecutor(max_workers=cores, mp_context=mp.get_context("spawn"),
                                   initializer=_worker_init, initargs=(sc, level, solver, kwargs))
        pids = set(pool.map(_worker_ready, range(4 * cores)))
        startup = time.perf_counter() - t0
        tasks = [[(i, C[i], float(off[i])) for i in range(s, min(s + chunk, len(C)))]
                 for s in range(0, len(C), chunk)]
        with _energy() as energy:
            t1 = time.perf_counter()
            rows = [r for part in pool.map(_worker_solve, tasks) for r in part]
            wall = time.perf_counter() - t1
        pool.shutdown()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    rows.sort()
    vals = np.array([r[1] for r in rows])
    status = [r[4] for r in rows]
    solver_s = [r[3] for r in rows if r[3] is not None]
    return {
        "values": vals,
        "ok": np.array([s == "optimal" for s in status]),
        "statuses": {s: status.count(s) for s in set(status)},
        "wall_s": wall, "startup_s": startup, "workers_seen": len(pids),
        "joules": energy.joules, "energy_method": energy.method,
        "per_instance_s_median": float(np.median([r[2] for r in rows])),
        "solver_s_median": float(np.median(solver_s)) if solver_s else None,
    }


# ---------------------------------------------------------------- BatchNPA
def run_batchnpa(ms, C, off, cores, args):
    import jax
    import jax.numpy as jnp
    from ..certify import certify_batch
    from ..solvers import ADMMSettings
    from ..solvers.admm_jax import BatchedADMM

    B = C.shape[0]
    st = ADMMSettings(tol=args.tol, max_iter=args.max_iter, check_every=args.check_every,
                      slots=max(1, B // args.compact_div) if args.compact_div else None)
    devs = jax.devices("cpu")[:cores]
    solver = BatchedADMM(ms, st, dtype=getattr(jnp, args.dtype),
                         devices=devs if len(devs) > 1 else None)
    compile_s = solver.compile(B) + solver.warmup(B)
    totals, solves, certs = [], [], []
    with _energy() as energy:  # solve + certify only, all repeats
        for _ in range(args.repeats):
            res = solver.solve(C, off)
            t0 = time.perf_counter()
            cert = certify_batch(ms, C, off, res.dual_matrix, workers=cores)
            certs.append(time.perf_counter() - t0)
            solves.append(res.solve_time)
            totals.append(res.solve_time + certs[-1])
    _, _, pipe = solver.solve_certify(C, off, workers=cores)
    return {
        "bounds": cert["bound"], "cert_ok": cert["ok"], "settings": dataclasses.asdict(st),
        "n_devices": solver.ndev, "compile_s": compile_s + res.compile_time,
        "solve_s_median": float(np.median(solves)), "certify_s_median": float(np.median(certs)),
        "total_s_median": float(np.median(totals)), "pipelined_total_s": pipe["total_s"],
        "converged_fraction": float(res.converged.mean()),
        "iters_median": float(np.median(res.iters)), "iters_max": int(res.iters.max()),
        "evicted": res.meta.get("evicted"),
        "joules_per_bound": (energy.joules / (args.repeats * B)
                             if energy.joules is not None else None),
        "energy_method": energy.method,
    }


# ---------------------------------------------------------------- driver
def _energy():
    from .energy import CPUEnergy
    return CPUEnergy()


def _usd(per_hour, bps):
    return per_hour / 3600.0 / bps * 1e6 if per_hour and bps else None


def run_case(spec, cores, args):
    name, sc, level = _case(spec)
    ms, C, off = _instances(sc, level, args.batch, args.seed)
    nref = min(args.ref_batch or args.batch, args.batch)

    ref = None
    if args.solver != "none":
        ref = run_reference(sc, level, C[:nref], off[:nref], cores, args.solver,
                            args.ref_tol, args.chunk)
        ref_bps = nref / ref["wall_s"]
    npa = run_batchnpa(ms, C, off, cores, args)
    npa_bps = args.batch / npa["total_s_median"]

    row = {
        "case": name, "level": ms.level, "n": ms.n, "batch": args.batch, "cores": cores,
        "dtype": args.dtype, "tol": args.tol,
        "batchnpa_bounds_per_s": npa_bps,
        "batchnpa_pipelined_bounds_per_s": args.batch / npa["pipelined_total_s"],
        **{f"batchnpa_{k}": v for k, v in npa.items()
           if k not in ("bounds", "cert_ok", "settings")},
        "batchnpa_cert_failed": int((~npa["cert_ok"]).sum()),
        "batchnpa_usd_per_million": _usd(args.usd_per_hour, npa_bps),
    }
    if ref is not None:
        ok = ref["ok"]
        allowed = args.ref_tol * np.maximum(1.0, np.abs(ref["values"])) * 10
        excess = (npa["bounds"][:nref] - ref["values"])[ok]
        row.update({
            "ref_solver": args.solver, "ref_threads_per_worker": 1, "ref_batch": nref,
            "ref_bounds_per_s": ref_bps,
            "ref_wall_s": ref["wall_s"], "ref_startup_s": ref["startup_s"],
            "ref_workers_seen": ref["workers_seen"],
            "ref_per_instance_s_median": ref["per_instance_s_median"],
            "ref_solver_s_median": ref["solver_s_median"],
            # MOSEK's own solve time only, as if CVXPY and process overhead were free:
            # a generous upper bound on what the reference could reach on these cores
            "ref_solver_only_bounds_per_s": (cores / ref["solver_s_median"]
                                             if ref["solver_s_median"] else None),
            "ref_statuses": ref["statuses"],
            "ref_joules_per_bound": ref["joules"] / nref if ref["joules"] is not None else None,
            "ref_usd_per_million": _usd(args.usd_per_hour, ref_bps),
            "speedup": npa_bps / ref_bps,
            "violations": int(np.sum((npa["bounds"][:nref] - ref["values"])[ok] < -allowed[ok])),
            "excess_median": float(np.median(excess)) if excess.size else None,
            "excess_max": float(np.max(excess)) if excess.size else None,
        })
    return row, npa["settings"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", default="chsh:1,i3322:1+AB,cglmp3:1+AB,i3322:2",
                   help="comma list of family:level (as in bench.compare)")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--ref-batch", type=int, default=None,
                   help="solve only the first N instances with the reference solver")
    p.add_argument("--cores", default="auto",
                   help="cores for BOTH solvers ('auto' = usable logical cores)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--solver", default="MOSEK", choices=["MOSEK", "CLARABEL", "SCS", "none"])
    p.add_argument("--ref-tol", type=float, default=1e-8)
    p.add_argument("--chunk", type=int, default=8, help="instances per task sent to a worker")
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--check-every", type=int, default=50)
    p.add_argument("--compact-div", type=int, default=4,
                   help="compaction with batch/N slots (0 = masking)")
    p.add_argument("--repeats", type=int, default=3, help="BatchNPA repeats (median)")
    p.add_argument("--usd-per-hour", type=float, default=None,
                   help="machine price, for $ per 10^6 bounds (same machine for both)")
    p.add_argument("--log", nargs="?", const="", default=None, metavar="PATH",
                   help="append this run to the run log (default docs/runs/runs.jsonl)")
    p.add_argument("--label", default="", help="short free-text tag stored with the logged run")
    args = p.parse_args(argv)

    cores = usable_cores() if args.cores == "auto" else int(args.cores)
    from ..parallel.devices import configure_cpu_devices
    configure_cpu_devices(cores)  # before JAX is imported anywhere
    import jax
    if args.dtype == "float64":
        jax.config.update("jax_enable_x64", True)

    rows, admm = [], None
    for spec in args.cases.split(","):
        row, admm = run_case(spec.strip(), cores, args)
        rows.append(row)
        sp = f"{row['speedup']:.2f}x" if "speedup" in row else "-"
        ref = f"{row['ref_bounds_per_s']:.1f}" if "ref_bounds_per_s" in row else "-"
        print(f"{row['case']:7} {row['level']:5} n={row['n']:3} cores={cores} "
              f"BatchNPA={row['batchnpa_bounds_per_s']:.1f}/s {args.solver}={ref}/s "
              f"speedup={sp} violations={row.get('violations', '-')} "
              f"excess_med={row.get('excess_median')}", flush=True)
    if args.log is not None:
        from .runlog import append_run
        rid = append_run("cpu_baseline", {"args": vars(args), "admm": admm, "cores": cores,
                                          "logical_cores": os.cpu_count(),
                                          "cgroup_cpus": cgroup_cpus()},
                         rows, label=args.label, path=args.log or None, argv=argv)
        print(f"# logged run {rid}")
    return rows


if __name__ == "__main__":
    main()
