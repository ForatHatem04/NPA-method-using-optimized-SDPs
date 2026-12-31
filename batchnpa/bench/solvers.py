"""Regime map: certified bounds per second of every solver, on the same instances.

    python -m batchnpa.bench.solvers --cores 8 --out results/pasc27/regime

Templates: 3322 at levels 1, 1+AB, 2, 1+AB+AAB+ABB, 3 (n = 7, 16, 28, 52, 88) and optionally
others. Solvers:

  native     our interior-point method, native kernel with --cores threads (solvers.ipm_native)
  ipm        the same method in NumPy (solvers.ipm), one process per core
  ipm-jax    the same method in JAX on the default device (use this on a GPU)
  admm       our batched ADMM (FP32, tol 1e-5, compaction, --cores JAX devices), as in sweep
  clarabel   Clarabel called directly on the small moment-form SDP, one process per core
             (its setup, like MOSEK's model, is built once per process and then updated)
  clarabel-cvxpy   Clarabel through CVXPY, the reference path used in earlier tables
  mosek      MOSEK's task API on the dual form it recommends, one process per core (needs a
             licence; skipped without one). bench.mosek_check compares values without a
             licence, through MOSEK's public demo server
  mosek-moment   MOSEK on the moment form (more equations, slower)

Every solver's dual matrix goes through the same certificate, and that time is included.
Reported: bounds/s over all cores, and the certified excess (bound minus the best proven
lower bound of the instance), because a fast loose bound is not the same product.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

CASES = {"1": 4096, "1+AB": 4096, "2": 1024, "1+AB+AAB+ABB": 256, "3": 128}
# solvers below about 4 bounds/s at n = 88 get the first 4 instances per core there
SLOW = {"ipm", "clarabel", "clarabel-cvxpy", "mosek-moment"}
# the native kernel gets this many times more instances, so that its runs last long enough to time
NATIVE_FACTOR = 4
_B: dict = {}


def _structure(level, sc=None):
    from ..builder import I3322_SCENARIO, build_moment_structure
    return build_moment_structure(sc or I3322_SCENARIO, level)


def _mosek_available():
    try:
        import mosek
        with mosek.Env() as e, e.Task() as t:
            t.appendvars(1)
            t.optimize()
        return True
    except Exception:  # noqa: BLE001 - not installed, or no licence
        return False


def _init(kind, level, tol):
    ms = _structure(level)
    _B.update(kind=kind, ms=ms)
    if kind == "ipm":
        from ..solvers.ipm import BatchedIPM
        _B["s"] = BatchedIPM(ms, tol)
    elif kind == "clarabel-cvxpy":
        from ..solvers.reference import _pool_init, solver_kwargs
        _pool_init(ms, "CLARABEL", solver_kwargs("CLARABEL", 1, tol))
    else:
        _B["tol"] = tol
        n = ms.n
        j, i = np.tril_indices(n)
        g = ms.cls[i, j]
        free = ~ms.fixed_mask[g]
        ids = np.flatnonzero(~ms.fixed_mask)
        _B.update(i=i, j=j, g=g, free=free, ids=ids, col=np.searchsorted(ids, g[free]))


def _clarabel(ms, w):
    """One solver per process: only the objective changes, so its setup is done once."""
    import clarabel
    import scipy.sparse as sp
    i, j, g, free, ids, col = (_B[k] for k in ("i", "j", "g", "free", "ids", "col"))
    if "solver" not in _B:
        s = np.where(i == j, 1.0, np.sqrt(2.0))
        A = sp.csc_matrix((-s[free], (np.flatnonzero(free), col)), (len(g), len(ids)))
        st = clarabel.DefaultSettings()
        st.verbose, st.max_threads, st.presolve_enable = False, 1, False      # updates need no presolve
        st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = _B["tol"]
        _B["solver"] = clarabel.DefaultSolver(sp.csc_matrix((len(ids), len(ids))), -w[ids], A,
                                              np.where(free, 0.0, s * ms.fixed_vals[g]),
                                              [clarabel.PSDTriangleConeT(ms.n)], st)
    _B["solver"].update(q=-w[ids])
    z = np.asarray(_B["solver"].solve().z) / np.where(i == j, 1.0, np.sqrt(2.0))
    Y = np.empty((ms.n, ms.n))
    Y[i, j] = Y[j, i] = -z
    return Y


def _mosek_task(build):
    """The process's MOSEK task, built once; later instances only change its data."""
    import mosek
    if "task" not in _B:
        _B["env"] = mosek.Env()
        t = _B["env"].Task()
        if os.environ.get("BATCHNPA_MOSEK_SERVER"):    # solve remotely: checks values, not timings
            t.putoptserverhost(os.environ["BATCHNPA_MOSEK_SERVER"])
        t.putintparam(mosek.iparam.num_threads, 1)
        for q in (mosek.dparam.intpnt_co_tol_rel_gap, mosek.dparam.intpnt_co_tol_pfeas,
                  mosek.dparam.intpnt_co_tol_dfeas):
            t.putdouparam(q, _B["tol"])
        build(t)
        _B["task"] = t
    return _B["task"]


def _mosek(ms, w):
    """min <F0, Z> s.t. <F_k, Z> = -w_k, Z PSD: one equation per free moment.

    This is the form MOSEK's modeling cookbook recommends for linear matrix inequalities (section 7,
    "dualize"), and the faster one here.
    """
    import mosek
    i, j, g, free, ids, col = (_B[k] for k in ("i", "j", "g", "free", "ids", "col"))
    m, n = len(ids), ms.n

    def build(t):
        t.appendcons(m)
        t.appendbarvars([n])
        f0 = ~free & (ms.fixed_vals[g] != 0)
        t.putbarcblocktriplet([0] * int(f0.sum()), j[f0].tolist(), i[f0].tolist(), ms.fixed_vals[g[f0]].tolist())
        t.putbarablocktriplet(col.tolist(), [0] * len(col), j[free].tolist(), i[free].tolist(), [1.0] * len(col))
        t.putobjsense(mosek.objsense.minimize)
    t = _mosek_task(build)
    b = (-w[ids]).tolist()
    t.putconboundlist(range(m), [mosek.boundkey.fx] * m, b, b)
    t.optimize()
    z = np.array(t.getbarxj(mosek.soltype.itr, 0))      # lower triangle, column by column
    Y = np.empty((n, n))
    q, p = np.triu_indices(n)                           # column q, row p >= q
    Y[p, q] = Y[q, p] = -z
    return Y


def _mosek_moment(ms, w):
    """max w.y s.t. F0 + sum y_k F_k = X PSD, X a bar variable, y free: n(n+1)/2 equations."""
    import mosek
    i, j, g, free, ids, col = (_B[k] for k in ("i", "j", "g", "free", "ids", "col"))
    m, K = len(ids), len(g)

    def build(t):
        t.appendvars(m)
        t.putvarboundsliceconst(0, m, mosek.boundkey.fr, 0.0, 0.0)
        t.appendbarvars([ms.n])
        t.appendcons(K)
        b = np.where(free, 0.0, ms.fixed_vals[g])
        t.putconboundlist(range(K), [mosek.boundkey.fx] * K, b.tolist(), b.tolist())
        t.putaijlist(np.flatnonzero(free).tolist(), col.tolist(), [-1.0] * int(free.sum()))
        # X_ij enters <A, X> twice off the diagonal: coefficient 1/2 there
        t.putbarablocktriplet(range(K), [0] * K, j.tolist(), i.tolist(),
                              np.where(i == j, 1.0, 0.5).tolist())
        t.putobjsense(mosek.objsense.maximize)
    t = _mosek_task(build)
    t.putclist(range(m), w[ids].tolist())
    t.optimize()
    u = np.array(t.gety(mosek.soltype.itr))
    # dual feasibility for a maximization: Z = sum_t u_t A_t is PSD and <F_k, Z> = -w_k; Y = -Z
    Y = np.zeros((ms.n, ms.n))
    Y[i, j] = Y[j, i] = -np.where(i == j, 1.0, 0.5) * u
    return Y


def _work(job):
    from ..builder import objective_matrices
    from ..builder.objectives import cg_group_map
    from ..certify import certify_batch, certify_lower
    cg, want_lower = job
    kind, ms = _B["kind"], _B["ms"]
    if len(cg) == 0:
        time.sleep(0.2)
        return None
    C, off = objective_matrices(ms, cg)
    lower = np.full(len(cg), -np.inf)
    if kind == "ipm":
        r = _B["s"].solve(C, off)
        Y = r.Y
        if want_lower:
            lower = certify_lower(ms, cg @ cg_group_map(ms), off, r.y, _B["s"].G0, _B["s"].mu0)
    elif kind == "clarabel-cvxpy":
        from ..solvers.reference import _pool_solve
        rows = _pool_solve([(k, C[k], off[k]) for k in range(len(cg))])
        Y = np.stack([r[6] if r[6] is not None else np.full((ms.n, ms.n), np.nan) for r in rows])
    else:
        w = cg @ cg_group_map(ms)
        f = {"clarabel": _clarabel, "mosek": _mosek, "mosek-moment": _mosek_moment}[kind]
        Y = np.stack([f(ms, v) for v in w])
    return lower, certify_batch(ms, C, off, Y, workers=1)["bound"]


def pooled(kind, level, cg, cores, tol, chunk):
    """(lower, upper, wall seconds without start-up)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from ..solvers.reference import THREAD_ENV
    os.environ.update({k: "1" for k in THREAD_ENV})
    with ProcessPoolExecutor(cores, mp_context=mp.get_context("spawn"), initializer=_init,
                             initargs=(kind, level, tol)) as ex:
        list(ex.map(_work, [(cg[:0], False)] * (4 * cores)))
        list(ex.map(_work, [(cg[:1], False)] * (2 * cores)))
        t0 = time.perf_counter()
        r = list(ex.map(_work, [(cg[s:s + chunk], kind == "ipm") for s in range(0, len(cg), chunk)]))
        wall = time.perf_counter() - t0
    return tuple(np.concatenate(x) for x in zip(*r)) + (wall,)


def admm(level, cg, args):
    import jax.numpy as jnp
    from ..builder import objective_matrices
    from ..parallel.devices import batch_devices
    from ..solvers import ADMMSettings
    from ..solvers.admm_jax import BatchedADMM
    ms = _structure(level)
    C, off = objective_matrices(ms, cg)
    slots = max(args.cores, len(cg) // 4)
    s = BatchedADMM(ms, ADMMSettings(tol=args.admm_tol, slots=slots, max_iter=args.admm_max_iter,
                                     fallback_after=None, psd_projection=args.admm_projection),
                    dtype=jnp.float32, devices=batch_devices("all"))
    s.warmup(len(cg))
    res, cert, tm = s.solve_certify(C, off)
    return cert["bound"], tm["total_s"], float(res.converged.mean())


def ipm_jax(level, cg, tol):
    from ..builder import objective_matrices
    from ..certify import certify_batch
    from ..solvers.ipm_jax import BatchedIPMJax
    ms = _structure(level)
    C, off = objective_matrices(ms, cg)
    s = BatchedIPMJax(ms, tol)
    s.solve(C, off)                                                          # compile
    walls = []
    for _ in range(3):
        t0 = time.perf_counter()
        r = s.solve(C, off)
        up = certify_batch(ms, C, off, r.Y, chunk=64)["bound"]
        walls.append(time.perf_counter() - t0)
    return up, float(np.median(walls)), r.solve_time


def _device(kinds):
    """The JAX device, if a JAX solver runs."""
    if not {"admm", "ipm-jax"} & set(kinds):
        return None
    import jax
    d = jax.devices()[0]
    return f"{d.platform}: {d.device_kind}"


def proven_lower(level, cg):
    """Tight proven lower bounds, the reference for the certified excess."""
    from ..builder import objective_matrices
    from ..builder.objectives import cg_group_map
    from ..certify import certify_interval
    from ..solvers.ipm_native import make_ipm
    ms = _structure(level)
    C, off = objective_matrices(ms, cg)
    s = make_ipm(ms, 1e-10)
    r = s.solve(C, off)
    return certify_interval(ms, C, cg @ cg_group_map(ms), off, r.y, r.Y, s.G0, s.mu0)[0]


def native(level, cg, args):
    """(bounds, wall seconds, repeats of the batch): solve and certify, median of 3."""
    from ..builder import objective_matrices
    from ..certify import certify_batch
    from ..solvers.ipm_native import NativeIPM
    ms = _structure(level)
    C, off = objective_matrices(ms, np.tile(cg, (NATIVE_FACTOR, 1)))
    s = NativeIPM(ms, args.tol, threads=args.cores)
    s.solve(C[:2], off[:2])
    walls = []
    for _ in range(3):
        t0 = time.perf_counter()
        r = s.solve(C, off)
        up = certify_batch(ms, C, off, r.Y, workers=args.cores, chunk=64)["bound"]
        walls.append(time.perf_counter() - t0)
    return up[: len(cg)], float(np.median(walls)) / NATIVE_FACTOR


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", default="1,1+AB,2,1+AB+AAB+ABB,3")
    p.add_argument("--solvers", default="native,ipm,admm,clarabel,clarabel-cvxpy,mosek")
    p.add_argument("--cores", type=int, default=os.cpu_count() or 1)
    p.add_argument("--scale", type=float, default=1.0, help="multiply the batch sizes")
    p.add_argument("--tol", type=float, default=1e-8, help="interior-point tolerance")
    p.add_argument("--admm-tol", type=float, default=1e-5)
    p.add_argument("--admm-max-iter", type=int, default=5000)
    p.add_argument("--admm-projection", default="eigh")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/pasc27/regime"))
    p.add_argument("--label", default="cpu")
    args = p.parse_args(argv)
    kinds = args.solvers.split(",")
    if any(k.startswith("mosek") for k in kinds) and not _mosek_available():
        print("# MOSEK: not installed or no licence, skipped", flush=True)
        kinds = [k for k in kinds if not k.startswith("mosek")]
    if "admm" in kinds or "ipm-jax" in kinds:
        from ..parallel.devices import configure_cpu_devices
        if "admm" in kinds:
            configure_cpu_devices(args.cores)
        import jax
        jax.config.update("jax_enable_x64", True)
    from ..builder import I3322_SCENARIO, random_batch
    rows = []
    args.out.mkdir(parents=True, exist_ok=True)

    def save():                                        # after every row: a late failure loses nothing
        (args.out / f"{args.label}.json").write_text(json.dumps(
            {"device": _device(kinds), "settings": {k: str(v) for k, v in vars(args).items() if k != "out"}, "rows": rows},
            indent=1) + "\n")
    for level in args.levels.split(","):
        B = max(args.cores, int(CASES.get(level, 64) * args.scale))
        cg = random_batch(I3322_SCENARIO, B, seed_base=args.seed)
        n = _structure(level).n
        lower = proven_lower(level, cg)
        for kind in kinds:
            extra = {}
            if kind == "admm":
                up, wall, conv = admm(level, cg, args)
                extra["converged"] = conv
            elif kind == "native":
                up, wall = native(level, cg, args)
            elif kind == "ipm-jax":
                up, wall, solve = ipm_jax(level, cg, args.tol)
                extra["solves_per_s"] = B / solve                # without the certificate, which runs on the host
            else:
                b = min(B, 4 * args.cores) if kind in SLOW and n > 60 else B
                chunk = max(1, min(32, b // (8 * args.cores)))
                _, up, wall = pooled(kind, level, cg[:b], args.cores, args.tol, chunk)
            b, low = len(up), lower[: len(up)]
            ex = (up - low) / (1 + np.abs(low))
            rows.append({"level": level, "n": n, "solver": kind, "batch": b, "cores": args.cores,
                         "bounds_per_s": b / wall, "excess_median": float(np.median(ex)),
                         "excess_p99": float(np.percentile(ex, 99)), "excess_max": float(ex.max()),
                         "below_proven_lower": int((up < low).sum()), **extra})
            print(f"n={n:3d} {kind:15s} {b / wall:10.1f} bounds/s  excess median {np.median(ex):.1e} "
                  f"p99 {np.percentile(ex, 99):.1e} max {ex.max():.1e} "
                  f"{extra if extra else ''}", flush=True)
            save()
    return rows


if __name__ == "__main__":
    main()
