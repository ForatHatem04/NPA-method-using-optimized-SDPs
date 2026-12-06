"""Reference solvers (MOSEK, SCS via CVXPY), one instance at a time.

Same SDP as the batched backends, so values are directly comparable.
"""
from __future__ import annotations

import time

import numpy as np

from ..builder.moment import MomentStructure


def solve_one(ms: MomentStructure, C: np.ndarray, offset: float = 0.0,
              solver: str = "MOSEK", **solver_kwargs):
    """Return (value, seconds) for one instance.  Raises if CVXPY is missing."""
    import cvxpy as cp

    n = ms.n
    X = cp.Variable((n, n), symmetric=True)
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
    prob = cp.Problem(cp.Maximize(cp.sum(cp.multiply(C, X)) + offset), cons)
    t0 = time.perf_counter()
    value = prob.solve(solver=solver, **solver_kwargs)
    return float(value), time.perf_counter() - t0


def solve_batch(ms: MomentStructure, C: np.ndarray, offset: np.ndarray,
                solver: str = "MOSEK", **solver_kwargs):
    vals, times = zip(*(solve_one(ms, C[b], float(offset[b]), solver, **solver_kwargs)
                        for b in range(C.shape[0])))
    return np.array(vals), np.array(times)


# ---------------------------------------------------------------- process pools
# Many small SDPs on many cores: one single-threaded solver per worker process, each
# with one parameterized CVXPY model (compiled once, only the objective changes).
# Used by bench.cpu_baseline and by the interior-point tail rescue in BatchedADMM.

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def solver_kwargs(solver: str, threads: int = 1, tol: float | None = 1e-8) -> dict:
    """CVXPY keyword arguments; tol=None keeps the solver's own default tolerances."""
    if solver == "MOSEK":
        p = {"MSK_IPAR_NUM_THREADS": threads}
        if tol is not None:
            p.update({"MSK_DPAR_INTPNT_CO_TOL_REL_GAP": tol, "MSK_DPAR_INTPNT_CO_TOL_PFEAS": tol,
                      "MSK_DPAR_INTPNT_CO_TOL_DFEAS": tol})
        return {"mosek_params": p}
    if solver == "CLARABEL":
        kw = {"max_threads": threads}
        return kw if tol is None else {**kw, "tol_gap_rel": tol, "tol_feas": tol}
    if solver == "SCS":  # SCS 3: absolute and relative tolerances
        return {} if tol is None else {"eps_abs": tol, "eps_rel": tol}
    return {} if tol is None else {"eps": tol}


_W: dict = {}


def _pool_init(ms: MomentStructure, solver: str, kwargs: dict):
    """Worker start-up: build the parameterized model once and solve it once (warm-up)."""
    import cvxpy as cp

    n = ms.n
    X = cp.Variable((n, n), symmetric=True)
    Cp = cp.Parameter((n, n))
    psd = X >> 0
    cons = [psd]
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
    _W.update(prob=prob, C=Cp, X=X, psd=psd, solver=solver, kwargs=kwargs)
    Cp.value = np.eye(n)
    prob.solve(solver=solver, **kwargs)


def _pool_ready(_):
    time.sleep(0.2)  # long enough that every worker starts and initializes
    import os
    return os.getpid()


def _pool_solve(chunk):
    """chunk: list of (id, C, offset). Returns a list of
    (id, value + offset, wall_s, solver_s, status, X, Y) where Y is the dual matrix in
    the certificate's convention (bound valid for any Y; see certify.bounds)."""
    prob, Cp, X, psd = _W["prob"], _W["C"], _W["X"], _W["psd"]
    out = []
    for idx, C, off in chunk:
        Cp.value = np.asarray(C, dtype=np.float64)
        t0 = time.perf_counter()
        try:
            v = prob.solve(solver=_W["solver"], **_W["kwargs"])
            status = str(prob.status)
        except Exception as e:  # noqa: BLE001 - record and keep going
            v, status = None, f"error: {type(e).__name__}"
        wall = time.perf_counter() - t0
        st = getattr(prob, "solver_stats", None)
        solver_s = getattr(st, "solve_time", None) if st is not None else None
        ok = v is not None and X.value is not None and psd.dual_value is not None
        out.append((idx, float(v) + off if v is not None else float("nan"), wall, solver_s, status,
                    np.asarray(X.value) if ok else None,
                    # max <C,X> s.t. X PSD: C + S lies in the affine constraints' span for
                    # the PSD multiplier S >= 0, so Y = -S makes lambda_max(Y) ~ 0
                    -np.asarray(psd.dual_value, dtype=np.float64) if ok else None))
    return out


def process_pool(ms: MomentStructure, workers: int, solver: str = "MOSEK", tol: float = 1e-8):
    """Start `workers` single-threaded reference-solver processes and wait until all are
    initialized. Returns (executor, startup seconds, distinct worker pids seen)."""
    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor

    kwargs = solver_kwargs(solver, 1, tol)
    saved = {k: os.environ.get(k) for k in THREAD_ENV}
    os.environ.update({k: "1" for k in THREAD_ENV})  # inherited by the spawned workers
    try:
        t0 = time.perf_counter()
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                   initializer=_pool_init, initargs=(ms, solver, kwargs))
        pids = set(pool.map(_pool_ready, range(4 * workers)))
        return pool, time.perf_counter() - t0, len(pids)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
