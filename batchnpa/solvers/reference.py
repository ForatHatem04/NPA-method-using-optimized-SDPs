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
