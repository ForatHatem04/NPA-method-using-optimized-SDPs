r"""Certified upper bounds from approximate ADMM duals (FP64, CPU).

Let the affine set be  X = F0 + sum_k y_k F_k  (F_k = indicator of free group k,
F0 = the fixed entries), and let Y be *any* symmetric matrix.  For every
quantum moment matrix X:

    <C, X> = <C - Y, X> + <Y, X>
           = sum_{fixed g} v_g r_g  +  sum_{free k} y_k r_k  +  <Y, X>,
      r_g := sum_{(i,j) in g} (C - Y)_ij ,

and, because every moment is the expectation of a product of projectors,
|y_k| <= 1, X_ii <= 1 (so tr X <= n) and X is PSD, hence

    <C, X> <= sum_fixed v_g r_g + sum_free |r_k| + n * max(0, lambda_max(Y)).

This holds for any Y; ADMM only makes it tight.  We take Y = rho * U, shift it
so the free-group sums of C - Y vanish (making r_k ~ 0), and then bound every
floating-point step:

  * lambda_max(Y): LAPACK eigvalsh is backward stable, so the computed value is
    an eigenvalue of Y + E with ||E||_2 <= p(n) eps ||Y||_2.  We use
    p(n) = EIG_SAFETY * n against ||Y||_F >= ||Y||_2 (Weyl).
  * sums: each length-m sum has error <= m eps sum|terms|; we bound with
    m = n^2.

The result upper-bounds the quantum value of the Bell expression.  (It is a
backward-error bound, not interval arithmetic; see README for the caveat.)
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..builder.moment import MomentStructure

EPS = np.finfo(np.float64).eps
EIG_SAFETY = 10.0


@dataclass
class Certificate:
    bound: float          # certified upper bound
    dual_value: float     # uncorrected dual objective sum_fixed v_g r_g + offset
    lam_max: float        # computed lambda_max of the dual matrix Y
    eq_residual: float    # sum_free |r_k|
    correction: float     # bound - dual_value


def certify_instance(ms: MomentStructure, C: np.ndarray, offset: float,
                     Y0: np.ndarray) -> Certificate:
    C = np.asarray(C, dtype=np.float64)
    Y0 = np.asarray(Y0, dtype=np.float64)
    Y0 = 0.5 * (Y0 + Y0.T)
    n, G = ms.n, ms.G
    flat = ms.cls.ravel()
    cnt = ms.counts.astype(np.float64)
    free = ~ms.fixed_mask

    # Shift Y on each free group so that sum_{group} (C - Y) = 0.
    meanC = np.bincount(flat, weights=C.ravel(), minlength=G) / cnt
    meanY = np.bincount(flat, weights=Y0.ravel(), minlength=G) / cnt
    Y = Y0 + np.where(free, meanC - meanY, 0.0)[ms.cls]

    D = C - Y
    r = np.bincount(flat, weights=D.ravel(), minlength=G)
    absD = np.bincount(flat, weights=np.abs(D).ravel(), minlength=G)

    dual_value = float(offset + np.sum(ms.fixed_vals[~free] * r[~free]))
    eq_residual = float(np.sum(np.abs(r[free])))

    lam = float(np.linalg.eigvalsh(Y)[-1])
    lam_ub = lam + EIG_SAFETY * n * EPS * float(np.linalg.norm(Y, "fro"))
    trace_term = n * max(0.0, lam_ub)

    # Rounding in the group sums and in assembling the bound itself.
    sum_slack = (n * n) * EPS * float(absD.sum())
    total = dual_value + eq_residual + trace_term + sum_slack
    final_slack = 4 * EPS * (abs(dual_value) + eq_residual + trace_term + sum_slack + abs(offset))
    bound = total + final_slack
    return Certificate(bound=bound, dual_value=dual_value, lam_max=lam,
                       eq_residual=eq_residual, correction=bound - dual_value)


def certify_batch(ms: MomentStructure, C: np.ndarray, offset: np.ndarray, Y: np.ndarray,
                  workers: int | None = None) -> dict:
    """Certify every instance on a thread pool (NumPy/LAPACK release the GIL).

    Returns a dict of (B,) arrays: bound, dual_value, lam_max, eq_residual, correction.
    For best throughput set the BLAS thread count to 1 (OMP_NUM_THREADS=1).
    """
    B = C.shape[0]
    workers = workers or min(B, os.cpu_count() or 1)

    def one(b):
        return certify_instance(ms, C[b], float(offset[b]), Y[b])

    if workers <= 1:
        certs = [one(b) for b in range(B)]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            certs = list(ex.map(one, range(B)))
    return {k: np.array([getattr(c, k) for c in certs])
            for k in ("bound", "dual_value", "lam_max", "eq_residual", "correction")}
