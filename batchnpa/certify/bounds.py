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


def _certify_chunk(ms: MomentStructure, C: np.ndarray, offset: np.ndarray, Y0: np.ndarray) -> dict:
    """Vectorized certify_instance over a chunk (identical bound formula)."""
    B, n = C.shape[0], ms.n
    G = ms.G
    flat = ms.cls.ravel()
    # Group sums for every instance in one linear-time bincount.
    idx = (np.arange(B)[:, None] * G + flat[None, :]).ravel()
    gsum = lambda A: np.bincount(idx, weights=A.ravel(), minlength=B * G).reshape(B, G)
    cnt = ms.counts.astype(np.float64)
    free = ~ms.fixed_mask

    Cf = np.asarray(C, dtype=np.float64).reshape(B, n * n)
    Y0 = np.asarray(Y0, dtype=np.float64)
    Y0 = 0.5 * (Y0 + np.swapaxes(Y0, -1, -2))
    Yf = Y0.reshape(B, n * n)
    shift = np.where(free, gsum(Cf) / cnt - gsum(Yf) / cnt, 0.0)   # (B, G)
    Yf = Yf + shift[:, flat]
    D = Cf - Yf
    r = gsum(D)
    absD_total = np.abs(D).sum(axis=1)

    dual_value = np.asarray(offset, dtype=np.float64) + r[:, ~free] @ ms.fixed_vals[~free]
    eq_residual = np.abs(r[:, free]).sum(axis=1)
    Y = Yf.reshape(B, n, n)
    lam = np.linalg.eigvalsh(Y)[:, -1]
    lam_ub = lam + EIG_SAFETY * n * EPS * np.sqrt((Yf * Yf).sum(axis=1))
    trace_term = n * np.maximum(0.0, lam_ub)
    sum_slack = (n * n) * EPS * absD_total
    total = dual_value + eq_residual + trace_term + sum_slack
    final_slack = 4 * EPS * (np.abs(dual_value) + eq_residual + trace_term + sum_slack
                             + np.abs(offset))
    bound = total + final_slack
    return {"bound": bound, "dual_value": dual_value, "lam_max": lam,
            "eq_residual": eq_residual, "correction": bound - dual_value}


def certify_batch(ms: MomentStructure, C: np.ndarray, offset: np.ndarray, Y: np.ndarray,
                  workers: int | None = None, chunk: int = 1024) -> dict:
    """Certify a batch: vectorized over instances, chunks spread over threads
    (NumPy's batched eigvalsh releases the GIL).

    Returns a dict of (B,) arrays: bound, dual_value, lam_max, eq_residual, correction.
    """
    B = C.shape[0]
    offset = np.asarray(offset, dtype=np.float64)
    starts = list(range(0, B, chunk))
    workers = workers or min(len(starts), os.cpu_count() or 1)

    def one(i):
        sl = slice(i, i + chunk)
        return _certify_chunk(ms, C[sl], offset[sl], Y[sl])

    if workers <= 1 or len(starts) == 1:
        parts = [one(i) for i in starts]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(one, starts))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
