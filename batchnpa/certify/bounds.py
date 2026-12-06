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

Robustness: an instance whose dual matrix is not finite (e.g. a diverged
low-precision iterate) gets bound = +inf (trivially valid, never "settles"
anything) and ok = False. If LAPACK's eigvalsh fails to converge on a finite
matrix, lambda_max is replaced by the Gershgorin bound max_i sum_j |Y_ij|
(inflated by n eps for rounding), which is a valid, looser upper bound.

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

    if not (np.isfinite(Y).all() and np.isfinite(C).all()):
        return Certificate(bound=np.inf, dual_value=np.nan, lam_max=np.nan,
                           eq_residual=np.nan, correction=np.inf)
    lam, lam_ub = _lam_max_ub(Y[None])
    lam, lam_ub = float(lam[0]), float(lam_ub[0])
    trace_term = n * max(0.0, lam_ub)

    # Rounding in the group sums and in assembling the bound itself.
    sum_slack = (n * n) * EPS * float(absD.sum())
    total = dual_value + eq_residual + trace_term + sum_slack
    final_slack = 4 * EPS * (abs(dual_value) + eq_residual + trace_term + sum_slack + abs(offset))
    bound = total + final_slack
    return Certificate(bound=bound, dual_value=dual_value, lam_max=lam,
                       eq_residual=eq_residual, correction=bound - dual_value)


def _gershgorin_ub(Y: np.ndarray) -> np.ndarray:
    """Rigorous upper bound on lambda_max of each symmetric (B, n, n) Y."""
    n = Y.shape[-1]
    return np.abs(Y).sum(axis=-1).max(axis=-1) * (1 + 2 * n * EPS)


def _lam_max_ub(Y: np.ndarray, rigorous: bool = False):
    """(computed lambda_max, upper bound) for each finite symmetric (B, n, n) Y.

    Default: LAPACK eigvalsh plus a backward-error allowance (see module docstring).
    rigorous=True: use the floating-point Cholesky test of batchnpa.screen.rigor
    (Higham Thm 10.3 / Rump 2006), which proves the bound without assuming anything
    about LAPACK's accuracy; it costs one Cholesky per instance and is looser by
    ~1e-9 relative. Where the test finds no bound the result is +inf (still valid).

    Batched LAPACK first; if it fails, per instance, with the Gershgorin bound for any
    instance LAPACK cannot handle."""
    n = Y.shape[-1]
    if rigorous:
        from ..screen.rigor import lam_max_upper
        try:
            lam = np.linalg.eigvalsh(Y)[:, -1]
        except np.linalg.LinAlgError:
            lam = np.full(Y.shape[0], np.nan)
        return lam, lam_max_upper(Y)
    fro = np.sqrt((Y * Y).sum(axis=(-2, -1)))
    try:
        lam = np.linalg.eigvalsh(Y)[:, -1]
        return lam, lam + EIG_SAFETY * n * EPS * fro
    except np.linalg.LinAlgError:
        pass
    lam = np.empty(Y.shape[0])
    ub = np.empty(Y.shape[0])
    for i in range(Y.shape[0]):
        try:
            lam[i] = np.linalg.eigvalsh(Y[i])[-1]
            ub[i] = lam[i] + EIG_SAFETY * n * EPS * fro[i]
        except np.linalg.LinAlgError:
            ub[i] = _gershgorin_ub(Y[i:i + 1])[0]
            lam[i] = ub[i]
    return lam, ub


def _certify_chunk(ms: MomentStructure, C: np.ndarray, offset: np.ndarray, Y0: np.ndarray,
                   rigorous: bool = False) -> dict:
    """Vectorized certify_instance over a chunk (identical bound formula).

    Non-finite instances get bound = +inf and ok = False (see module docstring)."""
    B, n = C.shape[0], ms.n
    Y0 = np.asarray(Y0, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    good = np.isfinite(Y0).all(axis=(-2, -1)) & np.isfinite(C).all(axis=(-2, -1))
    if not good.all():
        offset = np.asarray(offset, dtype=np.float64)
        res = {k: np.full(B, np.nan) for k in ("bound", "dual_value", "lam_max", "eq_residual",
                                                 "correction")}
        res["bound"][:] = np.inf
        res["correction"][:] = np.inf
        res["ok"] = good.copy()
        if good.any():
            sub = _certify_chunk(ms, C[good], offset[good], Y0[good], rigorous)
            for k in res:
                res[k][good] = sub[k]
        return res
    G = ms.G
    flat = ms.cls.ravel()
    # Group sums for every instance in one linear-time bincount.
    idx = (np.arange(B)[:, None] * G + flat[None, :]).ravel()
    gsum = lambda A: np.bincount(idx, weights=A.ravel(), minlength=B * G).reshape(B, G)
    cnt = ms.counts.astype(np.float64)
    free = ~ms.fixed_mask

    Cf = np.asarray(C, dtype=np.float64).reshape(B, n * n)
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
    lam, lam_ub = _lam_max_ub(Y, rigorous)
    trace_term = n * np.maximum(0.0, lam_ub)
    sum_slack = (n * n) * EPS * absD_total
    total = dual_value + eq_residual + trace_term + sum_slack
    final_slack = 4 * EPS * (np.abs(dual_value) + eq_residual + trace_term + sum_slack
                             + np.abs(offset))
    bound = total + final_slack
    return {"bound": bound, "dual_value": dual_value, "lam_max": lam,
            "eq_residual": eq_residual, "correction": bound - dual_value, "ok": np.ones(B, bool)}


def certify_batch(ms: MomentStructure, C: np.ndarray, offset: np.ndarray, Y: np.ndarray,
                  workers: int | None = None, chunk: int = 1024, rigorous: bool = False) -> dict:
    """Certify a batch: vectorized over instances, chunks spread over threads
    (NumPy's batched eigvalsh releases the GIL).

    Returns a dict of (B,) arrays: bound, dual_value, lam_max, eq_residual, correction,
    ok (False where the dual matrix was not finite; bound = +inf there).
    """
    B = C.shape[0]
    offset = np.asarray(offset, dtype=np.float64)
    starts = list(range(0, B, chunk))
    workers = workers or min(len(starts), os.cpu_count() or 1)

    def one(i):
        sl = slice(i, i + chunk)
        return _certify_chunk(ms, C[sl], offset[sl], Y[sl], rigorous)

    if workers <= 1 or len(starts) == 1:
        parts = [one(i) for i in starts]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(one, starts))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
