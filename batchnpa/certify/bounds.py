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

  * lambda_max(Y): verified, not estimated. With t slightly above LAPACK's
    lambda_max, a floating-point Cholesky of fl(t I - Y) that runs to completion
    proves lambda_max(Y) <= t + gamma_{n+1} ||R||_F^2 + eps max|A_ii| (Higham,
    Thm 10.3; the same argument as Rump's isspd). See _verified_lam_max_ub.
  * sums: each length-m sum has error <= m eps sum|terms|; we bound with
    m = n^2.

Robustness: an instance whose dual matrix is not finite (e.g. a diverged
low-precision iterate) gets bound = +inf (trivially valid, never "settles"
anything) and ok = False. If LAPACK's eigvalsh fails to converge on a finite
matrix, or the Cholesky proof fails after 8 growing shifts, lambda_max is replaced
by the Gershgorin bound max_i sum_j |Y_ij| (inflated by n eps for rounding), a
valid, looser upper bound.

The result upper-bounds the quantum value of the Bell expression. Every step is a
rigorous floating-point error bound (round to nearest, no directed rounding needed);
the assumptions are IEEE binary64 arithmetic and a correctly rounded sqrt.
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

    fixed_abs = float(abs(offset) + np.sum(np.abs(ms.fixed_vals[~free] * r[~free])))
    bound = float(_assemble(np.array([dual_value]), np.array([eq_residual]),
                            np.array([trace_term]), np.array([float(absD.sum())]),
                            np.array([fixed_abs]), n, G)[0])
    return Certificate(bound=bound, dual_value=dual_value, lam_max=lam,
                       eq_residual=eq_residual, correction=bound - dual_value)


def _assemble(dual_value, eq_residual, trace_term, absD_total, fixed_abs, n: int, G: int):
    """Upper bound on the exact value of dual_value + eq_residual + trace_term, where the
    inputs are floating-point results (Higham gamma bounds, u = eps / 2, round to nearest;
    gamma_k = k u / (1 - k u) <= 2 k u = k eps for k u <= 1/2):

      * r_g: each D_ij = fl(C_ij - Y_ij) has relative error <= u, and each group sum has
        at most n^2 terms, so |r_g - exact r_g| <= gamma_{n^2 + 1} sum_g |D|. The fixed
        values satisfy |v_g| <= 1, so the total effect on sum v_g r_g + sum |r_k| is
        <= n^2 eps sum |D| (sum_slack).
      * dual_value = offset + sum_fixed v_g r_g (<= G + 1 terms) and eq_residual =
        sum_free |r_k| (<= G terms): error <= gamma_{G+1} (fixed_abs + eq_residual), with
        fixed_abs = |offset| + sum |v_g r_g| (sums_slack, (G + 2) eps).
      * trace_term = n * lambda_ub: relative error <= u.
      * assembling the five terms: error <= gamma_4 times the sum of their magnitudes;
        final_slack = 8 eps covers that and the trace product.
    The slack terms are themselves floating-point values with relative error << 1e-6, so
    they are inflated by (1 + 1e-6); the final addition is rounded up by two ulps."""
    up = 1 + 1e-6
    sum_slack = (n * n) * EPS * absD_total * up
    sums_slack = (G + 2) * EPS * (fixed_abs + eq_residual) * up
    total = dual_value + eq_residual + trace_term + sum_slack + sums_slack
    final_slack = 8 * EPS * (np.abs(dual_value) + eq_residual + trace_term + sum_slack
                             + sums_slack) * up
    bound = np.asarray(total + final_slack, dtype=np.float64)
    return np.nextafter(np.nextafter(bound, np.inf), np.inf)


def _gershgorin_ub(Y: np.ndarray) -> np.ndarray:
    """Rigorous upper bound on lambda_max of each symmetric (B, n, n) Y."""
    n = Y.shape[-1]
    return np.abs(Y).sum(axis=-1).max(axis=-1) * (1 + 2 * n * EPS)


def _cholesky_ok(A: np.ndarray):
    """Batched floating-point Cholesky (right-looking, plain NumPy, so every entry is
    the textbook inner-product formula; the order of summation is irrelevant to the
    bound below). Returns (ok (B,), ||R||_F^2 (B,)) ; ok is False where a pivot is not
    positive (the factorization did not run to completion)."""
    A = A.copy()
    B, n, _ = A.shape
    ok = np.ones(B, bool)
    fro2 = np.zeros(B)
    for j in range(n):
        d = A[:, j, j]
        ok &= d > 0
        rjj = np.sqrt(np.where(d > 0, d, 1.0))
        row = A[:, j, j + 1:] / rjj[:, None]                      # r_{j,k}, k > j
        A[:, j + 1:, j + 1:] -= row[:, :, None] * row[:, None, :]  # trailing update
        fro2 += rjj * rjj + (row * row).sum(axis=1)
    return ok, fro2


def _verified_lam_max_ub(Y: np.ndarray, t: np.ndarray):
    """Rigorous upper bound on lambda_max(Y) for each (B, n, n) symmetric float Y, from a
    successful Cholesky of fl(t I - Y); +inf where the factorization fails.

    Higham, Accuracy and Stability of Numerical Algorithms (2nd ed.), Thm 10.3: if
    Cholesky runs to completion on symmetric A, the computed R satisfies
    R^T R = A + dA, |dA| <= gamma_{n+1} |R^T||R|, gamma_k = k u / (1 - k u), u = eps/2
    (any order of the inner products; no underflow). R^T R is PSD, so
    lambda_min(A) >= -||dA||_2 >= -gamma_{n+1} || |R| ||_2^2 >= -gamma_{n+1} ||R||_F^2.
    A = fl(t I - Y) differs from t I - Y only on the diagonal, by at most eps |A_ii|.
    Hence lambda_max(Y) = t - lambda_min(t I - Y)
                        <= t + gamma_{n+1} ||R||_F^2 + eps max_i |A_ii|.
    The slack terms are computed in floating point with relative error << 1e-6, so
    they are inflated by (1 + 1e-6); an absolute 1e-290 * n^2 covers underflow."""
    B, n, _ = Y.shape
    A = -Y.copy()
    ii = np.arange(n)
    A[:, ii, ii] += t[:, None]
    ok, fro2 = _cholesky_ok(A)
    u = EPS / 2
    gamma = (n + 1) * u / (1 - (n + 1) * u)
    slack = (gamma * fro2 + EPS * np.abs(A[:, ii, ii]).max(axis=1)) * (1 + 1e-6) + 1e-290 * n * n
    ub = np.where(ok, t + slack, np.inf)
    return ub * (1 + np.sign(ub) * 2 * EPS)   # rounding of the final addition


def _lam_max_ub(Y: np.ndarray):
    """(computed lambda_max, rigorous upper bound) for each finite symmetric (B, n, n) Y.

    The computed lambda_max comes from LAPACK (reported only). The bound is verified
    (_verified_lam_max_ub): shift t = lambda_max + delta, prove t I - Y positive
    definite by a floating-point Cholesky, growing delta where the proof fails; the
    Gershgorin bound (rigorous) is the last resort."""
    B, n = Y.shape[0], Y.shape[-1]
    fro = np.sqrt((Y * Y).sum(axis=(-2, -1)))
    lam = np.full(B, np.nan)
    try:
        lam = np.linalg.eigvalsh(Y)[:, -1]
    except np.linalg.LinAlgError:
        for i in range(B):
            try:
                lam[i] = np.linalg.eigvalsh(Y[i])[-1]
            except np.linalg.LinAlgError:
                pass
    gersh = _gershgorin_ub(Y)
    lam = np.where(np.isfinite(lam), lam, gersh)
    ub = np.full(B, np.inf)
    todo = np.arange(B)
    delta = EIG_SAFETY * (n + 1) * EPS * (fro + 1e-300)
    for _ in range(8):   # the first try succeeds unless lambda_max is badly computed
        if todo.size == 0:
            break
        ub[todo] = _verified_lam_max_ub(Y[todo], lam[todo] + delta[todo])
        todo = todo[~np.isfinite(ub[todo])]
        delta[todo] *= 16
    ub = np.fmin(ub, gersh)
    return lam, ub


def shifted_dual(ms: MomentStructure, C: np.ndarray, Y0: np.ndarray,
                 mask: np.ndarray | None = None) -> np.ndarray:
    """(B, n, n) symmetric float Y actually certified by _certify_chunk: Y0 symmetrized,
    then shifted on each free group so that the group sums of C - Y vanish (up to
    rounding). The certificate is valid for this exact floating-point Y.

    mask (B, n) bool (row sets S): Y is first set to 0 outside S x S, and the shift of
    each free group is spread over its entries inside S x S only, so Y stays in the dual
    cone of {X : X_SS PSD} (zero outside S x S)."""
    B, n = C.shape[0], ms.n
    G, flat = ms.G, ms.cls.ravel()
    idx = (np.arange(B)[:, None] * G + flat[None, :]).ravel()
    gsum = lambda A: np.bincount(idx, weights=A.ravel(), minlength=B * G).reshape(B, G)
    cnt = ms.counts.astype(np.float64)
    free = ~ms.fixed_mask
    Cf = np.asarray(C, dtype=np.float64).reshape(B, n * n)
    Y0 = np.asarray(Y0, dtype=np.float64)
    Yf = (0.5 * (Y0 + np.swapaxes(Y0, -1, -2))).reshape(B, n * n)
    if mask is None:
        shift = np.where(free, gsum(Cf) / cnt - gsum(Yf) / cnt, 0.0)   # (B, G)
        return (Yf + shift[:, flat]).reshape(B, n, n)
    m = np.asarray(mask, dtype=np.float64)
    M = (m[:, :, None] * m[:, None, :]).reshape(B, n * n)
    Yf = Yf * M
    cntS = gsum(M)
    shift = np.where(free & (cntS > 0), (gsum(Cf) - gsum(Yf)) / np.where(cntS > 0, cntS, 1.0), 0.0)
    return (Yf + shift[:, flat] * M).reshape(B, n, n)


def _certify_chunk(ms: MomentStructure, C: np.ndarray, offset: np.ndarray, Y0: np.ndarray,
                   mask: np.ndarray | None = None) -> dict:
    """Vectorized certify_instance over a chunk (identical bound formula).

    Non-finite instances get bound = +inf and ok = False (see module docstring).

    mask (B, n) bool, optional: instance b solves the relaxation in which only the block
    X_SS (S = its row set, level-1 rows included) must be PSD. Then Y is zero outside
    S x S (shifted_dual), <Y, X> = <Y_SS, X_SS> <= |S| max(0, lambda_max(Y_SS)) because
    X_ii <= 1 on S, and lambda_max^+(Y) = lambda_max^+(Y_SS) (the other eigenvalues are
    0), so the formula holds with n replaced by |S|. The |r_k| terms need |y_k| <= 1 only
    for groups with r_k != 0: those meet S x S (C is supported on level-1 moments, which
    lie in S x S), where PSD of X_SS with the level-1 rows present gives |y_k| <= 1."""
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
            sub = _certify_chunk(ms, C[good], offset[good], Y0[good],
                                 None if mask is None else np.asarray(mask)[good])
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
    Yf = shifted_dual(ms, C, Y0, mask).reshape(B, n * n)
    D = Cf - Yf
    r = gsum(D)
    absD_total = np.abs(D).sum(axis=1)

    dual_value = np.asarray(offset, dtype=np.float64) + r[:, ~free] @ ms.fixed_vals[~free]
    eq_residual = np.abs(r[:, free]).sum(axis=1)
    Y = Yf.reshape(B, n, n)
    lam, lam_ub = _lam_max_ub(Y)
    size = n if mask is None else np.asarray(mask, dtype=bool).sum(axis=1)  # tr X_SS <= |S|
    trace_term = size * np.maximum(0.0, lam_ub)
    fixed_abs = np.abs(np.asarray(offset, dtype=np.float64)) + np.abs(r[:, ~free]) @ np.abs(ms.fixed_vals[~free])
    bound = _assemble(dual_value, eq_residual, trace_term, absD_total, fixed_abs, n, G)
    return {"bound": bound, "dual_value": dual_value, "lam_max": lam,
            "eq_residual": eq_residual, "correction": bound - dual_value, "ok": np.ones(B, bool)}


def certify_batch(ms: MomentStructure, C: np.ndarray, offset: np.ndarray, Y: np.ndarray,
                  workers: int | None = None, chunk: int = 1024,
                  mask: np.ndarray | None = None) -> dict:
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
        return _certify_chunk(ms, C[sl], offset[sl], Y[sl], None if mask is None else mask[sl])

    if workers <= 1 or len(starts) == 1:
        parts = [one(i) for i in starts]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(one, starts))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
