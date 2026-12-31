r"""Certified upper bounds from approximate ADMM duals (FP64, CPU).

The bound. Let the affine set be  X = F0 + sum_k y_k F_k  (F_k = indicator of free group
k, F0 = the fixed entries), and let Y be *any* symmetric matrix that is zero outside
S x S, where S is the set of rows the instance uses (all rows unless a mask is given).
For every feasible X,

    <C, X> = <C - Y, X> + <Y, X>
           = sum_{fixed g} v_g r_g  +  sum_{free k} y_k r_k  +  <Y_SS, X_SS>,
      r_g := sum_{(i,j) in g} (C - Y)_ij ,

and with the moment bounds below and X_SS PSD,

    <C, X> <= sum_fixed v_g r_g + sum_free |r_k| + |S| * max(0, lambda_max(Y_SS)).

This holds for any Y; ADMM only makes it tight.  We take Y = rho * U, zero it outside
S x S, and shift it on S x S so that the free-group sums of C - Y vanish (r_k ~ 0).

Moment bounds (|y_k| <= 1 and X_ii <= 1). This package indexes the matrix by products of
*projectors*, so the diagonal is not constant: X_ii <= 1, not = 1. For a quantum moment
matrix this is immediate (every moment is the expectation of a product of projectors).
It also holds for every feasible point of the relaxation itself, provided S contains the
identity and is closed under dropping the first letter of one party from a word (true for
every NPA level; builder.masks.suffix_closed checks it). Proof: let w = l v be in S with l
a projector and v in S (A and B letters commute, so l may be either party's first letter). The entries (v, w) and (w, w) are <v^dag l v> and <v^dag l l v>, which reduce to
the same word, so they are one group and X_vw = X_ww. X_SS is PSD, so the 2 x 2 minor on
{v, w} gives X_ww^2 = X_vw^2 <= X_vv X_ww, hence X_ww <= X_vv, and by induction on the
length X_ww <= X_11 = 1. The minor on {i, j} then gives |X_ij| <= sqrt(X_ii X_jj) <= 1.
So |y_k| <= 1 for every moment with an entry in S x S, and tr X_SS <= |S|. A group
without an entry in S x S has Y = 0 there; it contributes only if the objective uses it.
(With +-1 observables the diagonal is 1 and tr X_SS = |S|: the same formula.)

Masked rows need no extraction: Y is zero there, which only adds zero eigenvalues, and
the formula uses max(0, lambda_max) anyway. So lambda_max of the padded matrix is used.

Rounding. Every step has a proven bound (rigorous=True, the default):

  * lambda_max(Y): Rump's floating-point Cholesky test (certify.verified).
  * r_g: C - Y rounds once per entry and a group of m_g entries is summed in some order,
    so |fl(r_g) - r_g| <= gamma_{m_g} sum_g |C - Y| (Higham, Accuracy and Stability,
    Sec. 3.1 and 4.2); we use gamma_{m_g + 3} times the computed sum.
  * C itself: objective_matrices stores C_ij = fl(w_g / m_g) for the Bell coefficient w_g,
    so sum_g C_ij differs from w_g by at most u |w_g|. We add 2 u sum |C_ij|, which makes
    the bound valid for the Bell expression and not only for its rounded matrix.
  * the final sum of at most G + 4 terms: 2 gamma_{G + 8} sum |terms|, then one ulp up.

rigorous=False replaces the first item by eigvalsh + 10 n eps ||Y||_F (a LAPACK
backward-error allowance, not a proof), the rule of earlier versions.

Robustness: an instance whose dual matrix is not finite (e.g. a diverged low-precision
iterate) gets bound = +inf (trivially valid, never "settles" anything) and ok = False.
If eigvalsh fails on a finite matrix, lambda_max is replaced by the Gershgorin bound.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..builder.moment import MomentStructure
from .verified import U, gamma, gershgorin_upper, verified_lam_max

EPS = np.finfo(np.float64).eps
EIG_SAFETY = 10.0
KEYS = ("bound", "dual_value", "lam_max", "eq_residual", "correction")


@dataclass
class Certificate:
    bound: float          # certified upper bound
    dual_value: float     # uncorrected dual objective sum_fixed v_g r_g + offset
    lam_max: float        # computed lambda_max of the dual matrix Y
    eq_residual: float    # sum_free |r_k|
    correction: float     # bound - dual_value


def certify_instance(ms: MomentStructure, C: np.ndarray, offset: float, Y0: np.ndarray,
                     mask: np.ndarray | None = None, rigorous: bool = True) -> Certificate:
    """certify_batch for one instance."""
    r = _certify_chunk(ms, np.asarray(C)[None], np.array([offset], float), np.asarray(Y0)[None],
                       None if mask is None else np.asarray(mask)[None], rigorous)
    return Certificate(**{k: float(r[k][0]) for k in KEYS})


def _lam_max_ub(Y: np.ndarray, rigorous: bool = True):
    """(computed lambda_max, upper bound) for each finite, exactly symmetric (B, n, n) Y."""
    if rigorous:
        return verified_lam_max(Y)
    n = Y.shape[-1]
    fro = np.sqrt((Y * Y).sum(axis=(-2, -1)))
    lam = np.empty(Y.shape[0])
    try:
        lam = np.linalg.eigvalsh(Y)[:, -1]
    except np.linalg.LinAlgError:
        for i in range(Y.shape[0]):
            try:
                lam[i] = np.linalg.eigvalsh(Y[i])[-1]
            except np.linalg.LinAlgError:
                lam[i] = np.nan
    ub = np.where(np.isfinite(lam), lam + EIG_SAFETY * n * EPS * fro, gershgorin_upper(Y))
    return np.where(np.isfinite(lam), lam, ub), ub


def group_sums(ms: MomentStructure, A: np.ndarray) -> np.ndarray:
    """(B, n, n) -> (B, G): sum over the entries of every group."""
    B = A.shape[0]
    idx = (np.arange(B)[:, None] * ms.G + ms.cls.ravel()[None, :]).ravel()
    return np.bincount(idx, weights=A.reshape(-1), minlength=B * ms.G).reshape(B, ms.G)


def aligned_dual(ms: MomentStructure, C: np.ndarray, Y0: np.ndarray,
                 mask: np.ndarray | None = None) -> np.ndarray:
    """The matrix Y the certificate uses: symmetrized, zero outside S x S, and shifted on
    S x S so the free-group sums of C - Y are ~0. Exactly symmetric in floating point."""
    flat, free = ms.cls.ravel(), ~ms.fixed_mask
    B, n = C.shape[0], ms.n
    Y = 0.5 * (Y0 + np.swapaxes(Y0, -1, -2))
    if mask is None:
        cnt = ms.counts.astype(np.float64)
        shift = np.where(free, (group_sums(ms, C) - group_sums(ms, Y)) / cnt, 0.0)
        return Y + shift[:, flat].reshape(B, n, n)
    M = mask[:, :, None] & mask[:, None, :]
    Y = np.where(M, Y, 0.0)
    cnt = group_sums(ms, M.astype(np.float64))
    shift = np.where(free & (cnt > 0), (group_sums(ms, C) - group_sums(ms, Y))
                     / np.maximum(cnt, 1), 0.0)
    return Y + np.where(M, shift[:, flat].reshape(B, n, n), 0.0)


def check_rows(ms: MomentStructure, mask: np.ndarray | None = None, C: np.ndarray | None = None):
    """ValueError unless the row sets satisfy what the bound assumes: the identity is in, every other
    word has a parent in the set (builder.masks.suffix_closed), and every moment the objective uses
    has an entry in S x S. Without a mask the answer depends on the structure only and is cached."""
    from ..builder.masks import suffix_closed
    if mask is None:
        if not hasattr(ms, "_rows_ok"):
            ms._rows_ok = bool(suffix_closed(ms, np.ones(ms.n, bool))[0])
        ok = ms._rows_ok
    else:
        ok = suffix_closed(ms, mask).all()
    if not ok:
        raise ValueError("a row set lacks the identity or is not closed under dropping a letter; the "
                         "moment bounds of the certificate would not hold")
    if mask is not None and C is not None:
        M = mask[:, :, None] & mask[:, None, :]
        if np.any((group_sums(ms, np.abs(C)) > 0) & (group_sums(ms, M.astype(np.float64)) == 0)):
            raise ValueError("the objective uses a moment outside the masked block")


def _certify_chunk(ms: MomentStructure, C: np.ndarray, offset: np.ndarray, Y0: np.ndarray,
                   mask: np.ndarray | None = None, rigorous: bool = True) -> dict:
    """The certificate for a chunk of instances (see the module docstring).

    Non-finite instances get bound = +inf and ok = False."""
    B, n = C.shape[0], ms.n
    if mask is not None:
        check_rows(ms, mask, C)
    Y0 = np.asarray(Y0, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    offset = np.asarray(offset, dtype=np.float64)
    good = np.isfinite(Y0).all(axis=(-2, -1)) & np.isfinite(C).all(axis=(-2, -1))
    if not good.all():
        res = {k: np.full(B, np.nan) for k in KEYS}
        res["bound"][:] = np.inf
        res["correction"][:] = np.inf
        res["ok"] = good.copy()
        if good.any():
            sub = _certify_chunk(ms, C[good], offset[good], Y0[good],
                                 None if mask is None else mask[good], rigorous)
            for k in res:
                res[k][good] = sub[k]
        return res
    free = ~ms.fixed_mask
    Y = aligned_dual(ms, C, Y0, mask)
    D = C - Y
    r = group_sums(ms, D)
    dual_value = offset + (r[:, ~free] * ms.fixed_vals[~free]).sum(axis=1)
    eq_residual = np.abs(r[:, free]).sum(axis=1)
    lam, lam_ub = _lam_max_ub(Y, rigorous)
    size = float(n) if mask is None else mask.sum(axis=1).astype(np.float64)
    trace_term = size * np.maximum(0.0, lam_ub)
    # rounding of the group sums, and of C with respect to the Bell coefficients
    slack = ((group_sums(ms, np.abs(D)) * gamma(ms.counts + 3)).sum(axis=1)
             + 2 * U * np.abs(C).sum(axis=(-2, -1)))
    total = dual_value + eq_residual + trace_term + slack
    terms = (np.abs(offset) + np.abs(r[:, ~free] * ms.fixed_vals[~free]).sum(axis=1)
             + eq_residual + trace_term + slack)
    bound = np.nextafter(total + 2 * gamma(ms.G + 8) * terms, np.inf)
    return {"bound": bound, "dual_value": dual_value, "lam_max": lam,
            "eq_residual": eq_residual, "correction": bound - dual_value, "ok": np.ones(B, bool)}


def _native_bounds(ms: MomentStructure, C, offset, Y, threads):
    """native/certify.c: (bounds, settled). It runs the steps of _certify_chunk with the single test
    -Y > 0, which is all an interior-point dual needs; where that test fails settled is False and the
    general NumPy code decides. None without the kernel."""
    import ctypes

    from ..native import library
    lib = library()
    if lib is None or not len(C):
        return None
    C, Y, offset = (np.ascontiguousarray(a, dtype=np.float64) for a in (C, Y, offset))
    bound, ok = np.empty(len(C)), np.zeros(len(C), np.uint8)
    cls, fixed = np.ascontiguousarray(ms.cls, np.int32), np.ascontiguousarray(ms.fixed_mask, np.uint8)
    cnt, val = np.ascontiguousarray(ms.counts, np.float64), np.ascontiguousarray(ms.fixed_vals, np.float64)
    P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    if lib.npa_certify(len(C), ms.n, ms.G, P(cls), P(fixed), P(cnt), P(val), P(C), P(offset), P(Y), threads,
                       P(bound), P(ok)):
        return None
    return bound, ok.astype(bool)


def certified_upper(ms: MomentStructure, C: np.ndarray, offset, Y: np.ndarray, workers: int | None = None) -> np.ndarray:
    """(B,) proven upper bounds: certify_batch(...)["bound"] where only the bound is needed. The native
    code handles the usual case, certify_batch everything else."""
    check_rows(ms)
    offset = np.broadcast_to(np.asarray(offset, dtype=np.float64), (len(C),))
    r = _native_bounds(ms, C, offset, Y, workers or os.cpu_count() or 1)
    if r is None:
        return certify_batch(ms, C, offset, Y, workers=workers, chunk=256)["bound"]
    bound, ok = r
    if not ok.all():
        bound[~ok] = certify_batch(ms, C[~ok], offset[~ok], Y[~ok], workers=workers, chunk=256)["bound"]
    return bound


def certify_batch(ms: MomentStructure, C: np.ndarray, offset: np.ndarray, Y: np.ndarray,
                  workers: int | None = None, chunk: int = 1024, rigorous: bool = True,
                  mask: np.ndarray | None = None) -> dict:
    """Certify a batch: vectorized over instances, chunks spread over threads
    (NumPy's batched LAPACK calls release the GIL).

    mask: optional (B, n) bool, the rows S_i each instance uses; the bound is then an upper
    bound for the relaxation restricted to those rows (and for the quantum value).
    Returns a dict of (B,) arrays: bound, dual_value, lam_max, eq_residual, correction,
    ok (False where the dual matrix was not finite; bound = +inf there).
    """
    B = C.shape[0]
    offset = np.asarray(offset, dtype=np.float64)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (B, ms.n):
            raise ValueError(f"mask must have shape {(B, ms.n)}, got {mask.shape}")
    if mask is None:                                        # masks are checked chunk by chunk
        check_rows(ms)
    starts = list(range(0, B, chunk))
    workers = workers or min(len(starts), os.cpu_count() or 1)

    def one(i):
        sl = slice(i, i + chunk)
        return _certify_chunk(ms, C[sl], offset[sl], Y[sl], None if mask is None else mask[sl],
                              rigorous)

    if workers <= 1 or len(starts) == 1:
        parts = [one(i) for i in starts]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(one, starts))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
