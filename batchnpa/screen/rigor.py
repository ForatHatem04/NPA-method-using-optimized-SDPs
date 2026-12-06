r"""Rigorous eigenvalue bounds by floating-point Cholesky (FP64).

If Cholesky of a symmetric n x n matrix M completes with lower factor L, then
L L^T = M + E with |E| <= gamma_{n+1} |L| |L^T| entrywise (Higham, Thm 10.3), so
M + E is PSD and lambda_min(M) >= -||E||_2 >= -max_i (|L| |L^T| 1)_i gamma_{n+1}
(a symmetric non-negative matrix's 2-norm is at most its largest row sum).

lambda_min(X) >= s - ||E||_2 - (rounding of the n diagonal subtractions X_ii - s)
whenever Cholesky of X - s I succeeds. s starts a little below the computed
lambda_min and moves down until Cholesky succeeds.
"""
from __future__ import annotations

import numpy as np

from .geometry import U, gamma


def lam_min_lower(X: np.ndarray, rel_shift: float = 1e-10, tries: int = 12) -> np.ndarray:
    """Rigorous lower bounds on lambda_min of each symmetric (B, n, n) FP64 matrix.
    Returns -inf where no bound was found (non-finite input)."""
    X = np.asarray(X, dtype=np.float64)
    B, n = X.shape[0], X.shape[-1]
    out = np.full(B, -np.inf)
    good = np.isfinite(X).all(axis=(1, 2))
    if not good.any():
        return out
    Xg = X[good]
    scale = np.maximum(np.abs(Xg).sum(axis=2).max(axis=1), np.finfo(float).tiny)  # >= ||X||_2
    lam = np.linalg.eigvalsh(Xg)[:, 0]
    shift = rel_shift * scale
    res = np.full(len(Xg), -np.inf)
    todo = np.arange(len(Xg))
    eye = np.eye(n)
    for _ in range(tries):
        if todo.size == 0:
            break
        s = lam[todo] - shift[todo]
        M = Xg[todo] - s[:, None, None] * eye
        fail = []
        for k, idx in enumerate(todo):
            try:
                L = np.linalg.cholesky(M[k])
            except np.linalg.LinAlgError:
                fail.append(idx)
                continue
            absL = np.abs(L)
            E = gamma(n + 1) * (absL @ absL.T).sum(axis=1).max()
            diag = U * np.abs(np.diag(M[k])).max()          # rounding of X_ii - s
            res[idx] = s[k] - E - diag
        todo = np.array(fail, dtype=int)
        shift[todo] *= 10.0
    out[np.flatnonzero(good)] = res
    return out


def lam_max_upper(Y: np.ndarray, **kw) -> np.ndarray:
    """Rigorous upper bounds on lambda_max of each symmetric (B, n, n) FP64 matrix."""
    return -lam_min_lower(-np.asarray(Y, dtype=np.float64), **kw)


def dot_err(a_abs_b_abs: np.ndarray, k: int) -> np.ndarray:
    """Error bound gamma_k * sum |a_i||b_i| of a floating-point dot product of length k."""
    return gamma(k) * a_abs_b_abs


def round_up(x: np.ndarray) -> np.ndarray:
    """Next float toward +inf (one ulp up), to absorb the final rounding."""
    return np.nextafter(x, np.inf)


def round_down(x: np.ndarray) -> np.ndarray:
    return np.nextafter(x, -np.inf)
