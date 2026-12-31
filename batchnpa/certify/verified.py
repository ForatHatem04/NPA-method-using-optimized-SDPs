r"""Verified upper bounds on lambda_max of symmetric FP64 matrices (Rump's Cholesky test).

Source: S. M. Rump, "Verification of positive definiteness", BIT 46 (2006) 433-452,
Theorem 2.3, Corollary 2.4, Lemma 2.5 and bound I of Section 3. With eps = 2^-53,
eta = 2^-1074 (we use 2^-1022, valid also in flush-to-zero mode) and gamma_k = k eps / (1 - k eps):

  Theorem 2.3. If the floating-point Cholesky decomposition of a symmetric A in F^(n x n)
  runs to completion, then lambda_min(A) > -||Delta(A)||_2, and (bound I)

      ||Delta(A)||_2 <= gamma_{n+1} / (1 - gamma_{n+1}) tr(A) + n M eta,
      M = 3 (2 n + max_i a_ii).

  Corollary 2.4. Let c >= ||Delta(A)||_2 and let A~ equal A off the diagonal, with
  a~_ii <= a_ii - c. If the floating-point Cholesky decomposition of A~ runs to
  completion, A is positive definite.

To bound lambda_max(Y) we take A = mu I - Y for a floating-point mu. A need not be
representable: the proof only uses A~ in F and the *exact* inequality
a~_ii <= mu - y_ii - c, since then lambda_min(A) = c + lambda_min(A~ + D) with D >= 0,
which is >= c + lambda_min(A~) > c - ||Delta(A~)||_2 >= 0. Lemma 2.5 gives the exact
inequality without directed rounding: fl(d - phi |d|) <= a - b for d = fl(a - b) and
phi = eps (1 + 2 eps). Success proves lambda_max(Y) < mu.

The theorem holds for every order of evaluation, so LAPACK's blocked dpotrf (and fused
multiply-adds, which round less) are covered. Some BLAS kernels multiply by a rounded
reciprocal pivot instead of dividing: one more rounding in each r_ij. We use
gamma_{n+3} in place of gamma_{n+1}, which covers that variant too. Not covered: BLAS
with Strassen-like products (none is used for matrices of these sizes).

mu starts at the computed lambda_max plus 2.5 c (c is about n^2 eps ||Y||, i.e. a few
1e-14 to 1e-13 relative for n <= 88) and the margin grows 4x after a failure. After
``attempts`` failures, or if eigvalsh fails, the Gershgorin bound max_i sum_j |y_ij| is
used: also a proven bound, only looser.
"""
from __future__ import annotations

import numpy as np

U = 2.0 ** -53          # unit roundoff (Rump's eps)
ETA = 2.0 ** -1022      # underflow unit; Rump's is 2^-1074, this also covers flush-to-zero
PHI = U * (1 + 2 * U)   # Lemma 2.5


def gamma(k):
    """gamma_k = k u / (1 - k u) (k may be an array)."""
    return k * U / (1 - k * U)


def gershgorin_upper(Y: np.ndarray) -> np.ndarray:
    """max_i sum_j |y_ij| >= lambda_max for each symmetric (B, n, n) Y, rounded up."""
    n = Y.shape[-1]
    return np.nextafter(np.abs(Y).sum(axis=-1).max(axis=-1) * (1 + 4 * n * U), np.inf)


def _cholesky_completes(A: np.ndarray) -> np.ndarray:
    """(B,) bool: the floating-point Cholesky decomposition of A[b] runs to completion.
    One stacked LAPACK call; only if it reports a failure is the stack bisected."""
    B = A.shape[0]
    if B == 0:
        return np.zeros(0, bool)
    try:
        L = np.linalg.cholesky(A)
        return np.isfinite(np.diagonal(L, axis1=-2, axis2=-1)).all(axis=-1)
    except np.linalg.LinAlgError:
        if B == 1:
            return np.zeros(1, bool)
        h = B // 2
        return np.concatenate([_cholesky_completes(A[:h]), _cholesky_completes(A[h:])])


def _eigvalsh_max(Y: np.ndarray) -> np.ndarray:
    """Computed lambda_max (not a bound); nan where LAPACK does not converge."""
    try:
        return np.linalg.eigvalsh(Y)[:, -1]
    except np.linalg.LinAlgError:
        out = np.full(Y.shape[0], np.nan)
        for i in range(Y.shape[0]):
            try:
                out[i] = np.linalg.eigvalsh(Y[i])[-1]
            except np.linalg.LinAlgError:
                pass
        return out


def below(Y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """(B,) bool: True where lambda_max(Y[b]) < mu[b] is proven (Corollary 2.4)."""
    B, n = Y.shape[0], Y.shape[-1]
    diag = np.diagonal(Y, axis1=-2, axis2=-1)
    d = mu[:, None] - diag
    d_up = d + PHI * np.abs(d)                       # >= mu - y_ii
    d = d - PHI * np.abs(d)                          # <= mu - y_ii
    # c >= ||Delta(A~)||_2: tr(A~) <= sum d_up, whose computed value is within gamma_n
    g = gamma(n + 3)
    tr = np.maximum(d_up, 0).sum(axis=1) * (1 + 4 * n * U)
    M = 3 * (2 * n + np.maximum(d_up.max(axis=1), 0))
    c = (g / (1 - g) * tr) * (1 + 8 * U) + np.ceil(n * M * (1 + 8 * U)) * ETA
    dt = d - c[:, None]
    dt = dt - PHI * np.abs(dt)                       # <= mu - y_ii - c
    ok = (dt > 0).all(axis=1) & np.isfinite(mu)
    if ok.any():
        A = -Y[ok]
        i = np.arange(n)
        A[:, i, i] = dt[ok]
        ok[ok] = _cholesky_completes(A)
    return ok


def verified_lam_max(Y: np.ndarray, attempts: int = 10):
    """(computed lambda_max, proven upper bound) for each symmetric (B, n, n) FP64 Y.

    Y must be exactly symmetric (ValueError otherwise). Non-finite Y gives (nan, inf)."""
    Y = np.asarray(Y, dtype=np.float64)
    B, n = Y.shape[0], Y.shape[-1]
    lam, ub = np.full(B, np.nan), np.full(B, np.inf)
    good = np.isfinite(Y).all(axis=(-2, -1))
    if not good.any():
        return lam, ub
    Yg = Y if good.all() else Y[good]
    if not np.array_equal(Yg, np.swapaxes(Yg, -1, -2)):
        raise ValueError("verified_lam_max needs exactly symmetric matrices")
    lg = _eigvalsh_max(Yg)
    bound = gershgorin_upper(Yg)
    # starting margin: 2.5 c for A = lam I - Y, plus an allowance for eigvalsh itself
    g = gamma(n + 3)
    scale = np.maximum(bound, np.finfo(float).tiny / U)
    tr = np.maximum(n * lg - np.trace(Yg, axis1=-2, axis2=-1), 0)
    margin = 2.5 * g * tr + 8 * U * scale
    todo = np.flatnonzero(np.isfinite(lg))
    for _ in range(attempts):
        if todo.size == 0:
            break
        mu = lg[todo] + margin[todo]
        ok = below(Yg[todo], mu)
        bound[todo[ok]] = np.minimum(bound[todo[ok]], mu[ok])   # both are proven
        todo = todo[~ok]
        margin[todo] *= 4
    lam[good], ub[good] = np.where(np.isfinite(lg), lg, bound), bound
    return lam, ub
