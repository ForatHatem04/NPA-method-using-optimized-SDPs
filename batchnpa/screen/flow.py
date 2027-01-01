r"""Upper bounds in closed form: when the best local strategy is also the best no-signalling box.

Scenario 3322, objective c in Collins-Gisin form: c_0 + u.<P> + v.<Q> + sum C_ij <P_i Q_j>, best
deterministic point (x, y). Let D_i = x_i + s_i P_i with s_i = 1 - 2 x_i be the projector on "Alice's
answer i differs from x_i", E_j the same for Bob with t_j. Then, as an identity between operators,

    L - c = sum a_i D_i + sum b_j E_j - sum c_ij D_i E_j,
    a = -s (u + C y),   b = -t (v + C^T x),   c_ij = s_i C_ij t_j,

and a, b >= 0 because a single changed answer cannot beat the best point. If every positive c_ij can be
split as f_ij + g_ij with f, g >= 0, row sums of f at most a and column sums of g at most b, then

    L - c = sum a'_i D_i + sum b'_j E_j
            + sum [ (-c_ij)_+ D_i E_j + f_ij D_i (1 - E_j) + g_ij (1 - D_i) E_j ],

a combination of 33 commuting-product projectors with weights >= 0. Their expectations are >= 0 for every
quantum state (and at every NPA level from 1+AB on, where each is a square of a row combination), so the
quantum value is L: no semidefinite program is needed. The split is a transport problem between three
rows and three columns; the greedy choice below, as much as the cuts allow edge by edge, finds one
whenever one exists. That happens exactly when no no-signalling box beats L. So a miss says nothing about
quantum advantage: those objectives go to the solver.

The proof in floating point needs no matrix either. For ANY weights w_r >= 0 let
q = c + sum_r w_r T_r, T_r the coefficients of projector r (integers) in the 16 monomials. Then
c.<M> = q.<M> - sum w_r <T_r> <= q_0 + sum_{k>=1} max(q_k, 0) since 0 <= <M_k> <= 1. The code evaluates
that with a bound on its rounding, and a caller compares it with a proven local value.
"""
from __future__ import annotations

import ctypes
import os

import numpy as np

from ..builder import I3322_SCENARIO, deterministic_points
from ..certify.verified import U


def _transport(a, b, c):
    """Greedy split of c+ (B, 3, 3): f with row sums <= a, column sums of c+ - f <= b where possible."""
    h = np.maximum(c, 0)
    r, d, f = np.maximum(a, 0), np.maximum(h.sum(1) - np.maximum(b, 0), 0), np.zeros_like(c)
    for i in range(3):
        p, q = (i + 1) % 3, (i + 2) % 3
        for j in range(3):
            k, l = (j + 1) % 3, (j + 2) % 3
            z = np.minimum(np.minimum(r[:, i], d[:, j]), h[:, i, j])
            for J in ([k], [l], [k, l]):                    # cuts through the columns still to be served
                H = h[:, :, J].sum(2)
                z = np.minimum(z, r[:, i] - d[:, J].sum(1) + np.minimum(r[:, p], H[:, p])
                               + np.minimum(r[:, q], H[:, q]))
            z = np.maximum(z, 0)
            f[:, i, j] = z
            r[:, i] -= z
            d[:, j] -= z
            h[:, i, j] = 0
    return f


def weights(cg: np.ndarray):
    """(vertex index (B,), weights (B, 33)) in the order D, E, D E, D (1 - E), (1 - D) E. All >= 0."""
    cg = np.atleast_2d(cg)
    D = deterministic_points(I3322_SCENARIO)
    best = (cg @ D.T).argmax(1)
    x, y = D[best, 1:4], D[best, 4:7]
    s, t = 1 - 2 * x, 1 - 2 * y
    C = cg[:, 7:].reshape(-1, 3, 3)
    a = -s * (cg[:, 1:4] + (C @ y[:, :, None])[:, :, 0])
    b = -t * (cg[:, 4:7] + (x[:, None] @ C)[:, 0])
    c = s[:, :, None] * C * t[:, None]
    f = _transport(a, b, c)
    g = np.maximum(np.maximum(c, 0) - f, 0)
    w = [np.maximum(a - f.sum(2), 0), np.maximum(b - g.sum(1), 0), np.maximum(-c, 0).reshape(-1, 9),
         f.reshape(-1, 9), g.reshape(-1, 9)]
    return best, np.concatenate(w, axis=1)


def projector_rows() -> np.ndarray:
    """(64, 33, 16) integers: each projector as a combination of the monomials 1, P_i, Q_j, P_i Q_j, for
    every deterministic point. The same vectors are the rows whose squares they are at level 1+AB."""
    D = deterministic_points(I3322_SCENARIO)
    x, y = D[:, 1:4], D[:, 4:7]
    out = np.zeros((len(D), 33, 16))
    for v in range(len(D)):
        A, B = np.zeros((3, 4)), np.zeros((3, 4))           # over (1, P_0..2) and (1, Q_0..2)
        A[:, 0], B[:, 0] = x[v], y[v]
        A[range(3), range(1, 4)], B[range(3), range(1, 4)] = 1 - 2 * x[v], 1 - 2 * y[v]
        one = np.array([1.0, 0, 0, 0])
        pairs = [(A[i], one) for i in range(3)] + [(one, B[j]) for j in range(3)]
        for L, R in ((lambda p: p, lambda q: q), (lambda p: p, lambda q: one - q), (lambda p: one - p, lambda q: q)):
            pairs += [(L(A[i]), R(B[j])) for i in range(3) for j in range(3)]
        for r, (p, q) in enumerate(pairs):
            m = np.outer(p, q)
            out[v, r] = np.concatenate([m[:1, 0], m[1:, 0], m[0, 1:], m[1:, 1:].ravel()])
    return out


def upper_numpy(cg: np.ndarray) -> np.ndarray:
    """Reference implementation of ``upper``."""
    cg = np.atleast_2d(np.asarray(cg, dtype=np.float64))
    out = np.full(len(cg), np.inf)
    ok = np.isfinite(cg).all(1)
    best, w = weights(cg[ok])
    q = cg[ok] + np.einsum("br,brk->bk", w, projector_rows()[best])
    size = np.abs(cg[ok]).sum(1) + 8 * w.sum(1)
    out[ok] = np.nextafter(q[:, 0] + np.maximum(q[:, 1:], 0).sum(1) + 4 * (128 * U) * size, np.inf)
    return out


def dual_matrix(ms, cg: np.ndarray) -> np.ndarray:
    """The same certificate as a dual matrix Y <= 0 of the moment problem ``ms`` (1+AB or higher), for the
    general checker certify.certify_batch: Y = -sum_r w_r T_r T_r^T on the 16 rows of 1+AB."""
    from ..builder import cg_words
    best, w = weights(cg)
    T = projector_rows()[best]
    rows = [ms.words.index(q) for q in cg_words(I3322_SCENARIO)]
    Y = np.zeros((len(T), ms.n, ms.n))
    Y[:, np.ix_(rows, rows)[0], np.ix_(rows, rows)[1]] = -np.einsum("br,bri,brj->bij", w, T, T)
    return Y


def upper(cg: np.ndarray, threads: int | None = None) -> np.ndarray:
    """(B,) proven upper bounds on the quantum value of 3322 objectives (B, 16). They equal the local
    bound up to rounding where the transport exists, and are valid but useless elsewhere."""
    from ..native import library
    lib = library()
    cg = np.ascontiguousarray(np.atleast_2d(cg), dtype=np.float64)
    if cg.shape[1] != 16:
        raise ValueError("closed-form bounds are implemented for scenario 3322 (16 coefficients)")
    if lib is None:
        return upper_numpy(cg)
    out = np.empty(len(cg))
    P = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    lib.npa_flow_3322(ctypes.c_long(len(cg)), P(cg), threads or os.cpu_count() or 1, P(out))
    return out
