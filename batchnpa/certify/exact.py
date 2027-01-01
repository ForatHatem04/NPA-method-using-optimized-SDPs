r"""Integer witnesses: certificates that a short program can check without floating point.

A proposed strategy or dual matrix is rounded to integers so that the *rounded* object is again an exact
strategy or an exact bound. Nothing about the floating-point original needs to be trusted; the checkers
are proofs/verify_tail.py and proofs/verify_core.py, which do not import this package.

Lower end. A state sum_i p_i |ii> with integer amplitudes p, and six real symmetric integer matrices M
with b^-2 M^2 of norm <= 1 (b = 2^42; proven by the largest absolute row sum of M^2): the effects are
(1 + M / b) / 2. Entries are scaled by b - 2^13 before rounding, which leaves room for the rounding.

Upper end. An integer matrix F stands for the positive semidefinite F F^T / f^2, f = 2^44. For every
moment matrix X, <c, X> <= <c, X> + <F F^T / f^2, X>; adding up the coefficients of each moment gives
its identity coefficient plus the absolute values of all others, because every moment lies in [-1, 1].
"""
from __future__ import annotations

import numpy as np

from ..builder.moment import MomentStructure
from .bounds import aligned_dual

STATE_BITS, FACTOR_BITS, MARGIN = 42, 44, 1 << 13


def strategy(P: np.ndarray, A: np.ndarray, B: np.ndarray):
    """(p (d,), M (6, d, d)) int64 from a diagonal real state and real observables."""
    p = np.diagonal(P).copy()
    if not np.array_equal(P, np.diag(p)) or np.iscomplexobj(A) or np.iscomplexobj(B):
        raise ValueError("exact witnesses need a diagonal real state and real observables")
    M = np.concatenate([A, B])
    M = 0.5 * (M + M.transpose(0, 2, 1))
    return (np.rint(p * 2.0 ** STATE_BITS).astype(np.int64),
            np.rint(M * (2 ** STATE_BITS - MARGIN)).astype(np.int64))


def factor(ms: MomentStructure, C: np.ndarray, Y: np.ndarray, mask=None, bits: int = FACTOR_BITS) -> np.ndarray:
    """(n, n) int64 F with F F^T / 4^bits close to minus the aligned dual of one instance; rows outside
    the mask are zero, so the bound then holds for that row set."""
    Y = aligned_dual(ms, C[None], Y[None], None if mask is None else mask[None])[0]
    e, V = np.linalg.eigh(-Y)
    F = np.rint(V * np.sqrt(e.clip(0)) * 2.0 ** bits).astype(np.int64)
    if mask is not None:
        F[~mask] = 0
    return F


def rationals(cg: np.ndarray) -> np.ndarray:
    """The CG coefficients (doubles) as exact integers over a common denominator, as strings: numerators,
    then the denominator."""
    q = [float(x).as_integer_ratio() for x in cg]
    h = max(d for _, d in q)                               # powers of two: the largest is a common one
    return np.array([str(a * (h // d)) for a, d in q] + [str(h)])


def row_names(ms: MomentStructure) -> np.ndarray:
    """Rows as words like 'A0A2B1' ('' for the identity)."""
    return np.array(["".join("AB"[p] + str(x) for p, x, _ in w) for w in ms.words])
