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


def complex_strategy(Psi: np.ndarray, A: np.ndarray, B: np.ndarray, bits: int = STATE_BITS) -> list:
    """[state, M_0 .. M_5], each as [real, imaginary] nested lists of integers over 2^bits, from any state
    matrix and observables. The observables are scaled down first, by enough that the rounded ones are
    contractions again: rounding moves M^2 by at most about d^1.5 2^bits in a row sum."""
    d = len(Psi)
    one = 2 ** bits
    room = one - 8 * int(np.ceil(d ** 1.5)) - 2 - int(one * 1e-13 * d)
    M = np.concatenate([A, B])
    M = 0.5 * (M + np.conj(np.swapaxes(M, 1, 2)))
    parts = lambda Z, s: [np.rint(np.real(Z) * s).astype(np.int64).tolist(), np.rint(np.imag(Z) * s).astype(np.int64).tolist()]
    return [parts(Psi / np.linalg.norm(Psi), one)] + [parts(m, room) for m in M]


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
