"""Exact rational checks (fractions, no floating point) for single row sets.

Floating-point solvers propose the numbers; everything that decides a comparison here is
integer or rational arithmetic, so the results can be re-checked by any other program.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from ..builder.moment import MomentStructure
from ..hierarchy import SCALE, bell_weights, coefficients, verify


def positive_definite(X) -> bool:
    """Exact LDL^T test of a symmetric matrix of Fractions: PD iff every pivot is > 0."""
    A = [list(r) for r in X]
    n = len(A)
    for k in range(n):
        if A[k][k] <= 0:
            return False
        for i in range(k + 1, n):
            f = A[i][k] / A[k][k]
            if f:
                for j in range(k + 1, i + 1):
                    A[i][j] -= f * A[j][k]
        for i in range(k + 1, n):                 # keep the trailing block symmetric
            for j in range(i + 1, n):
                A[i][j] = A[j][i]
    return True


def lower_bound(ms: MomentStructure, cg: np.ndarray, y: np.ndarray, rows,
                bits: int = 44) -> Fraction:
    """Exact value of a feasible point: the moments y rounded to multiples of 2^-bits, if
    X_SS is positive definite in exact arithmetic (ValueError otherwise)."""
    m = [Fraction(int(v)) if f else Fraction(int(round(float(t) * 2 ** bits)), 2 ** bits)
         for v, f, t in zip(ms.fixed_vals, ms.fixed_mask, y)]
    X = [[m[ms.cls[i, j]] for j in rows] for i in rows]
    if not positive_definite(X):
        raise ValueError("the rounded moment matrix is not positive definite")
    w = bell_weights(ms, cg)
    return sum((Fraction(int(c)) * v for c, v in zip(w, m)), Fraction(0))


def upper_bound(ms: MomentStructure, cg: np.ndarray, Y: np.ndarray) -> Fraction:
    """Exact upper bound from a dual matrix Y <= 0 (hierarchy.verify with an integer factor
    of -Y). Y may vanish outside S x S: the bound then holds for the row set S."""
    e, V = np.linalg.eigh(-0.5 * (Y + Y.T))
    L = np.rint(V * np.sqrt(np.maximum(e, 0.0)) * SCALE).astype(np.int64)
    rows = np.flatnonzero(np.abs(Y).sum(axis=1) == 0)
    L[rows] = 0
    _, joint = coefficients(ms)
    num, den = verify(ms, bell_weights(ms, cg), joint, {
        "scale": SCALE, "psd_factor": L.tolist(), "probability_multipliers": [0] * len(joint)})
    return Fraction(num, den)
