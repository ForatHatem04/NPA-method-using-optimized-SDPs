"""Exact dual feasibility and a feasible vector strategy for 2-by-2 correlators."""

from dataclasses import dataclass
from fractions import Fraction
from math import isqrt

import numpy as np


def _rational(value):
    # Inputs represent the supplied binary floating-point coefficients.
    return Fraction.from_float(float(value))


def dual_feasible(half_weights, diagonal):
    """Check diag(y) - C >= 0 by an exact two-by-two Schur complement."""
    a, b, c, d = diagonal
    off = Fraction(0)
    for pivot, (left, right) in zip((a, b), half_weights, strict=True):
        if pivot < 0:
            return False
        if pivot == 0:
            if left or right:
                return False
            continue
        c -= left * left / pivot
        d -= right * right / pivot
        off -= left * right / pivot
    return c >= 0 and d >= 0 and c * d >= off * off


def _sqrt_lower(value):
    scale = 1 << 56
    return Fraction(isqrt(value.numerator * scale**2 // value.denominator), scale)


def strategy_lower(half, t):
    """Certified score for Alice unit vectors of overlap t and optimal Bob vectors."""
    if abs(t) > 1:
        raise ValueError("Alice overlap must be between -1 and 1")
    lower = Fraction(0)
    for left, right in zip(*half):
        a, b = 2 * left, 2 * right
        lower += _sqrt_lower(a * a + b * b + 2 * a * b * t)
    return lower


@dataclass(frozen=True)
class Certificate:
    lower: Fraction
    upper: Fraction
    dual_diagonal: tuple
    alice_overlap: Fraction


def certify(weights, dual_diagonal, alice_overlap):
    """Enclose the optimum for the given binary64-or-narrower real coefficients."""
    weights = np.asarray(weights, dtype=np.float64)
    dual_diagonal = np.asarray(dual_diagonal, dtype=np.float64)
    if weights.shape != (2, 2) or dual_diagonal.shape != (4,):
        raise ValueError("expected coefficients of shape (2, 2) and four dual entries")
    if not np.isfinite(weights).all():
        raise ValueError("Bell coefficients must be finite")
    half = [[_rational(w) / 2 for w in row] for row in weights]
    # The row sums of |C| always provide a diagonally dominant feasible slack.
    rows = [*half, *zip(*half)]
    best = tuple(sum(map(abs, row)) for row in rows)
    if np.isfinite(dual_diagonal).all():
        candidate = tuple(map(_rational, dual_diagonal))
        shift = Fraction(0)
        scale = max(map(abs, (*candidate, *best)))
        while sum(candidate) + 4 * shift < sum(best):
            repaired = tuple(y + shift for y in candidate)
            if dual_feasible(half, repaired):
                best = repaired
                break
            shift = 2 * shift if shift else scale / (1 << 24)

    t = (
        _rational(np.clip(alice_overlap, -1, 1))
        if np.isfinite(alice_overlap)
        else Fraction(0)
    )
    return Certificate(strategy_lower(half, t), sum(best), best, t)
