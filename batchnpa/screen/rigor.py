r"""Rigorous eigenvalue bounds and rounding helpers for the screening rules (FP64).

The eigenvalue bounds are the verified floating-point Cholesky test of
batchnpa.certify.verified (Rump, BIT 46, 2006), applied to X or -X.
"""
from __future__ import annotations

import numpy as np

from ..certify.verified import gamma, verified_lam_max


def lam_max_upper(Y: np.ndarray, **kw) -> np.ndarray:
    """Proven upper bounds on lambda_max of each exactly symmetric (B, n, n) FP64 matrix
    (+inf for non-finite input)."""
    return verified_lam_max(Y, **kw)[1]


def lam_min_lower(X: np.ndarray, **kw) -> np.ndarray:
    """Proven lower bounds on lambda_min of each exactly symmetric (B, n, n) FP64 matrix
    (-inf for non-finite input)."""
    return -lam_max_upper(-np.asarray(X, dtype=np.float64), **kw)


def dot_err(a_abs_b_abs: np.ndarray, k: int) -> np.ndarray:
    """Error bound gamma_k * sum |a_i||b_i| of a floating-point dot product of length k."""
    return gamma(k) * a_abs_b_abs


def round_up(x: np.ndarray) -> np.ndarray:
    """Next float toward +inf (one ulp up), to absorb the final rounding."""
    return np.nextafter(x, np.inf)


def round_down(x: np.ndarray) -> np.ndarray:
    return np.nextafter(x, -np.inf)
