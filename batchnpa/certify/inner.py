r"""Proven lower bounds on a relaxation's value from approximate moment vectors (FP64).

Given one number per moment group, X_SS is affine-feasible exactly (one stored value per
group). If the verified Cholesky test proves X_SS PSD, its objective value is a lower bound
on beta_S. Otherwise it is mixed with a strictly feasible Gamma0: with
lambda_min(X_SS) >= lam < 0 and lambda_min(Gamma0) >= mu > 0 (inherited by every principal
submatrix), (1 - t) X + t Gamma0 is PSD for t >= -lam / (mu - lam).
"""
from __future__ import annotations

import numpy as np

from ..builder.moment import MomentStructure
from .verified import U, gamma, verified_lam_max


def certify_lower(ms: MomentStructure, w: np.ndarray, offset: np.ndarray, y: np.ndarray,
                  G0: np.ndarray, mu: float, mask: np.ndarray | None = None) -> np.ndarray:
    """(B,) proven lower bounds.

    w: (B, G) or (G,) Bell coefficients per group (exact; 0 on fixed groups), y: (B, G)
    moments (fixed groups are reset), G0, mu: screen.geometry.interior_point(ms),
    mask: optional (B, n) row masks; w must vanish on groups without an entry in S x S."""
    y = np.where(ms.fixed_mask, ms.fixed_vals, np.atleast_2d(y))
    B, n = len(y), ms.n
    w = np.broadcast_to(np.atleast_2d(w), (B, ms.G))
    offset = np.broadcast_to(np.asarray(offset, dtype=np.float64), (B,))
    g0 = np.zeros(ms.G)
    g0[ms.cls.ravel()] = G0.ravel()
    X = y[:, ms.cls.ravel()].reshape(B, n, n)
    if mask is not None:                                 # pad with an identity block:
        X = np.where(mask[:, :, None] & mask[:, None, :], X, 0.0)     # lambda_min becomes
        d = np.arange(n)                                 # min(lambda_min(X_SS), 1)
        X[:, d, d] = np.where(mask, X[:, d, d], 1.0)
    ok = np.isfinite(X).all(axis=(1, 2))
    lam = -verified_lam_max(-np.where(ok[:, None, None], X, 0.0))[1]
    t = np.where(lam >= 0, 0.0, -lam / (mu - lam) * (1 + 16 * U))
    t = np.where(ok, np.minimum(1.0, t), 1.0)
    y = np.where(ok[:, None], y, g0)
    # the value of the exact point (1 - t) X + t Gamma0, evaluated in floating point
    v, v0 = (w * y).sum(axis=1), w @ g0
    size = (np.abs(w) * np.abs(y)).sum(axis=1) + np.abs(w) @ np.abs(g0) + np.abs(offset)
    val = offset + (1 - t) * v + t * v0
    return np.nextafter(val - 4 * gamma(ms.G + 8) * size, -np.inf)
