r"""Decisions from proven intervals, with every comparison rounded outward (FP64).

A Bell expression c has the local bound L = max_d c.d and the local range R = L - min_d c.d over the
deterministic points d. Two different questions are asked about its quantum value q in [lo, up]:

  settled     is the interval narrower than delta R ?            (is q known well enough)
  advantage   is q above, or not above, L + delta R ?            (does q beat local models by that much)

An interval can answer one and not the other. L and R are themselves computed, so both are enclosed:
the entries of d are 0 or 1, hence |fl(c.d) - c.d| <= gamma_K ||c||_1 for K terms, and 4 gamma_{K+2}
||c||_1 also covers the rounding of the norm. "Yes" answers use the end of each enclosure that makes
them harder, so they hold for the exact numbers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .verified import U, gamma

up = lambda x: np.nextafter(x, np.inf)
down = lambda x: np.nextafter(x, -np.inf)


@dataclass
class LocalRange:
    """Enclosures, all (B,): local bound in [lo, hi], tolerance delta R in [eps_lo, eps_hi]."""
    lo: np.ndarray
    hi: np.ndarray
    eps_lo: np.ndarray
    eps_hi: np.ndarray

    def __getitem__(self, i):
        return LocalRange(self.lo[i], self.hi[i], self.eps_lo[i], self.eps_hi[i])

    def settled(self, lower, upper):
        """True only where upper - lower <= delta R is proven."""
        lower, upper = np.asarray(lower), np.asarray(upper)
        return (up(upper - lower) <= self.eps_lo) | ((upper == lower) & (self.eps_lo >= 0))

    def advantage(self, lower, upper):
        """+1: the value exceeds L + delta R (proven), -1: it does not (proven), 0: undecided."""
        yes = np.asarray(lower) > up(self.hi + self.eps_hi)
        no = np.asarray(upper) <= down(self.lo + self.eps_lo)
        return np.where(yes, 1, np.where(no, -1, 0)).astype(np.int8)


def local_range(cg: np.ndarray, points: np.ndarray, delta: float = 1e-4) -> LocalRange:
    """cg (B, K) coefficients, points (N, K) deterministic points with entries 0 and 1."""
    cg = np.atleast_2d(np.asarray(cg, dtype=np.float64))
    v = cg @ points.T
    r = up(4 * gamma(cg.shape[1] + 2) * np.abs(cg).sum(axis=1))
    top, bot = v.max(axis=1), v.min(axis=1)
    lo, hi = down(top - r), up(top + r)
    # delta is a decimal number: its double is within a relative U of it
    eps_lo = down(down(lo - up(bot + r)) * (delta * (1 - 4 * U)))
    eps_hi = up(up(hi - down(bot - r)) * (delta * (1 + 4 * U)))
    flat = (cg[:, 1:] == 0).all(axis=1)              # a constant: everything is exact
    if flat.any():
        lo[flat] = hi[flat] = cg[flat, 0]
        eps_lo[flat] = eps_hi[flat] = 0.0
    bad = ~np.isfinite(v).all(axis=1)                # nothing is decided for these
    lo[bad], hi[bad], eps_lo[bad], eps_hi[bad] = -np.inf, np.inf, -np.inf, np.inf
    return LocalRange(lo, hi, eps_lo, eps_hi)


def compare(lo1, up1, lo2, up2, rng: LocalRange):
    """Two relaxation values given as intervals, the first one the weaker relaxation:
    -1: equal within delta R (proven), +1: further apart (proven), 0: undecided."""
    close = up(np.asarray(up1) - lo2) <= rng.eps_lo
    apart = down(np.asarray(lo1) - up2) > rng.eps_hi
    return np.where(close, -1, np.where(apart, 1, 0)).astype(np.int8)
