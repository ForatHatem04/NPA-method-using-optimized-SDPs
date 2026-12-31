r"""One small NPA relaxation at a time, solved directly by Clarabel, with proven bounds.

The relaxation on the row set S is solved in moment form: the variables are the free
moments that occur in S x S and the PSD cone has size |S|, so nothing of the template is
carried along. The interior-point result is only a proposal:

  upper  the dual matrix goes through certify_batch(mask=S);
  lower  the moments define X_SS exactly (one stored number per group). X_SS is mixed with
         a strictly feasible Gamma0 until PSD-ness is proven (Lemma 5 in screen.library),
         and the objective is evaluated with a rounding bound.

So lower <= beta_S <= upper holds whatever the solver returned.
"""
from __future__ import annotations

import numpy as np

from ..builder.moment import MomentStructure
from ..builder.objectives import cg_group_map, objective_matrices
from ..certify.bounds import certify_batch
from ..certify.verified import U, gamma, verified_lam_max


class SubsetSolver:
    """Solves the relaxations of one Bell expression on many row sets of a template."""

    def __init__(self, ms: MomentStructure, cg: np.ndarray, tol: float = 1e-9):
        from ..screen.geometry import interior_point
        self.ms, self.tol = ms, tol
        self.C, self.offset = objective_matrices(ms, cg)
        self.w = (np.atleast_2d(np.asarray(cg, float)) @ cg_group_map(ms))[0]   # exact
        self.G0, self.mu = interior_point(ms)
        self.g0 = np.zeros(ms.G)
        self.g0[ms.cls.ravel()] = self.G0.ravel()

    def _solve(self, rows: np.ndarray):
        """(moment vector (G,), dual (n, n), iterations, status) for one row set."""
        import clarabel
        import scipy.sparse as sp
        ms, n = self.ms, len(rows)
        cls = ms.cls[np.ix_(rows, rows)]
        j, i = np.tril_indices(n)                       # column-major upper triangle (i <= j)
        g = cls[i, j]
        s = np.where(i == j, 1.0, np.sqrt(2.0))
        free = ~ms.fixed_mask[g]
        ids = np.unique(g[free])
        col = np.searchsorted(ids, g[free])
        A = sp.csc_matrix((-s[free], (np.flatnonzero(free), col)), (len(g), len(ids)))
        b = np.where(free, 0.0, s * ms.fixed_vals[g])
        st = clarabel.DefaultSettings()
        st.verbose, st.max_threads = False, 1
        st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = self.tol
        r = clarabel.DefaultSolver(sp.csc_matrix((len(ids), len(ids))), -self.w[ids], A, b,
                                   [clarabel.PSDTriangleConeT(n)], st).solve()
        y = self.g0.copy()                               # groups outside S x S: any value
        y[ids] = np.asarray(r.x)
        z = np.asarray(r.z) / np.where(i == j, 1.0, np.sqrt(2.0))
        Y = np.zeros((ms.n, ms.n))
        Y[rows[i], rows[j]] = Y[rows[j], rows[i]] = -z
        return y, Y, r.iterations, str(r.status)

    def lower_bounds(self, y: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """Proven lower bounds on beta_S from moment vectors y (B, G), one mask each."""
        ms = self.ms
        y = np.where(ms.fixed_mask, ms.fixed_vals, y)
        X = y[:, ms.cls.ravel()].reshape(-1, ms.n, ms.n)
        M = masks[:, :, None] & masks[:, None, :]
        X = np.where(M, X, 0.0)
        d = np.arange(ms.n)
        X[:, d, d] = np.where(masks, X[:, d, d], 1.0)    # identity outside S: lambda_min(X_SS)
        ok = np.isfinite(X).all(axis=(1, 2))             # is >= the padded matrix's, or 1
        lam = -verified_lam_max(-np.where(ok[:, None, None], X, 0.0))[1]
        t = np.where(lam >= 0, 0.0, -lam / (self.mu - lam) * (1 + 16 * U))
        t = np.where(ok, np.minimum(1.0, t), 1.0)
        y = np.where(ok[:, None], y, self.g0)
        # value of the exact point (1 - t) X + t Gamma0, evaluated in floating point
        v, v0 = y @ self.w, self.g0 @ self.w
        a = np.abs(y) @ np.abs(self.w) + np.abs(self.g0) @ np.abs(self.w) + abs(self.offset[0])
        val = self.offset[0] + (1 - t) * v + t * v0
        return np.nextafter(val - 4 * gamma(ms.G + 8) * a, -np.inf)

    def solve(self, masks: np.ndarray) -> dict:
        """Certified intervals for a batch of (B, n) row masks."""
        masks = np.asarray(masks, dtype=bool)
        B, ms = len(masks), self.ms
        y, Y = np.empty((B, ms.G)), np.empty((B, ms.n, ms.n))
        it, st = np.zeros(B, np.int16), np.empty(B, dtype="U16")
        for b in range(B):
            y[b], Y[b], it[b], st[b] = self._solve(np.flatnonzero(masks[b]))
        cert = certify_batch(ms, np.repeat(self.C, B, 0), np.repeat(self.offset, B), Y,
                             workers=1, mask=masks)
        return {"upper": cert["bound"], "lower": self.lower_bounds(y, masks), "iters": it,
                "status": st, "y": y, "Y": Y}
