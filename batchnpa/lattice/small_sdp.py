r"""Proven intervals for one Bell expression on many row sets S of a template.

The relaxation on S is solved in moment form: the variables are the free moments that occur
in S x S and the PSD cone has size |S|, so nothing of the template is carried along. Two
independent solvers propose a primal-dual pair:

  IPMSubsets     our batched interior-point method (solvers.ipm_native, or solvers.ipm);
  SubsetSolver   Clarabel, called directly (no modelling layer), one instance at a time.

Either way certify_batch(mask=S) turns the dual into a proven upper bound and certify_lower
turns the moments into a proven lower bound, so lower <= beta_S <= upper holds whatever the
solver returned.
"""
from __future__ import annotations

import numpy as np

from ..builder.moment import MomentStructure
from ..builder.objectives import cg_group_map, objective_matrices
from ..certify import certify_batch, certify_interval, certify_lower


def _certified(s, y, Y, masks, it, st) -> dict:
    B = len(masks)
    cert = certify_batch(s.ms, np.repeat(s.C, B, 0), np.repeat(s.offset, B), Y, workers=1, mask=masks)
    lower = certify_lower(s.ms, s.w, s.offset, y, s.G0, s.mu, masks)
    return {"upper": cert["bound"], "lower": lower, "iters": it, "status": st, "y": y, "Y": Y}


class SubsetSolver:
    """Clarabel, one relaxation at a time (reference)."""

    def __init__(self, ms: MomentStructure, cg: np.ndarray, tol: float = 1e-9):
        from ..screen.geometry import interior_point
        self.ms, self.tol = ms, tol
        self.C, self.offset = objective_matrices(ms, cg)
        self.w = (np.atleast_2d(np.asarray(cg, float)) @ cg_group_map(ms))[0]   # exact
        self.G0, self.mu = interior_point(ms)              # strictly feasible for every S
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

    def solve(self, masks: np.ndarray) -> dict:
        """Certified intervals for a batch of (B, n) row masks."""
        masks = np.asarray(masks, dtype=bool)
        B, ms = len(masks), self.ms
        y, Y = np.empty((B, ms.G)), np.empty((B, ms.n, ms.n))
        it, st = np.zeros(B, np.int16), np.empty(B, dtype="U16")
        for b in range(B):
            y[b], Y[b], it[b], st[b] = self._solve(np.flatnonzero(masks[b]))
        return _certified(self, y, Y, masks, it, st)


class IPMSubsets:
    """Our batched interior-point method: the native multi-threaded kernel, or NumPy."""

    def __init__(self, ms: MomentStructure, cg: np.ndarray, tol: float = 1e-10, threads: int | None = 1):
        from ..solvers.ipm_native import make_ipm
        self.ms, self.ipm, self.threads = ms, make_ipm(ms, tol, threads=threads), threads
        self.C, self.offset = objective_matrices(ms, cg)
        self.w = (np.atleast_2d(np.asarray(cg, float)) @ cg_group_map(ms))[0]   # exact
        self.G0, self.mu = self.ipm.G0, self.ipm.mu0

    def solve(self, masks: np.ndarray) -> dict:
        """Certified intervals for a batch of (B, n) row masks."""
        masks = np.asarray(masks, dtype=bool)
        B = len(masks)
        if hasattr(self.ipm, "solve_groups"):
            r = self.ipm.solve_groups(np.broadcast_to(self.w, (B, self.ms.G)), np.repeat(self.offset, B), masks)
        else:
            r = self.ipm.solve(np.broadcast_to(self.C, (B,) + self.C.shape[1:]), np.repeat(self.offset, B), masks)
        lower, upper = certify_interval(self.ms, self.C, self.w, self.offset, r.y, r.Y, self.G0, self.mu, masks,
                                        self.threads)
        return {"upper": upper, "lower": lower, "iters": r.iters.astype(np.int16),
                "status": np.where(r.converged, "Solved", "BestIterate"), "y": r.y, "Y": r.Y}
