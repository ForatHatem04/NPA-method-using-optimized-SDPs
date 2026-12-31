r"""Batched primal-dual interior-point method in moment form (FP64, NumPy).

For every instance of a batch, with X(y) = F0 + sum_k y_k F_k (F_k = indicator of free
moment group k, restricted to the rows S of the instance):

    maximize w.y  s.t.  X(y) PSD          (primal: y are the moments)
    minimize <F0, Z>  s.t.  <F_k, Z> = -w_k,  Z PSD      (Y = -Z is the certificate's dual)

Why it suits NPA batches:

* The template has a known strictly feasible point Gamma0 (screen.geometry.interior_point),
  and a principal submatrix of it is strictly feasible for every row set. Starting there,
  X stays *exactly* affine-feasible and positive definite, so each iterate is also a proven
  lower bound after one Cholesky test, not only an upper bound.
* The number of iterations is nearly the same for all instances (about 10 to 20), so a
  batch has no slow tail; ADMM's slowest instances need 10 to 40 times the median.
* The Schur matrix M_kl = tr(F_k X^-1 F_l Z) is formed with one matrix product per moment
  group: F_l Z has one nonzero per entry of group l, so [X^-1 F_1 Z | ... | X^-1 F_m Z] is a
  single (n x n) (n x n m) product, followed by a sum over the n^2 entries of each group.

Direction: HKM with Mehrotra's predictor-corrector (Helmberg, Rendl, Vanderbei, Wolkowicz,
SIAM J. Optim. 6, 1996; Todd, Toh, Tutuncu, SIAM J. Optim. 8, 1998). Because
dZ = mu X^-1 - Z - sym(X^-1 dX Z), eliminating dZ from the dual equations gives

    M dy = w + mu a,   a_k = <F_k, X^-1>,

whatever the current dual residual is.

Rows outside S are padded: X gets the identity there, Z gets zero, and moments without an
entry in S x S get M_kk = 1 and w_k = 0, so they stay at their Gamma0 value. Nothing in the
certificate depends on this solver being right: certify and lower_bounds check its output.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from ..builder.moment import MomentStructure


@dataclass
class IPMResult:
    y: np.ndarray             # (B, G) moment of every group (fixed groups at their value)
    Y: np.ndarray             # (B, n, n) dual matrix in the certificate's convention
    value: np.ndarray         # (B,) w.y + offset, the primal (inner) value
    iters: np.ndarray         # (B,)
    converged: np.ndarray     # (B,) bool
    gap: np.ndarray           # (B,) relative duality gap
    solve_time: float = 0.0
    meta: dict = field(default_factory=dict)


class BatchedIPM:
    def __init__(self, ms: MomentStructure, tol: float = 1e-8, max_iter: int = 40,
                 step: float = 0.98):
        from ..screen.geometry import interior_point
        self.ms, self.tol, self.max_iter, self.step = ms, tol, max_iter, step
        n = ms.n
        self.G0, self.mu0 = interior_point(ms)
        self.free = np.flatnonzero(~ms.fixed_mask)
        m = self.m = len(self.free)
        col = np.full(ms.G, -1)
        col[self.free] = np.arange(m)
        c = col[ms.cls]                                      # (n, n) free index or -1
        p, q = np.nonzero(c >= 0)
        k = c[p, q]
        one = np.ones(len(p))
        # R: Z[q, j] -> (F_l Z)[p, j], stored as rows p * m + l;   E: entry (i, j) -> group
        self.R = sp.csr_matrix((one, (p * m + k, q)), (n * m, n))
        self.Et = sp.csr_matrix((one, (k, p * n + q)), (m, n * n))
        self.c, self.p, self.q, self.k = c, p, q, k
        self.F0 = np.where(c < 0, ms.fixed_vals[ms.cls], 0.0)
        self.g0 = self.G0[p, q][np.unique(k, return_index=True)[1]]
        self.cnt = np.bincount(k, minlength=m)

    # ---- linear maps (batched over the first axis)
    def _sum(self, A):
        """<F_k, A_b>: (B, n, n) -> (B, m)."""
        B = A.shape[0]
        return (self.Et @ A.reshape(B, -1).T).T

    def _mat(self, v):
        """sum_k v_k F_k: (B, m) -> (B, n, n)."""
        return np.where(self.c >= 0, v[:, np.maximum(self.c, 0)], 0.0)

    def _schur(self, Xi, Z):
        """M_kl = tr(F_k X^-1 F_l Z), symmetrized."""
        B, n, m = Xi.shape[0], self.ms.n, self.m
        FZ = np.asarray(self.R @ Z.transpose(1, 0, 2).reshape(n, B * n))      # (p l, b j)
        FZ = FZ.reshape(n, m, B, n).transpose(2, 0, 1, 3).reshape(B, n, m * n)
        T = (Xi @ FZ).reshape(B, n, m, n).transpose(1, 3, 0, 2).reshape(n * n, B * m)
        M = np.asarray(self.Et @ T).reshape(m, B, m).transpose(1, 0, 2)
        return 0.5 * (M + M.transpose(0, 2, 1))

    @staticmethod
    def _max_step(Li, D):
        """Largest a <= 1 (before damping) with P + a D PSD, given Li = chol(P)^-1."""
        S = Li @ D @ Li.transpose(0, 2, 1)
        lam = np.linalg.eigvalsh(0.5 * (S + S.transpose(0, 2, 1)))[:, 0]
        return np.where(lam < 0, -1.0 / np.minimum(lam, -1e-300), np.inf)

    def solve(self, C: np.ndarray, offset=None, mask: np.ndarray | None = None) -> IPMResult:
        """C: (B, n, n) objective matrices (builder.objective_matrices). mask: optional (B, n)."""
        t0 = time.perf_counter()
        ms, n, m = self.ms, self.ms.n, self.m
        C = np.asarray(C, dtype=np.float64)
        B = len(C)
        offset = np.zeros(B) if offset is None else np.broadcast_to(np.asarray(offset, float), (B,))
        w = self._sum(C)
        scale = np.maximum(np.abs(w).max(axis=1), 1e-300)
        w = w / scale[:, None]
        if mask is None:
            mask = np.ones((B, n), bool)
        mask = np.asarray(mask, bool)
        MM = mask[:, :, None] & mask[:, None, :]
        used = self._sum(MM.astype(float)) > 0
        if np.any(~used & (w != 0)):
            raise ValueError("the objective uses a moment outside the masked block")
        pad = np.zeros((B, n, n))
        i = np.arange(n)
        pad[:, i, i] = ~mask
        y = np.tile(self.g0, (B, 1))
        Z = np.where(MM, np.eye(n), 0.0) * np.maximum(1.0, np.abs(w).sum(axis=1))[:, None, None] / n ** 0.5
        size = mask.sum(axis=1)
        act = np.arange(B)
        iters, conv, gap = np.zeros(B, int), np.zeros(B, bool), np.full(B, np.inf)
        for it in range(self.max_iter + 1):
            wa, Ma, Za, ua = w[act], MM[act], Z[act], used[act]
            X = np.where(Ma, self.F0 + self._mat(y[act]), 0.0) + pad[act]
            obj = (wa * y[act]).sum(axis=1)
            XZ = (X * Za).sum(axis=(1, 2))
            rd = wa + self._sum(Za)                              # dual residual of <F_k, Z> = -w_k
            rel = np.abs(rd).sum(axis=1)                         # its effect on the bound (|y| <= 1)
            g = (np.abs(XZ) + rel) / (1 + np.abs(obj))
            gap[act] = g
            done = g <= self.tol
            conv[act[done]] = True
            keep = ~done
            if it == self.max_iter or not keep.any():
                break
            if done.any():
                act, wa, Ma, Za, ua, X, XZ = (v[keep] for v in (act, wa, Ma, Za, ua, X, XZ))
            try:
                Lx, Lz = np.linalg.cholesky(X), np.linalg.cholesky(Za + pad[act])
            except np.linalg.LinAlgError:                        # an iterate reached the boundary
                bad = ~(self._pd(X) & self._pd(Za + pad[act]))
                act = act[~bad]
                if len(act) == 0:
                    break
                continue
            Lxi, Lzi = np.linalg.inv(Lx), np.linalg.inv(Lz)
            Xi = np.where(Ma, Lxi.transpose(0, 2, 1) @ Lxi, 0.0)
            S = self._schur(Xi, Za)
            kk = np.arange(m)
            S[:, kk, kk] += np.where(ua, 1e-15 * np.maximum(S[:, kk, kk], 0) + 1e-300, 1.0)
            a = self._sum(Xi)
            mu = XZ / size[act]
            try:
                Ls = np.linalg.cholesky(S)
                Lsi = np.linalg.inv(Ls)
                sol = lambda r: ((Lsi @ r[:, :, None]).transpose(0, 2, 1) @ Lsi)[:, 0]
            except np.linalg.LinAlgError:                        # numerically singular at the end
                sol = lambda r: np.linalg.solve(S + 1e-13 * np.trace(S, axis1=1, axis2=2)[:, None, None]
                                                / m * np.eye(m), r[:, :, None])[:, :, 0]
            sym = lambda A: 0.5 * (A + A.transpose(0, 2, 1))
            # predictor
            dy = sol(wa)
            dX = np.where(Ma, self._mat(dy), 0.0)
            dZ = -Za - sym(Xi @ dX @ Za)
            ap = np.minimum(1.0, self._max_step(Lxi, dX))
            ad = np.minimum(1.0, self._max_step(Lzi, dZ))
            muaff = ((X + ap[:, None, None] * dX) * (Za + ad[:, None, None] * dZ)).sum((1, 2)) / size[act]
            sig = np.clip((np.maximum(muaff, 0) / mu) ** 3, 1e-6, 1.0)
            # corrector
            H = sym(Xi @ dX @ dZ)
            dy = sol(wa + (sig * mu)[:, None] * a - self._sum(H))
            dX = np.where(Ma, self._mat(dy), 0.0)
            dZ = (sig * mu)[:, None, None] * Xi - Za - sym(Xi @ dX @ Za) - H
            ap = np.minimum(1.0, self.step * self._max_step(Lxi, dX))
            ad = np.minimum(1.0, self.step * self._max_step(Lzi, dZ))
            y[act] += ap[:, None] * dy
            Z[act] = sym(Za + ad[:, None, None] * dZ)
            iters[act] += 1
        yy = np.tile(ms.fixed_vals, (B, 1))
        yy[:, self.free] = y
        val = (w * y).sum(axis=1) * scale + offset
        return IPMResult(y=yy, Y=-Z * scale[:, None, None], value=val, iters=iters, converged=conv,
                         gap=gap, solve_time=time.perf_counter() - t0,
                         meta={"backend": "numpy-ipm", "tol": self.tol})

    @staticmethod
    def _pd(A):
        from ..certify.verified import _cholesky_completes
        return _cholesky_completes(A)
