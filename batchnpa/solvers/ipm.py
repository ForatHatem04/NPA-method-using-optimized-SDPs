r"""Batched primal-dual interior-point method in moment form (FP64, NumPy).

For every instance of a batch, with X(y) = F0 + sum_k y_k F_k (F_k = indicator of free
moment group k, restricted to the rows S of the instance):

    maximize w.y  s.t.  X(y) PSD          (primal: y are the moments)
    minimize <F0, Z>  s.t.  <F_k, Z> = -w_k,  Z PSD      (Y = -Z is the certificate's dual)

Why it suits NPA batches:

* The template has a known strictly feasible point Gamma0 (screen.geometry.interior_point),
  and a principal submatrix of it is strictly feasible for every row set. Starting there,
  X stays *exactly* affine-feasible and positive definite, so the iterate is also a proven
  lower bound after one Cholesky test (certify.inner), not only an upper bound.
* The number of iterations is nearly the same for all instances (about 10 to 20), so a
  batch has no slow tail; ADMM's slowest instances need 10 to 40 times the median.
* The Schur matrix M_kl = tr(F_k X^-1 F_l Z) is a Gram matrix: with X^-1 = P^T P (P the
  inverse Cholesky factor of X) and Z = Q Q^T, M_kl = <V_k, V_l> for V_k = P F_k Q. The
  products F_k Q only gather rows of Q, [V_1 | ... | V_m] is one (n x n) (n x n m) product and
  M = V V^T is one symmetric rank-k update, so all the work is level-3 BLAS and M is PSD
  up to rounding.

Direction: HKM with Mehrotra's predictor-corrector (Helmberg, Rendl, Vanderbei, Wolkowicz,
SIAM J. Optim. 6, 1996; Todd, Toh, Tutuncu, SIAM J. Optim. 8, 1998). Because
dZ = mu X^-1 - Z - sym(X^-1 dX Z), eliminating dZ from the dual equations gives

    M dy = w + mu a,   a_k = <F_k, X^-1>,

whatever the current dual residual is.

Row masks: instances with the same number of rows |S| are packed into (|S|, |S|) matrices,
so an instance costs what its own relaxation costs, not what the template costs. Moments
without an entry in S x S are not variables; they are reported at their Gamma0 value.

Nothing that is certified depends on this solver being right: certify_batch (upper) and
certify.inner (lower) check its output.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.linalg.lapack import dpotrf, dpotrs

from ..builder.moment import MomentStructure
from ..certify.bounds import group_sums
from ..certify.verified import _cholesky_completes


@dataclass
class IPMResult:
    y: np.ndarray             # (B, G) moment of every group (fixed groups at their value)
    Y: np.ndarray             # (B, n, n) dual matrix in the certificate's convention
    value: np.ndarray         # (B,) w.y + offset, the primal (inner) value
    iters: np.ndarray         # (B,)
    converged: np.ndarray     # (B,) bool
    gap: np.ndarray           # (B,) relative duality gap of the returned iterate
    solve_time: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def dual_matrix(self) -> np.ndarray:
        """Same name as ADMMResult.dual_matrix: the input to certify_batch."""
        return self.Y


class _Pack:
    """The moment structure of a block of B instances with s rows each."""

    def __init__(self, ms: MomentStructure, rows: np.ndarray, g0: np.ndarray):
        B, s = rows.shape
        cls = ms.cls[rows[:, :, None], rows[:, None, :]]                       # (B, s, s)
        b = np.repeat(np.arange(B), s * s)
        here = np.zeros((B, ms.G), bool)
        here[b, cls.ravel()] = True
        here &= ~ms.fixed_mask
        col = np.cumsum(here, axis=1) - 1
        m = max(1, int(here.sum(axis=1).max()))
        self.B, self.s, self.m, self.here = B, s, m, here
        self.pos = np.nonzero(here)                                            # (instance, group)
        self.slot = col[self.pos]
        c = np.where(ms.fixed_mask[cls], -1, col[np.arange(B)[:, None, None], cls])
        bb, p, q = np.nonzero(c >= 0)
        k = c[bb, p, q]
        self.free, self.cidx = c >= 0, np.maximum(c, 0) + (np.arange(B) * m)[:, None, None]
        self.flat = bb * m + k
        self.F0 = np.where(c < 0, ms.fixed_vals[cls], 0.0)
        # Q[b, q, :] -> (F_k Q)[b, p, k, :] for the whole block in one sparse product
        self.R = sp.csr_matrix((np.ones(len(k)), ((bb * s + p) * m + k, bb * s + q)),
                               (B * s * m, B * s))
        self.unused = np.ones((B, m))
        self.unused[self.pos[0], self.slot] = 0.0
        self.g0 = self.pick(np.broadcast_to(g0, (B, ms.G)))

    def pick(self, v):
        """(B, G) group vector -> (B, m) variables of the packed instances."""
        out = np.zeros((self.B, self.m))
        out[self.pos[0], self.slot] = v[self.pos]
        return out

    def take(self, keep):
        """The block restricted to the instances ``keep`` (sorted indices)."""
        o = object.__new__(_Pack)
        o.B, o.s, o.m = len(keep), self.s, self.m
        shift = ((np.arange(len(keep)) - keep) * self.m)[:, None, None]
        o.free, o.cidx, o.F0 = self.free[keep], self.cidx[keep] + shift, self.F0[keep]
        o.flat = o.cidx[o.free]
        r = self.s * self.m
        R = sp.vstack([self.R[k * r:(k + 1) * r, k * self.s:(k + 1) * self.s] for k in keep]).tocsr()
        o.R = sp.csr_matrix((R.data, R.indices + np.repeat(np.arange(len(keep)) * self.s, np.diff(
            R.indptr[::r])), R.indptr), (len(keep) * r, len(keep) * self.s))
        o.unused = self.unused[keep]
        return o

    def total(self, A):
        """<F_k, A_b>: (B, s, s) -> (B, m)."""
        return np.bincount(self.flat, weights=A[self.free], minlength=self.B * self.m).reshape(
            self.B, self.m)

    def matrix(self, v):
        """sum_k v_k F_k: (B, m) -> (B, s, s)."""
        return np.where(self.free, v.ravel()[self.cidx], 0.0)

    def schur(self, P, Q):
        """M = V V^T, V_k = P F_k Q, for X^-1 = P^T P and Z = Q Q^T."""
        B, s, m = self.B, self.s, self.m
        V = P @ np.asarray(self.R @ Q.reshape(B * s, s)).reshape(B, s, m * s)
        V = V.reshape(B, s, m, s).transpose(0, 2, 1, 3).reshape(B, m, s * s)
        M = V @ V.transpose(0, 2, 1)
        i = np.arange(m)
        M[:, i, i] += self.unused
        return M


def _spd_solver(M):
    """Solver r -> M^-1 r for a stack of SPD matrices (LAPACK potrf / potrs)."""
    F = []
    for A in M:
        c, info = dpotrf(A, lower=1, clean=0)
        if info != 0:                                    # numerically singular near the end
            c, _ = dpotrf(A + 1e-13 * np.trace(A) / len(A) * np.eye(len(A)), lower=1)
        F.append(c)
    return lambda r: np.stack([dpotrs(c, x, lower=1)[0] for c, x in zip(F, r)])


def _sym(A):
    return 0.5 * (A + A.transpose(0, 2, 1))


def _max_step(Pinv, D):
    """Largest a with P + a D PSD, given the inverse Cholesky factor of P."""
    lam = np.linalg.eigvalsh(_sym(Pinv @ D @ Pinv.transpose(0, 2, 1)))[:, 0]
    return np.where(lam < 0, -1.0 / np.minimum(lam, -1e-300), np.inf)


def centering_rule(a):
    """(exponent of the centering parameter, fraction of the step to the boundary) from the
    affine step length a: the adaptive rule of SDPT3 (Toh, Todd, Tutuncu 1999). A short affine
    step means the iterate is badly centred, so it centres more and stays off the boundary.
    With a fixed fraction 0.98, about 2 % of the I3322 row sets lost centrality and crawled."""
    return np.maximum(1.0, 3.0 * a ** 2), 0.9 + 0.09 * a


class BatchedIPM:
    def __init__(self, ms: MomentStructure, tol: float = 1e-8, max_iter: int = 40,
                 patience: int = 3):
        """tol: relative duality gap plus dual residual. An instance also stops when its gap
        has not improved for ``patience`` iterations; the best iterate is returned."""
        from ..screen.geometry import interior_point
        self.ms, self.tol, self.max_iter = ms, tol, max_iter
        self.patience = patience
        self.G0, self.mu0 = interior_point(ms)
        self.g0 = np.zeros(ms.G)
        self.g0[ms.cls.ravel()] = self.G0.ravel()

    rule = staticmethod(centering_rule)

    @staticmethod
    def block_size(s: int, m: int) -> int:
        """Instances per block: the (m, s^2) matrices V should stay in the L2 cache."""
        return max(1, min(64, int(1e7 // (8 * m * s * s))))

    def solve(self, C: np.ndarray, offset=None, mask: np.ndarray | None = None) -> IPMResult:
        """C: (B, n, n) objective matrices (builder.objective_matrices). mask: optional (B, n)
        row masks (builder.masks). Runs in cache-sized blocks on the calling thread."""
        t0 = time.perf_counter()
        ms, B = self.ms, len(C)
        offset = np.zeros(B) if offset is None else np.broadcast_to(np.asarray(offset, float), (B,))
        w = group_sums(ms, np.asarray(C, dtype=np.float64))
        w[:, ms.fixed_mask] = 0.0
        mask = np.ones((B, ms.n), bool) if mask is None else np.asarray(mask, bool)
        size = mask.sum(axis=1)
        y = np.tile(np.where(ms.fixed_mask, ms.fixed_vals, self.g0), (B, 1))
        Y = np.zeros((B, ms.n, ms.n))
        it, conv, gap = np.zeros(B, int), np.zeros(B, bool), np.full(B, np.inf)
        for s in np.unique(size):
            ids = np.flatnonzero(size == s)
            m = min(ms.G, s * (s + 1) // 2)
            for k in range(0, len(ids), self.block_size(s, m)):
                g = ids[k:k + self.block_size(s, m)]
                rows = np.nonzero(mask[g])[1].reshape(len(g), s)
                self._block(g, rows, w, y, Y, it, conv, gap)
        return IPMResult(y=y, Y=Y, value=(w * y).sum(axis=1) + offset, iters=it, converged=conv,
                         gap=gap, solve_time=time.perf_counter() - t0,
                         meta={"backend": "numpy-ipm", "tol": self.tol})

    def _block(self, g, rows, w_all, y_all, Y_all, iters, conv, gap):
        """Solve the instances g and write their results into the full arrays."""
        P = _Pack(self.ms, rows, self.g0)
        B, s = rows.shape
        if np.any(w_all[g] * ~P.here):
            raise ValueError("the objective uses a moment outside the masked block")
        w = P.pick(w_all[g])
        scale = np.maximum(np.abs(w).max(axis=1), 1e-300)
        w = w / scale[:, None]
        y = P.g0.copy()
        Z = np.eye(s) * (np.maximum(1.0, np.abs(w).sum(axis=1)) / s ** 0.5)[:, None, None]
        act = np.arange(B)                                # instances still iterating
        by, bZ = y.copy(), Z.copy()                       # best iterate, its gap and iteration
        bg, bi = np.full(B, np.inf), np.zeros(B, int)
        T, wa = P, w
        for it in range(self.max_iter + 1):
            X = T.F0 + T.matrix(y)
            XZ = (X * Z).sum(axis=(1, 2))
            rd = wa + T.total(Z)                          # dual residual of <F_k, Z> = -w_k
            # |rd|_1 is what the residual adds to the certified bound, because |y_k| <= 1
            q = (np.abs(XZ) + np.abs(rd).sum(axis=1)) / (1 + np.abs((wa * y).sum(axis=1)))
            better = q < bg[act]
            a = act[better]
            by[a], bZ[a], bg[a], bi[a] = y[better], Z[better], q[better], it
            keep = (bg[act] > self.tol) & (it - bi[act] < self.patience)
            if it == self.max_iter or not keep.any():
                break
            try:
                Lx, Lz = np.linalg.cholesky(X), np.linalg.cholesky(Z)
            except np.linalg.LinAlgError:                 # an iterate reached the boundary
                keep &= _cholesky_completes(X) & _cholesky_completes(Z)
                if not keep.any():
                    break
                Lx = None
            if not keep.all():
                k = np.flatnonzero(keep)
                T, act, wa, y, Z, X, XZ = T.take(k), act[k], wa[k], y[k], Z[k], X[k], XZ[k]
                if Lx is not None:
                    Lx, Lz = Lx[k], Lz[k]
            if Lx is None:
                Lx, Lz = np.linalg.cholesky(X), np.linalg.cholesky(Z)
            Lxi, Lzi = np.linalg.inv(Lx), np.linalg.inv(Lz)
            Xi = Lxi.transpose(0, 2, 1) @ Lxi
            sol = _spd_solver(T.schur(Lxi, Lz))
            mu = XZ / s
            # predictor
            dX = T.matrix(sol(wa))
            dZ = -Z - _sym(Xi @ dX @ Z)
            ap, ad = np.minimum(1.0, _max_step(Lxi, dX)), np.minimum(1.0, _max_step(Lzi, dZ))
            aff = ((X + ap[:, None, None] * dX) * (Z + ad[:, None, None] * dZ)).sum(axis=(1, 2)) / s
            power, step = self.rule(np.minimum(ap, ad))
            sm = mu * np.clip((np.maximum(aff, 0) / mu) ** power, 1e-6, 1.0)
            # corrector
            H = _sym(Xi @ dX @ dZ)
            dy = sol(wa + sm[:, None] * T.total(Xi) - T.total(H))
            dX = T.matrix(dy)
            dZ = sm[:, None, None] * Xi - Z - _sym(Xi @ dX @ Z) - H
            ap = np.minimum(1.0, step * _max_step(Lxi, dX))
            ad = np.minimum(1.0, step * _max_step(Lzi, dZ))
            y = y + ap[:, None] * dy
            Z = _sym(Z + ad[:, None, None] * dZ)
        y_all[g[P.pos[0]], P.pos[1]] = by[P.pos[0], P.slot]
        Y_all[g[:, None, None], rows[:, :, None], rows[:, None, :]] = -bZ * scale[:, None, None]
        iters[g], gap[g], conv[g] = bi, bg, bg <= self.tol
