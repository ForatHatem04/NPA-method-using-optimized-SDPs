r"""The interior-point method of solvers.ipm as a native multi-threaded kernel (native/ipm.c).

What is different from the NumPy version, besides the language:

* Shared primal-dual start. Every instance of a template has the same feasible set, so its
  analytic center X_c (the maximizer of log det X, computed once by Newton's method) can be
  shared. Its optimality condition <F_k, X_c^-1> = 0 makes

      y_0 = y_c,   Z_0 = t X_c^-1 - C,   t = 1.3 lambda_max(L^T C L),  X_c = L L^T,

  strictly feasible for the primal and the dual of *every* objective C: <F_k, Z_0> = -w_k.
  Without a row mask the kernel starts further along the central path (``series``): the derivatives of
  the path at X_c need only H^-1, H_kl = <F_k, X_c^-1 F_l X_c^-1>, shared by all instances, and the
  path truncated after the third order is still exactly feasible (native/ipm.c, series_start).
  The method then stays dual feasible, so each iterate carries a valid upper bound and an
  instance can stop as soon as a target is proven (``target``). For a row mask the principal
  submatrix of X_c is still interior but not central; the dual start is then infeasible and the
  residual is reduced along the way, as in solvers.ipm.
* The Schur matrix uses the sparsity of the F_k (n^4 multiply-adds instead of m^2 n^2) and each
  thread works on its own instance with its core's vector unit. On an Apple M4 the
  NumPy version loses a factor 2 to 4 when all cores are busy, because its matrix products
  share one matrix unit per core cluster.

* Directions. HKM needs all of X^-1 F_l Z. The Nesterov-Todd direction replaces it by W F_l W, which is
  symmetric, so half of the Schur matrix work remains, for one eigendecomposition per iteration
  (native/ipm_nt.h). ``default_direction`` says from which size on that pays.

* Mixed precision (``single_gap`` > 0): the iteration runs in FP32, whose vectors are twice as wide,
  until the relative gap is below single_gap, and continues in FP64 from that state. If a
  ``target`` is proven in FP32 with a margin for its rounding, FP64 is not used at all. An FP32
  state that turns out unusable is discarded and the instance restarts in FP64.

The output is certified by the caller exactly like that of any other solver.
"""
from __future__ import annotations

import ctypes
import os
import time

import numpy as np

from ..builder.moment import MomentStructure
from ..certify.bounds import group_sums
from ..native import library
from .ipm import BatchedIPM, IPMResult


def default_single_gap(n: int) -> float:
    """Relative gap at which FP32 hands over to FP64. In FP32 the dual matrix Z carries an error of about
    1e-6 ||Z||, and its smallest eigenvalue shrinks like gap / n: past the point where the two meet,
    further FP32 steps are repeated in FP64. Measured on one core (docs/PASC27.md)."""
    return 1e-2 if n <= 30 else 3e-2 if n <= 60 else 1e-1


def default_direction(n: int) -> tuple:
    """(FP32 phase, FP64 phase): the Nesterov-Todd direction halves the Schur matrix but needs an
    eigendecomposition per step, which pays off from n = 28 (FP32) and n = 52 (FP64) on."""
    return ("nt" if n >= 24 else "hkm", "nt" if n >= 40 else "hkm")


def analytic_center(ms: MomentStructure, G0: np.ndarray, max_iter: int = 60):
    """(group vector of the analytic center, largest |<F_k, X_c^-1>|), by damped Newton steps on
    -log det X(y) from the strictly feasible G0."""
    free = np.flatnonzero(~ms.fixed_mask)
    m, n = len(free), ms.n
    order = np.argsort(ms.cls.ravel(), kind="stable")
    order = order[~ms.fixed_mask[ms.cls.ravel()[order]]]
    first = np.concatenate([[0], np.cumsum(ms.counts[free])[:-1]])
    pick = lambda A: np.add.reduceat(A.reshape(A.shape[:-2] + (n * n,))[..., order], first, axis=-1)
    y = np.zeros(ms.G)
    y[ms.cls.ravel()] = G0.ravel()
    best = (np.inf, y.copy())
    for _ in range(max_iter):
        X = y[ms.cls]
        L = np.linalg.cholesky(X)
        Li = np.linalg.inv(L)
        Xi = Li.T @ Li
        a = pick(Xi)
        res = float(np.abs(a).max())
        if res < best[0]:
            best = (res, y.copy())
        elif res < 1e-8:
            break                                       # rounding level reached
        # H_kl = tr(F_k X^-1 F_l X^-1): columns by scattering X^-1 F_l X^-1 group by group
        H = np.empty((m, m))
        for l in range(m):
            p, q = np.divmod(order[first[l]: first[l] + ms.counts[free[l]]], n)
            H[l] = pick(Xi[:, p] @ Xi[q])
        d = np.linalg.solve(0.5 * (H + H.T), a)
        dec = float(np.sqrt(max(a @ d, 0.0)))
        step = 1.0 if dec < 0.25 else 1.0 / (1.0 + dec)      # keeps X positive definite
        y[free] += step * d
    return best[1], best[0]


def exact_center(ms: MomentStructure):
    """Group vector of the analytic center in closed form, or None where the formula does not apply.

    Binary outcomes and a row set that contains every reduced subword of its rows: with P = (1 + S) / 2,
    S^2 = 1, a row P_w is a combination of rows S_v over the subwords v of w, P = T S with T triangular and
    invertible. The rows S_v have unit diagonal in every feasible matrix, so det X = det(T)^2 det(Gram of
    S) <= det(T)^2 by Hadamard, with equality where that Gram matrix is the identity: at the trace of the
    free product of the groups Z_2, a valid moment matrix. Hence X_c = T T^T."""
    from itertools import combinations
    if ms.scenario.outputs_a != 2 or ms.scenario.outputs_b != 2:
        return None
    index = {w: i for i, w in enumerate(ms.words)}
    T = np.zeros((ms.n, ms.n))
    for i, w in enumerate(ms.words):
        for k in range(len(w) + 1):
            for sub in combinations(w, k):
                r = []
                for s in sub:                          # Alice's letters come first, so equal ones cancel here
                    if r and r[-1] == s:
                        r.pop()
                    else:
                        r.append(s)
                j = index.get(tuple(r))
                if j is None:
                    return None
                T[i, j] += 0.5 ** len(w)
    X = T @ T.T                                        # dyadic numbers: exact in FP64
    y = np.zeros(ms.G)
    y[ms.cls] = X
    return y if np.array_equal(y[ms.cls], X) and np.array_equal(y[ms.fixed_mask], ms.fixed_vals[ms.fixed_mask]) else None


def center_hessian_inverse(ms: MomentStructure, center: np.ndarray, order: np.ndarray):
    """(inverse of H_kl = <F_k, P F_l P> with P = X_c^-1, group ids of its rows), the rows in the order in
    which the kernel meets the free groups when it reads the matrix in row order ``order``."""
    flat = ms.cls[np.ix_(order, order)].ravel()
    ids, first = np.unique(flat, return_index=True)
    ids = ids[np.argsort(first)]
    ids = ids[~ms.fixed_mask[ids]]
    P = np.linalg.inv(center[ms.cls])
    P = 0.5 * (P + P.T)
    by = np.argsort(ms.cls.ravel(), kind="stable")
    start = np.concatenate([[0], np.cumsum(ms.counts)])
    H = np.empty((len(ids), len(ids)))
    for k, g in enumerate(ids):
        p, q = np.divmod(by[start[g]:start[g + 1]], ms.n)
        H[k] = np.bincount(ms.cls.ravel(), (P[:, p] @ P[q]).ravel(), ms.G)[ids]
    Hi = np.linalg.inv(0.5 * (H + H.T))
    return np.ascontiguousarray(0.5 * (Hi + Hi.T)), ids.astype(np.int32)


def row_order(ms: MomentStructure) -> np.ndarray:
    """Row order that makes the Schur matrix cheap to build.

    M_kl needs X^-1 F_l Z only on rows and columns that hold a group k >= l. With groups numbered by
    their first row that is a trailing block, of size n - first(l). So rows are taken greedily: next
    the one that starts the fewest new groups. About 0.59 of the n^4 multiply-adds remain (0.69 at
    n = 52), without moving so many large groups to the end that reading M out of the products costs
    more than that saves."""
    new = (~ms.fixed_mask).astype(float)
    has = np.zeros((ms.n, ms.G))
    has[np.arange(ms.n)[:, None], ms.cls] = 1.0
    order, left = [], np.ones(ms.n, bool)
    for _ in range(ms.n):
        i = int(np.argmin(np.where(left, has @ new, np.inf)))
        order.append(i)
        left[i] = False
        new[ms.cls[i]] = 0.0
    return np.array(order, dtype=np.int32)


class NativeIPM:
    """Same interface as solvers.ipm.BatchedIPM.solve, plus ``target``. Raises RuntimeError if the
    kernel cannot be built; use ``make_ipm`` to fall back to NumPy."""

    def __init__(self, ms: MomentStructure, tol: float = 1e-8, max_iter: int = 40, patience: int = 3,
                 threads: int | None = None, correctors: int | None = None,
                 single_gap: float | None = None, series: bool = True, direction=None):
        from ..screen.geometry import interior_point
        self._lib = library()
        if self._lib is None:
            raise RuntimeError("the native interior-point kernel is not available (no C compiler?)")
        self.ms, self.tol, self.max_iter, self.patience = ms, tol, max_iter, patience
        self.threads = threads or os.cpu_count() or 1
        self.single_gap = default_single_gap(ms.n) if single_gap is None else single_gap
        # directions of the FP32 and the FP64 phase
        self.direction = default_direction(ms.n) if direction is None else (
            (direction, direction) if isinstance(direction, str) else tuple(direction))
        if len(self.direction) != 2 or not set(self.direction) <= {"nt", "hkm"}:
            raise ValueError(f"direction is 'nt', 'hkm' or a pair (FP32 phase, FP64 phase), got {direction!r}")
        # one repeated corrector pays off once the factorization dominates an iteration
        self.correctors = (1 if ms.n >= 20 else 0) if correctors is None else correctors
        self.G0, self.mu0 = interior_point(ms)
        self.g0 = np.zeros(ms.G)
        self.g0[ms.cls.ravel()] = self.G0.ravel()
        self.center, self.center_residual = exact_center(ms), 0.0
        if self.center is None:
            self.center, self.center_residual = analytic_center(ms, self.G0)
        self.order = row_order(ms)
        self.hinv, self.hgrp = center_hessian_inverse(ms, self.center, self.order) if series else (None, None)

    def solve(self, C: np.ndarray, offset=None, mask: np.ndarray | None = None, target=None, start=None) -> IPMResult:
        """C: (B, n, n) objective matrices. mask: optional (B, n) row masks. target: optional (B,);
        an instance stops once its certified upper bound is <= target (-inf: never)."""
        w = group_sums(self.ms, np.asarray(C, dtype=np.float64))
        return self.solve_groups(w, offset, mask, target, start)

    def solve_groups(self, w: np.ndarray, offset=None, mask=None, target=None, start=None) -> IPMResult:
        """The same with the objective given per moment group, w (B, G) (no matrices needed)."""
        t0 = time.perf_counter()
        ms = self.ms
        w = np.array(w, dtype=np.float64, order="C")
        B = len(w)
        w[:, ms.fixed_mask] = 0.0
        offset = np.zeros(B) if offset is None else np.broadcast_to(np.asarray(offset, float), (B,))
        if mask is not None:
            mask = np.ascontiguousarray(mask, dtype=np.uint8)
            if mask.shape != (B, ms.n):
                raise ValueError(f"mask must have shape {(B, ms.n)}, got {mask.shape}")
            for g in np.flatnonzero((w != 0).any(axis=0)):       # the few groups with a weight
                i, j = np.nonzero(ms.cls == g)
                if np.any((w[:, g] != 0) & ~(mask[:, i] & mask[:, j]).any(axis=1)):
                    raise ValueError("the objective uses a moment outside the masked block")
        if target is not None:                               # leave room for the certificate's slack
            target = np.asarray(target, dtype=np.float64) - offset
            target = np.ascontiguousarray(target - 1e-10 * (1 + np.abs(target)))
        y0, Z0 = (None, None) if start is None else (np.ascontiguousarray(a, dtype=np.float64) for a in start)
        y = np.tile(np.where(ms.fixed_mask, ms.fixed_vals, self.g0), (B, 1))
        Y = np.zeros((B, ms.n, ms.n))
        it, it32, gap = np.zeros(B, np.int32), np.zeros(B, np.int32), np.full(B, np.inf)
        st = np.full(B, 3, np.uint8)
        P = lambda a, t: None if a is None else a.ctypes.data_as(ctypes.POINTER(t))
        cls = np.ascontiguousarray(ms.cls, dtype=np.int32)
        fixed = np.ascontiguousarray(ms.fixed_mask, dtype=np.uint8)
        dbl, i32, u8 = ctypes.c_double, ctypes.c_int32, ctypes.c_uint8
        fv, center = np.ascontiguousarray(ms.fixed_vals, float), np.ascontiguousarray(self.center, float)
        if B and self._lib.npa_ipm_batch(
                B, ms.n, ms.G, P(cls, i32), P(self.order, i32), P(fixed, u8), P(fv, dbl), P(center, dbl), P(mask, u8),
                P(w, dbl), P(target, dbl), P(y0, dbl), P(Z0, dbl),
                P(self.hinv, dbl), P(self.hgrp, i32), dbl(self.tol), dbl(self.single_gap), self.max_iter, self.patience, self.correctors,
                self.threads, ctypes.c_void_p(self._lib.dpotrf), ctypes.c_void_p(self._lib.spotrf),
                ctypes.c_void_p(self._lib.dsyevd if "nt" in self.direction[1] else None),
                ctypes.c_void_p(self._lib.ssyevd if "nt" in self.direction[0] else None), P(y, dbl),
                P(Y, dbl), P(it, i32), P(it32, i32), P(gap, dbl), P(st, u8)):
            raise MemoryError("native interior-point kernel: allocation failed")
        return IPMResult(y=y, Y=Y, value=(w * y).sum(axis=1) + offset, iters=it.astype(int),
                         converged=(st == 0) | (st == 2), gap=gap, solve_time=time.perf_counter() - t0,
                         meta={"backend": "native-ipm", "tol": self.tol, "threads": self.threads,
                               "single_gap": self.single_gap, "iters_fp32": it32.astype(int),
                               "target_reached": st == 2})


def make_ipm(ms: MomentStructure, tol: float = 1e-8, threads: int | None = None, **kw):
    """NativeIPM if the kernel can be built, else the NumPy BatchedIPM."""
    if library() is not None:
        return NativeIPM(ms, tol, threads=threads, **kw)
    return BatchedIPM(ms, tol, **{k: v for k, v in kw.items() if k in ("max_iter", "patience")})
