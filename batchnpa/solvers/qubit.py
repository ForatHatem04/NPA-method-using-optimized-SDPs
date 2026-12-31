r"""Upper bounds on the qubit value of 3322 objectives: proposals for an exact checker.

Q2 is at most the largest of 13 bounds (proofs/verify_dimension.py): six inputs times two constants, each a
(2,3,2,2) objective for the ordinary NPA hierarchy, and one relaxation for six rank-one measurements
(builder.pauli). This module finds the dual matrices. It returns them as integer factors G with G G^T / 4^bits
close to the dual, because that is what the checker expands; its own floating-point bounds only steer the search.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..builder import I3322_SCENARIO, build_moment_structure, objective_matrices
from ..builder.operators import Scenario
from ..builder.pauli import QubitStructure
from ..certify import certified_upper
from ..certify.exact import factor

SHORT = Scenario(2, 3, 2, 2)
SHORT_LEVELS = ("1+AB", "2", "2+AAB+ABB", "3", "3+AABB")
BITS = 44
_sym = lambda M: 0.5 * (M + M.T)


def integer_root(Z: np.ndarray, bits: int = BITS) -> np.ndarray:
    """(n, n) int64 G with G G^T / 4^bits close to the positive part of Z."""
    e, V = np.linalg.eigh(_sym(Z))
    return np.rint(V * np.sqrt(e.clip(0)) * 2.0 ** bits).astype(np.int64)


def solve(S: QubitStructure, w: np.ndarray, tol: float = 3e-9, max_iter: int = 24):
    """Dual matrix Z of max w.y with X(y) >= 0, and the iterations. HKM predictor-corrector from the averaged
    strategy; Z starts infeasible and the best Z seen by <F_0, Z> + |w + F* Z|_1 is returned."""
    from scipy.linalg import cho_factor, cho_solve
    n, m = S.n, S.m
    X, Z = S.X0.copy(), np.eye(n) * max(np.linalg.norm(w), 1e-300)
    best, out, it = np.inf, Z, 0
    for it in range(max_iter + 1):
        r = w + S.Ft @ Z.ravel()
        res = np.abs(r).sum()
        value, gap = (S.F0 * Z).sum() + res, (X * Z).sum() + res
        if not np.isfinite(value):
            break
        if value < best:
            best, out = value, Z.copy()
        if gap < tol or it == max_iter:
            break
        try:
            P, Q = np.linalg.inv(np.linalg.cholesky(X)), np.linalg.inv(np.linalg.cholesky(Z))
            Xi = P.T @ P
            M = _sym(S.Ft @ (Xi @ (S.left @ Z).reshape(m, n, n)).reshape(m, n * n).T)
            try:
                L = cho_factor(M, check_finite=False)
            except np.linalg.LinAlgError:
                L = cho_factor(M + 1e-13 * np.trace(M) / m * np.eye(m), check_finite=False)
            step = lambda R, D: -1 / min(-1e-12, np.linalg.eigvalsh(_sym(R @ D @ R.T))[0])

            def direction(H):
                dX = (S.F @ cho_solve(L, w + S.Ft @ H.ravel(), check_finite=False)).reshape(n, n)
                return dX, H - Z - _sym(Xi @ dX @ Z)
            A, B = direction(np.zeros((n, n)))
            p, q = min(1.0, step(P, A)), min(1.0, step(Q, B))
            s = min(p, q)
            aff = max(0.0, ((X + p * A) * (Z + q * B)).sum() / gap)
            mu = gap / n * min(1.0, max(1e-6, aff ** max(1.0, 3 * s * s)))
            A, B = direction(mu * Xi - _sym(Xi @ A @ B))
            f = 0.9 + 0.09 * s
            X, Z = X + min(1.0, f * step(P, A)) * A, _sym(Z + min(1.0, f * step(Q, B)) * B)
        except np.linalg.LinAlgError:
            break
    return out, it


def rank_one(S: QubitStructure, cg: np.ndarray, tol: float = 3e-9, bits: int = BITS, threads=None):
    """(approximate bounds (B,), [G]) for objectives with six rank-one measurements."""
    from ..screen.geometry import cg_to_corr
    cg = np.atleast_2d(cg)
    d0, d, _ = cg_to_corr(I3322_SCENARIO, cg)

    def one(k):
        G = integer_root(solve(S, S.weights(d[k]), tol)[0], bits)
        F = G / 2.0 ** bits
        t = S.A.T @ (F @ F.T).ravel()
        t[1:] += S.weights(d[k])
        return d0[k] + t[0] + np.abs(t[1:]).sum(), G
    with ThreadPoolExecutor(threads or os.cpu_count() or 1) as ex:
        r = list(ex.map(one, range(len(cg))))
    return np.array([x for x, _ in r]), [g for _, g in r]


def restricted(cg: np.ndarray) -> np.ndarray:
    """(B, 12, 12): the objective with P_x = b, for (x, b) = (0,0), (0,1), (1,0), ... as (2,3,2,2) objectives:
    the party of x keeps two inputs and comes first."""
    cg = np.atleast_2d(cg)
    B = len(cg)
    a, b, C = cg[:, 1:4], cg[:, 4:7], cg[:, 7:].reshape(B, 3, 3)
    out = []
    for u, v, M in ((a, b, C), (b, a, C.transpose(0, 2, 1))):
        for x in range(3):
            k = [i for i in range(3) if i != x]
            for bit in (0, 1):
                out.append(np.concatenate([cg[:, :1] + bit * u[:, x:x + 1], u[:, k], v + bit * M[:, x],
                                           M[:, k].reshape(B, 6)], 1))
    return np.stack(out, 1)


def constant_branches(cg: np.ndarray, enough: np.ndarray, tol: float = 1e-9, bits: int = BITS, threads=None):
    """(bounds (B, 12), factors [B][12]). A branch moves to the next level while its bound is above
    ``enough`` (B,); the best factor is kept."""
    from .ipm_native import make_ipm
    obj = restricted(cg).reshape(-1, 12)
    stop = np.repeat(np.asarray(enough, float), 12)
    up, G = np.full(len(obj), np.inf), [None] * len(obj)
    for level in SHORT_LEVELS:
        k = np.flatnonzero(up > stop)
        if not len(k):
            break
        ms = build_moment_structure(SHORT, level)
        C, off = objective_matrices(ms, obj[k])
        Y = make_ipm(ms, tol, threads=threads).solve(C, off).Y
        u = certified_upper(ms, C, off, Y, threads)
        for i, j in enumerate(k):
            if u[i] < up[j]:
                up[j], G[j] = u[i], factor(ms, C[i], Y[i], bits=bits)
    return up.reshape(-1, 12), [G[i:i + 12] for i in range(0, len(G), 12)]


# ---------------------------------------------------------------- ties at a deterministic point
class TieProposer:
    """Dual matrices that vanish at a deterministic point, for the statement "qubits reach exactly L".

    At the point every reflection is -1, so the row vector of the rank-one problem is v_i = (-1)^|w_i|, and the
    exact cancellation asks for v^T G = 0. With T = [-v_1^T; 1] the dual is written as T H T^T; H is corrected
    to match the objective (least squares) and only then rounded, and the first row of G is computed in
    integers from the others."""

    def __init__(self, level="1+AB+AAB+ABB", bits: int = BITS, threads=None):
        self.S, self.bits, self.threads = QubitStructure(level), bits, threads
        n = self.S.n
        v = np.array([(-1) ** len(w) for w in self.S.words[1:]])
        self.T = np.vstack([-v, np.eye(n - 1, dtype=np.int64)])
        F = self.S.F.toarray().T.reshape(-1, n, n)
        self.B = (self.T.T @ F @ self.T).reshape(self.S.m, -1)
        self.pinv = np.linalg.pinv(self.B, rcond=1e-11)
        self.short = {(s := build_moment_structure(SHORT, l)).n: s for l in SHORT_LEVELS}

    def __call__(self, shifted: np.ndarray, tol: float = 3e-10):
        """[(G_rank_one, [12 factors])] for objectives c - L + rho sum D_i in deviation coordinates."""
        from ..builder.objectives import cg_group_map
        from ..screen.geometry import cg_to_corr
        shifted = np.atleast_2d(shifted)
        _, fixed = constant_branches(shifted, np.full(len(shifted), 5e-8), bits=self.bits, threads=self.threads)
        small, d = restricted(shifted), cg_to_corr(I3322_SCENARIO, shifted)[1]
        out = []
        for k in range(len(shifted)):
            for j in range(0, 12, 2):                         # D_x = 0: remove the identity row, match the rest
                ms, G = self.short[len(fixed[k][j])], fixed[k][j] / 2.0 ** self.bits
                cls = ms.cls[1:, 1:]
                Z = G[1:] @ G[1:].T
                cnt = np.bincount(cls.ravel(), minlength=ms.G)
                have = np.bincount(cls.ravel(), Z.ravel(), ms.G) + small[k, j] @ cg_group_map(ms)
                H = np.zeros((ms.n, ms.n), np.int64)
                H[1:, 1:] = integer_root(Z - (have / np.maximum(cnt, 1))[cls], self.bits)
                fixed[k][j] = H
            w = self.S.weights(d[k])
            H = solve(self.S, w, tol)[0][1:, 1:]
            H = H - (self.pinv @ (w + self.B @ H.ravel())).reshape(H.shape)
            G = np.zeros((self.S.n, self.S.n), np.int64)
            G[:, 1:] = self.T.astype(np.int64) @ integer_root(H, self.bits)
            out.append((G, fixed[k]))
        return out
