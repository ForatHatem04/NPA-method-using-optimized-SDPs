r"""Guess the dual certificate, then prove it: no semidefinite program for most classical inequalities.

Most SDPs of the atlas only prove that the quantum value of an objective is its local value L. For them the primal
optimum is known, and the dual lives in a small space. With D_i, E_j the projectors on "the answer differs from the
best deterministic point" (screen.flow), L - c = sum a_i D_i + sum b_j E_j - sum h_ij D_i E_j, and level 1+AB proves
c <= L if and only if

    L - c = v^T Z v,   v = (D_1..3, E_1..3, D_i E_j),   Z >= 0 of order 15.

The 15 numbers x = (a, b, -h) fix 57 sums of entries of Z; 63 entries are free. A regression on x (804 features:
x, |h|, x / sqrt(|x| + 0.01) and all products) predicts those 63, the others follow from x exactly, and if Z is
positive definite it is a certificate. The problem does not change under the 72 symmetries that permute each
party's inputs and swap the parties, so x is sorted first; that makes the same model hit about 15 % more. Several
models are tried: one per cluster of x, and one for everything.

A prediction is never trusted. It becomes a dual matrix Y = -T^T Z T on the rows of 1+AB and goes through the same
certificate as the output of any solver; a wrong prediction costs about a microsecond. ``upper`` returns +inf where
nothing was proven.

Training: python -m batchnpa.bench.train_dual (20 s), weights in dual_predict.npz. Predicting
certificates is not new (Krivachy et al., arXiv:2011.05785, for the NPA hierarchy; Tanneau and Van Hentenryck,
arXiv:2402.03086, for conic programs); the point here is the exact
completion, the symmetry and the proof.
"""
from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..builder import I3322_SCENARIO, build_moment_structure, deterministic_points, objective_matrices
from ..builder.objectives import cg_group_map
from . import flow

WEIGHTS = Path(__file__).with_name("dual_predict.npz")
TRIES = 3


class Layout:
    """Where the 120 entries of Z (upper triangle, row by row) go: groups, pivots, free entries."""

    def __init__(self):
        self.ms = build_moment_structure(I3322_SCENARIO, "1+AB")
        cls = self.ms.cls[1:, 1:]
        self.row, self.col = np.triu_indices(15)
        present, first, self.group = np.unique(cls[self.row, self.col], return_index=True, return_inverse=True)
        self.pivot = first
        self.free = np.setdiff1d(np.arange(120), first)
        self.count = np.bincount(cls.ravel(), minlength=self.ms.G)[present]
        self.code = np.searchsorted(present, cg_group_map(self.ms)[1:].argmax(1))
        self.weight = np.where(self.row == self.col, 1, 2)
        self.T = np.ascontiguousarray(flow.projector_rows()[:, :15])
        assert (len(present), len(self.free)) == (57, 63)

    def packed(self):
        return np.concatenate([self.free, self.pivot, self.row, self.col, self.group, self.code, self.count]).astype(np.int32)

    def complete(self, free: np.ndarray, x: np.ndarray) -> np.ndarray:
        """(B, 63) free entries and (B, 15) coordinates -> (B, 15, 15) matrices with exactly the sums x."""
        B = len(x)
        e = np.zeros((B, 120))
        e[:, self.free] = free
        need = np.zeros((B, 57))
        need[:, self.code] = x
        have = np.zeros((B, 57))
        np.add.at(have.T, self.group, (e * self.weight).T)
        e[:, self.pivot] = (need - have) / self.weight[self.pivot]
        Z = np.zeros((B, 15, 15))
        Z[:, self.row, self.col] = Z[:, self.col, self.row] = e
        return Z


@lru_cache(maxsize=1)
def layout() -> Layout:
    return Layout()


def coordinates(cg: np.ndarray):
    """(x (B, 15) in standard order with sum(a) + sum(b) = 1, scale (B,), point (B,), perm (B, 15)): perm[r] is the
    row of (D, E, DE) that stands at place r of the standard order. scale <= 0 means unusable."""
    cg = np.atleast_2d(cg)
    D = deterministic_points(I3322_SCENARIO)
    best = (cg @ D.T).argmax(1)
    u, v = D[best, 1:4], D[best, 4:7]
    s, t = 1 - 2 * u, 1 - 2 * v
    C = cg[:, 7:].reshape(-1, 3, 3)
    a = -s * (cg[:, 1:4] + (C @ v[:, :, None])[:, :, 0])
    b = -t * (cg[:, 4:7] + (u[:, None] @ C)[:, 0])
    h = s[:, :, None] * C * t[:, None]
    B = np.arange(len(cg))
    swap = a.sum(1) < b.sum(1)
    first, second = np.where(swap[:, None], b, a), np.where(swap[:, None], a, b)
    H = np.where(swap[:, None, None], h.transpose(0, 2, 1), h)
    p, q = np.argsort(-first, axis=1, kind="stable"), np.argsort(-second, axis=1, kind="stable")
    i, j = np.repeat(np.arange(3), 3), np.tile(np.arange(3), 3)
    x = np.concatenate([first[B[:, None], p], second[B[:, None], q], -H[B[:, None], p[:, i], q[:, j]]], 1)
    pair = np.where(swap[:, None], 6 + 3 * q[:, j] + p[:, i], 6 + 3 * p[:, i] + q[:, j])
    perm = np.concatenate([p + 3 * swap[:, None], q + 3 * ~swap[:, None], pair], 1)
    scale = a.sum(1) + b.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return x / scale[:, None], scale, best, perm


def features(x: np.ndarray) -> np.ndarray:
    """(B, 804)."""
    u = np.concatenate([x, np.abs(x[:, 6:]), x / np.sqrt(np.abs(x) + 0.01)], 1)
    i, j = np.triu_indices(39)
    return np.concatenate([u[:, :24], u[:, i] * u[:, j]], 1)


@lru_cache(maxsize=1)
def model():
    """{"W": (models, 804, 64) float32, "centers": (models - 1, 15)} or None if there is no weight file."""
    if not WEIGHTS.exists():
        return None
    with np.load(WEIGHTS) as z:
        W, c = z["W"], z["centers"]
    if W.shape[1:] != (804, 64) or c.shape != (len(W) - 1, 15) or not (np.isfinite(W).all() and np.isfinite(c).all()):
        raise ValueError("dual_predict.npz does not fit this version")
    return {"W": np.ascontiguousarray(W, np.float32), "centers": np.ascontiguousarray(c, np.float64)}


def propose_numpy(cg: np.ndarray, m=None, tries: int = TRIES):
    """Reference for the native kernel: (Y (B, 16, 16), ok (B,))."""
    m, L = m or model(), layout()
    cg = np.atleast_2d(np.asarray(cg, dtype=np.float64))
    Y, ok = np.zeros((len(cg), 16, 16)), np.zeros(len(cg), bool)
    fine = np.isfinite(cg).all(1)
    x, scale, best, perm = coordinates(np.where(fine[:, None], cg, 0.0))
    fine &= scale > 1e-200
    i = np.flatnonzero(fine)
    f = features(x[i]).astype(np.float32)
    near = np.argsort(((x[i, None] - m["centers"][None]) ** 2).sum(2), 1, kind="stable")
    K = len(m["centers"])
    plan = np.concatenate([near[:, :1], np.full((len(i), 1), K), near[:, 1:]], 1)[:, :tries]
    for r in range(plan.shape[1]):
        for k in np.unique(plan[:, r]):
            j = np.flatnonzero(~ok[i] & (plan[:, r] == k))
            if not len(j):
                continue
            Z = L.complete((f[j] @ m["W"][k])[:, :63].astype(float), x[i[j]])
            j = j[np.linalg.eigvalsh(Z)[:, 0] > 1e-10]
            Z = L.complete((f[j] @ m["W"][k])[:, :63].astype(float), x[i[j]])
            T = L.T[best[i[j]][:, None], perm[i[j]]]
            Y[i[j]] = -scale[i[j], None, None] * np.einsum("bri,brs,bsj->bij", T, Z, T, optimize=True)
            Y[i[j], 0, 0] -= 1e-8 * scale[i[j]]
            ok[i[j]] = True
    return Y, ok


def propose(cg: np.ndarray, threads: int | None = None, tries: int = TRIES):
    """(Y (B, 16, 16), ok (B,)): dual matrices for level 1+AB where a model found a positive definite Z."""
    from ..native import library
    lib, m = library(), model()
    cg = np.ascontiguousarray(np.atleast_2d(cg), dtype=np.float64)
    if m is None:
        return np.zeros((len(cg), 16, 16)), np.zeros(len(cg), bool)
    if lib is None:
        return propose_numpy(cg, m, tries)
    L = layout()
    Y, ok, pack = np.empty((len(cg), 16, 16)), np.zeros(len(cg), np.uint8), L.packed()
    P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    if lib.npa_dual_predict(ctypes.c_long(len(cg)), len(m["W"]), tries, P(m["W"]), P(m["centers"]), P(pack), P(L.T), P(cg),
                            threads or os.cpu_count() or 1, P(Y), P(ok)):
        raise ValueError("dual_predict: unsupported model")
    return Y, ok.astype(bool)


def upper(cg: np.ndarray, threads: int | None = None, tries: int = TRIES) -> np.ndarray:
    """(B,) proven upper bounds on the quantum value: close to the local value where a prediction was
    confirmed, +inf elsewhere."""
    from ..certify import certified_upper
    Y, ok = propose(cg, threads, tries)
    out = np.full(len(Y), np.inf)
    i = np.flatnonzero(ok)
    if len(i):
        ms = layout().ms
        C, off = objective_matrices(ms, np.atleast_2d(cg)[i])
        out[i] = certified_upper(ms, C, off, Y[i], threads)
    return out
