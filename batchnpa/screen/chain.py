r"""Strategies of larger local dimension, grown from the I3322 chain.

I3322 needs entangled states of growing dimension: its best known strategies pair neighbouring basis
states, Alice over the even edges and Bob over the odd ones (Pal and Vertesi, arXiv:1006.3032). Random
see-saw starts in dimension 3 or 4 do not find them. Here they are built directly, moved close to the
objective by a relabelling, and then improved for it.

The chain, d even, sites 0..d-1, edges i = (i, i+1) with an angle t_i. With A_pm = (A_0 +- A_1)/2:

    A_+ = diag(cos t_i, -cos t_i) and A_- = sin t_i swap on every even edge i (a_i, a_{i+1});
    B_+ and B_- the same on the odd edges, and B_+ = -1, B_- = 0 on the two sites without a partner;
    A_2 = the swaps of Bob's edges, B_2 = those of Alice's, +1 on a site without a partner.

A_+ and A_- anticommute and their squares add up to 1, so A_0, A_1 = A_+ +- A_- square to 1: these are
observables for every choice of angles. On sum_i p_i |ii> the I3322 value plus 1 is the Rayleigh quotient
at p of a tridiagonal matrix with diagonal x_i y_i + (x_i - y_i)/2 (x, y the diagonals of A_+, B_+) and
off-diagonal sin(t_i)/2, so the best state is its top eigenvector and the angles are found by L-BFGS.

Improving (``polish``). All matrices are real. For the amplitude matrix P (||P||_F = 1) the Bell operator
acts as B(P) = sum_x A_x P M_x + P T with M_x = a_x + sum_y c_xy B_y, T = sum_y b_y B_y. One sweep sets

    A_x = sign(P M_x P^T),  B_y = sign(P^T (b_y + sum_x c_xy A_x) P),  P = best diagonal state,

each the exact maximizer for the others. A diagonal state can be stuck although a better basis exists,
so ``moving`` adds the best combination of P and its residual B(P) - <P, B(P)> P, followed by an SVD that
makes P diagonal again and rotates A and B with it. No step lowers the value.

Nothing here is trusted: screen.seesaw.proven_lower proves the value of whatever comes out.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from ..builder import I3322_SCENARIO, i3322
from .geometry import cg_to_corr, relabelling_group

#: Searches as (local dimension, relabelling ranks, sweeps, moving basis). The order was chosen greedily by
#: instances closed per second on half of the hard rows of one family, and checked on the other half.
FIRST = ((8, (0,), 30, True), (12, (0,), 40, True))
SCHEDULE = ((8, (1,), 30, True), (16, (0,), 60, True), (12, (1, 2, 3), 100, True), (36, (0,), 200, True),
            (20, (0, 1), 200, True), (28, (0, 2), 200, True), (40, (0,), 100, False))
#: a longer search for what is left
LONG = ((2, tuple(range(8)), 120, True), (4, tuple(range(8)), 180, True), (8, tuple(range(10)), 180, True),
        (12, tuple(range(8)), 300, True), (16, tuple(range(8)), 400, True), (20, tuple(range(6)), 400, True),
        (24, tuple(range(4)), 400, True), (32, tuple(range(3)), 500, True))


@lru_cache(maxsize=32)
def chain(d: int):
    """(P (d, d) diagonal, S (6, d, d) = A_0 A_1 A_2 B_0 B_1 B_2, value): the I3322 chain strategy."""
    from scipy.linalg import eigh_tridiagonal
    from scipy.optimize import minimize
    if d < 2 or d % 2:
        raise ValueError("the chain needs an even local dimension >= 2")
    even = np.arange(d - 1) % 2 == 0

    def parts(t):
        z, s = np.cos(t), np.sin(t)
        x, y = np.zeros(d), np.zeros(d)
        x[::2], x[1::2] = z[::2], -z[::2]
        y[0] = y[-1] = -1.0
        y[1:-1:2], y[2:-1:2] = z[1::2], -z[1::2]
        w, V = eigh_tridiagonal(x * y + (x - y) / 2, s / 2, select="i", select_range=(d - 1, d - 1))
        return z, s, x, y, w[0], V[:, 0]

    def f(t):                                             # minus the value, and its gradient
        z, s, x, y, w, v = parts(t)
        q = v * v
        g = np.where(even, q[:-1] * (y[:-1] + 0.5) - q[1:] * (y[1:] + 0.5),
                     q[:-1] * (x[:-1] - 0.5) - q[1:] * (x[1:] - 0.5))
        return -w, s * g - z * v[:-1] * v[1:]

    t = np.where(even, 5 * np.pi / 6, np.pi / 6)
    t[d // 2:] = np.pi - t[d // 2:]
    r = minimize(f, t, jac=True, method="L-BFGS-B", bounds=[(1e-4, np.pi - 1e-4)] * (d - 1),
                 options={"ftol": 1e-14, "gtol": 1e-11, "maxiter": 2000})
    _, s, x, y, w, v = parts(r.x)

    def side(diag, parity):
        minus, swap = np.zeros((d, d)), np.zeros((d, d))
        for i in range(d - 1):
            if i % 2 == parity:
                minus[i, i + 1] = minus[i + 1, i] = s[i]
            else:
                swap[i, i + 1] = swap[i + 1, i] = 1.0
        swap[np.diag_indices(d)] = 1 - swap.sum(0)
        return [np.diag(diag) + minus, np.diag(diag) - minus, swap]
    P, S = np.diag(v), np.array(side(x, 0) + side(y, 1))
    P.setflags(write=False), S.setflags(write=False)
    return P, S, float(w - 1)


@lru_cache(maxsize=1)
def _directions():
    """The distinct relabelled copies of I3322 in correlator form (N, 15), and what each does to the six
    single observables (N, 6, 6). In a fixed order, so a rank names the same start on every machine."""
    G = relabelling_group(I3322_SCENARIO)
    v = G @ cg_to_corr(I3322_SCENARIO, i3322())[1][0]
    v, first = np.unique(v, axis=0, return_index=True)
    return v, G[first][:, :6, :6]


def ranked(d_vec: np.ndarray, ranks) -> np.ndarray:
    """(N, len(ranks)): the copies of I3322 best aligned with each objective (ties: lowest index)."""
    order = np.argsort(-(np.atleast_2d(d_vec) @ _directions()[0].T), axis=1, kind="stable")
    return order[:, list(ranks)]


def start(which: np.ndarray, d: int):
    """(P, A, B) for the copies ``which`` (N,). A swap of the parties leaves a diagonal state unchanged."""
    P, S, _ = chain(d)
    M = np.einsum("nij,jkl->nikl", _directions()[1][which], S)
    return np.tile(P, (len(which), 1, 1)), M[:, :3], M[:, 3:]


def _t(M):
    return np.swapaxes(M, -1, -2)


def _sign(H):
    w, V = np.linalg.eigh(0.5 * (H + _t(H)))
    return (V * np.where(w >= 0, 1.0, -1.0)[..., None, :]) @ _t(V)


def polish(d_vec, P, A, B, sweeps: int, moving: bool = True, enough=None, check: int = 10):
    """(P, A, B, value) after at most ``sweeps`` sweeps; value excludes the constant d0. An instance
    leaves the batch when its value reaches ``enough`` (N,), looked at every ``check`` sweeps."""
    d_vec = np.atleast_2d(d_vec)
    N, d = P.shape[:2]
    out = [np.array(P), np.array(A), np.array(B), np.full(N, -np.inf)]
    live = np.arange(N)
    eye = np.eye(d)
    a, b, c = d_vec[:, :3], d_vec[:, 3:6], d_vec[:, 6:].reshape(-1, 3, 3)
    mix = lambda a, c, B: a[:, :, None, None] * eye + (c @ B.reshape(len(B), 3, d * d)).reshape(B.shape)
    dot = lambda U, V: (U * V).sum((1, 2))
    for k in range(sweeps):
        A = _sign(P[:, None] @ mix(a, c, B) @ _t(P)[:, None])
        B = _sign(_t(P)[:, None] @ mix(b, _t(c), A) @ P[:, None])
        M, T = mix(a, c, B), (b[:, None] @ B.reshape(len(B), 3, d * d)).reshape(P.shape)
        w, V = np.linalg.eigh((A * M).sum(1) + T * eye)
        val = w[:, -1]
        P = V[:, None, :, -1] * eye
        if moving:
            bell = lambda Q: (A @ Q[:, None] @ M).sum(1) + Q @ T
            Y = bell(P)
            r = dot(P, Y)
            H = Y - r[:, None, None] * P
            g = np.sqrt(dot(H, H))
            H = np.where(g[:, None, None] > 1e-14, H / np.maximum(g, 1e-14)[:, None, None], 0.0)
            t = 0.5 * np.arctan2(2 * g, np.maximum(0.0, r - dot(H, bell(H))))[:, None, None]
            U, s, Vt = np.linalg.svd(np.cos(t) * P + np.sin(t) * H)
            s = s / np.linalg.norm(s, axis=1, keepdims=True)
            A, B, P = _t(U)[:, None] @ A @ U[:, None], Vt[:, None] @ B @ _t(Vt)[:, None], s[:, None, :] * eye
        last = k == sweeps - 1
        if last or (enough is not None and k % check == check - 1):
            done = np.ones(len(live), bool) if last else val >= np.asarray(enough)[live]
            for o, x in zip(out, (P, A, B, val)):
                o[live[done]] = x[done]
            keep = ~done
            live, P, A, B, a, b, c = live[keep], P[keep], A[keep], B[keep], a[keep], b[keep], c[keep]
            if len(live) == 0:
                break
    return tuple(out)


def chain_search(cg, d: int, ranks=(0,), sweeps: int = 140, moving: bool = True, enough=None, threads=None):
    """Best proven strategy per objective from the given starts: (lower (N,), [(P, A, B)] * N).

    cg (N, 16) are 3322 coefficients; enough (N,) an absolute value at which a run may stop. Every
    (instance, start) is one independent job, so the result does not depend on threads or batching."""
    from .seesaw import proven_lower
    cg = np.atleast_2d(cg)
    N, R = len(cg), len(ranks)
    d0, dv, _ = cg_to_corr(I3322_SCENARIO, cg)
    which = ranked(dv, ranks).ravel()
    row = np.repeat(np.arange(N), R)
    stop = None if enough is None else (np.asarray(enough) - d0)[row]
    size = max(1, 512 // (d * d))
    parts = [np.arange(s, min(N * R, s + size)) for s in range(0, N * R, size)]
    chain(d)                                              # fill the caches before the threads start

    def job(q):
        P, A, B = start(which[q], d)
        P, A, B, _ = polish(dv[row[q]], P, A, B, sweeps, moving, None if stop is None else stop[q])
        return proven_lower(I3322_SCENARIO, cg[row[q]], P, A, B)[0], P, A, B
    with ThreadPoolExecutor(threads or os.cpu_count() or 1) as ex:
        res = list(ex.map(job, parts))
    low = np.concatenate([r[0] for r in res]).reshape(N, R) if N else np.zeros((0, R))
    P, A, B = (np.concatenate([r[i] for r in res]) for i in (1, 2, 3)) if N else (None,) * 3
    best = low.argmax(1) + R * np.arange(N) if N else []
    return low.max(1) if N else np.zeros(0), [(P[k], A[k], B[k]) for k in best]
