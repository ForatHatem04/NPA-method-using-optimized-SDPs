r"""Certificate reuse across a batch: cuts, inner points, and the screening rules.

Everything is in correlator coordinates y in [-1, 1]^m (see ``geometry``), where the
level-k set Q_k is invariant under the relabelling group G (signed permutations).

Cuts (outer). A certified instance (cg_i, bound_i) gives d_i . y <= b_i on Q_k with
b_i = bound_i - d0_i + err_i rounded up. Because P^T in G for every P in G, the whole
orbit (P d_i, b_i) is valid too. For a new direction c and any alpha >= 0,

    c . y = (c - C^T alpha) . y + alpha^T C y <= ||c - C^T alpha||_1 + b^T alpha =: U(c; alpha)

on Q_k (|y_j| <= 1). The best alpha is an LP (dual: max c.y over the outer polytope
{C y <= b} cap box). We take the K orbit cuts best aligned with c, solve the LP
(HiGHS) and then evaluate U for the returned alpha (clipped >= 0) with a rigorous
rounding bound: the LP solve itself need not be exact.

Points (inner). A moment matrix X from any solver is projected onto the affine
constraints (group means, exact in floating point) and, if Cholesky cannot prove it
PSD, mixed with the strictly feasible Gamma0: with lambda_min(X~) >= lam < 0 and
lambda_min(Gamma0) >= mu > 0, (1 - t) X~ + t Gamma0 is PSD for t >= -lam / (mu - lam)
(Lemma 5). Its correlator vector is in Q_k; we store it with a coordinatewise error
bound e (y_true within e of the stored floats), and so is every P y.

Sandwich: l(c) <= beta_k(c) <= U(c). Census rules with eps = delta_rel (L - L_min):
  rule 1: upper <= L + eps  -> settled, no violation beyond eps
  rule 2: lower >  L + eps  -> settled, the level-k bound exceeds L + eps
  otherwise unsettled (solve it).
Rule 2 says beta_k > L + eps: the instance would never be settled by the census,
so it goes straight to the next level (or the candidate list).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..builder.moment import MomentStructure
from ..builder.operators import Scenario
from .geometry import (affine_feasible, cg_to_corr, corr_moments, dim, gamma, interior_point,
                       relabelling_group, U as UNIT)
from .rigor import lam_min_lower, round_down, round_up


def corr_to_cg(sc: Scenario, d0: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Inverse of cg_to_corr (no error bound; for building test instances)."""
    ma, mb = sc.inputs_a, sc.inputs_b
    d = np.atleast_2d(d)
    dA, dB = d[:, :ma], d[:, ma:ma + mb]
    dAB = d[:, ma + mb:].reshape(-1, ma, mb)
    cA = 2 * dA - 2 * dAB.sum(2)
    cB = 2 * dB - 2 * dAB.sum(1)
    c0 = np.atleast_1d(d0) - dA.sum(1) - dB.sum(1) + dAB.sum((1, 2))
    return np.concatenate([c0[:, None], cA, cB, 4 * dAB.reshape(-1, ma * mb)], axis=1)


def safe_sum_up(*terms: np.ndarray) -> np.ndarray:
    """Upper bound on the exact sum of the given float arrays (elementwise)."""
    s = sum(terms)
    a = sum(np.abs(t) for t in terms)
    return round_up(s + 2 * gamma(len(terms) + 1) * a)


def safe_sum_down(*terms: np.ndarray) -> np.ndarray:
    s = sum(terms)
    a = sum(np.abs(t) for t in terms)
    return round_down(s - 2 * gamma(len(terms) + 1) * a)


# ---------------------------------------------------------------- inner points
def repair_points(ms: MomentStructure, X: np.ndarray, G0: np.ndarray, mu: float):
    """Moment matrices X (B, n, n) -> (y (B, m), e (B,), t (B,)): correlator vectors
    of proven members of Q_k, with y_true within e (inf-norm) of the stored y.
    t is the weight on Gamma0 (0 = X~ itself was proven PSD)."""
    X = np.asarray(X, dtype=np.float64)
    cls = ms.cls.ravel()
    B, n = X.shape[0], ms.n
    idx = (np.arange(B)[:, None] * ms.G + cls[None, :]).ravel()
    sums = np.bincount(idx, weights=X.reshape(B, -1).ravel(), minlength=B * ms.G).reshape(B, ms.G)
    vals = sums / ms.counts
    vals[:, ms.fixed_mask] = ms.fixed_vals[ms.fixed_mask]
    Xt = vals[:, cls].reshape(B, n, n)              # exact: one stored value per group
    assert affine_feasible(ms, Xt).all()
    lam = lam_min_lower(Xt)
    lam = np.where(np.isfinite(lam), lam, -np.inf)
    t = np.where(lam >= 0, 0.0, -lam / (mu - lam))
    t = np.minimum(1.0, round_up(t * (1 + 8 * UNIT)))  # computed t >= the real t*
    t = np.where(np.isfinite(t), t, 1.0)
    y = corr_moments(ms, Xt)                       # (B, m), rounded
    y0 = corr_moments(ms, G0[None])[0]
    # cg_moments_to_corr: EAB = 4 pAB - 2 pA - 2 pB + 1, 4 roundings, |terms| <= 9 max|p|
    amax = np.maximum(1.0, np.abs(Xt).max(axis=(1, 2)))
    e_conv = gamma(4) * 9.0 * amax
    # the point is the exact (1 - t) X~ + t Gamma0 for the stored float t; computing
    # fl(1 - t), two products and a sum: <= gamma_4 (|y| + |y0|) per coordinate
    ym = (1 - t)[:, None] * y + t[:, None] * y0
    e = e_conv + gamma(4) * (np.abs(y).max(1) + np.abs(y0).max() + e_conv)
    return ym, round_up(2 * e), t


# ---------------------------------------------------------------- library
@dataclass
class Library:
    """Certified cuts and inner points of one level, in correlator coordinates."""
    sc: Scenario
    P: np.ndarray                                   # (|G|, m, m) relabellings
    C: np.ndarray = None                            # (N, m) cut normals
    b: np.ndarray = None                            # (N,) cut offsets (rigorous)
    Y: np.ndarray = None                            # (M, m) inner points
    e: np.ndarray = None                            # (M,) their error bounds
    stats: dict = field(default_factory=dict)

    @classmethod
    def empty(cls, sc: Scenario, orbits: bool = True):
        m = dim(sc)
        P = relabelling_group(sc) if orbits else np.eye(m)[None]
        return cls(sc, P, np.zeros((0, m)), np.zeros(0), np.zeros((0, m)), np.zeros(0))

    def add_cuts(self, cg: np.ndarray, bound: np.ndarray):
        """Certified upper bounds 'bound' on c0 + cg . p over Q_k."""
        ok = np.isfinite(bound)
        d0, d, err = cg_to_corr(self.sc, cg[ok])
        b = safe_sum_up(bound[ok], -d0, err)
        self.C = np.concatenate([self.C, d])
        self.b = np.concatenate([self.b, b])

    def add_points(self, y: np.ndarray, e: np.ndarray):
        self.Y = np.concatenate([self.Y, y])
        self.e = np.concatenate([self.e, e])

    # -------------------------------------------------------- bounds for one direction
    def _orbit(self, c: np.ndarray) -> np.ndarray:
        """(|G|, m): P^T c for every P (exact: signed permutation)."""
        return np.einsum("gji,j->gi", self.P, c)

    def upper(self, c: np.ndarray, K: int = 256) -> tuple[float, int]:
        """Rigorous upper bound on max c.y over Q_k (box bound if no cuts help), and
        the number of cuts in the LP."""
        box = float(round_up(np.abs(c).sum() * (1 + 2 * gamma(len(c)))))
        N = len(self.b)
        if N == 0:
            return box, 0
        Oc = self._orbit(c)                               # (|G|, m)
        # alignment of cut P d_i with c is d_i . (P^T c); score = cosine
        S = (Oc @ self.C.T) / (np.linalg.norm(self.C, axis=1)[None, :] * np.linalg.norm(c) + 1e-300)
        k = min(K, S.size)
        flat = np.argpartition(-S.ravel(), k - 1)[:k]
        g, i = np.unravel_index(flat, S.shape)
        keep = S[g, i] > 0
        g, i = g[keep], i[keep]
        if len(i) == 0:
            return box, 0
        Ck = np.einsum("gij,gj->gi", self.P[g], self.C[i])   # cuts P_g d_i, exact
        bk = self.b[i]
        alpha = _lp_alpha(c, Ck, bk)
        if alpha is None:
            return box, len(i)
        r = c - Ck.T @ alpha
        kk = len(i) + len(c) + 2
        Ec = 2 * gamma(kk) * (np.abs(bk) @ alpha + np.abs(r).sum() + np.abs(c).sum()
                              + np.abs(Ck).sum(1) @ alpha)
        U = float(round_up(bk @ alpha + np.abs(r).sum() + Ec))
        return min(U, box), len(i)

    def lower(self, c: np.ndarray) -> float:
        """Rigorous lower bound on max c.y over Q_k from the (orbits of the) inner points."""
        if len(self.e) == 0:
            return -np.inf
        Oc = self._orbit(c)                               # value of P y_j is (P^T c) . y_j
        V = Oc @ self.Y.T                                 # (|G|, M)
        j = int(np.argmax(V.max(0)))
        g = int(np.argmax(V[:, j]))
        m = len(c)
        E = (gamma(m + 2) * (np.abs(Oc[g]) @ np.abs(self.Y[j])) + np.abs(c).sum() * self.e[j])
        return float(round_down(V[g, j] - 2 * E))


def _lp_alpha(c, Ck, bk):
    """argmin_{alpha >= 0} b^T alpha + ||c - Ck^T alpha||_1 (HiGHS). None on failure."""
    from scipy.optimize import linprog
    K, m = Ck.shape
    # variables [alpha (K), t (m)]: min b.alpha + 1.t,  |c - Ck^T alpha| <= t
    cost = np.concatenate([bk, np.ones(m)])
    A = np.block([[-Ck.T, -np.eye(m)], [Ck.T, -np.eye(m)]])
    rhs = np.concatenate([-c, c])
    res = linprog(cost, A_ub=A, b_ub=rhs, bounds=(0, None), method="highs")
    if res.status != 0:
        return None
    return np.maximum(res.x[:K], 0.0)


# ---------------------------------------------------------------- screening rules
def screen(lib: Library, cg: np.ndarray, L: np.ndarray, Lmin: np.ndarray,
           delta_rel: float = 1e-4, K: int = 256):
    """Screen a batch of CG instances. Returns dict of arrays: upper, lower (rigorous
    bounds on beta_k), label in {+1: rule 1 (no violation), -1: rule 2 (exceeds),
    0: unsettled}, and the number of cuts used."""
    cg = np.atleast_2d(cg)
    d0, d, err = cg_to_corr(lib.sc, cg)
    B = len(cg)
    up, lo, ncut = np.empty(B), np.empty(B), np.zeros(B, int)
    for k in range(B):
        u, ncut[k] = lib.upper(d[k], K)
        up[k] = safe_sum_up(np.array(d0[k]), np.array(u), np.array(err[k]))
        l = lib.lower(d[k])
        lo[k] = safe_sum_down(np.array(d0[k]), np.array(l), -np.array(err[k])) if np.isfinite(l) else -np.inf
    eps = delta_rel * (L - Lmin)
    label = np.where(up <= L + eps, 1, np.where(lo > L + eps, -1, 0))
    return {"upper": up, "lower": lo, "label": label, "cuts": ncut}
