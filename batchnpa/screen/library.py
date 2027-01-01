r"""Certificate reuse across a batch: cuts, inner points, and the screening rules.

Everything is in correlator coordinates y in [-1, 1]^m (see ``geometry``), where the
level-k set Q_k is invariant under the relabelling group G (signed permutations).

Cuts (outer). A certified instance (cg_i, bound_i) gives d_i . y <= b_i on Q_k with
b_i = bound_i - d0_i + err_i rounded up. Because P^T in G for every P in G, the whole
orbit (P d_i, b_i) is valid too. For a new direction c and any alpha >= 0,

    c . y = (c - C^T alpha) . y + alpha^T C y <= ||c - C^T alpha||_1 + b^T alpha =: U(c; alpha)

on Q_k (|y_j| <= 1). The best alpha is an LP (dual: max c.y over the outer polytope
{C y <= b} cap box). We take the K orbit cuts best aligned with c, solve the LP
(dense dual simplex by default, see _lp_alpha) and then evaluate U for the returned
alpha (clipped >= 0) with a rigorous rounding bound: the LP solve itself need not
be exact.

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
from .geometry import (affine_feasible, cg_to_corr, corr_moments, dim, gamma, has_product_rows, interior_point,
                       relabelling_group, static_walls, U as UNIT)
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
def _signed_perms(P: np.ndarray):
    """(|G|, m, m) signed-permutation matrices -> perm, sign with (P_g v)_i = sign[g,i] v[perm[g,i]]."""
    perm = np.abs(P).argmax(axis=2)
    sign = np.take_along_axis(P, perm[:, :, None], axis=2)[:, :, 0]
    return perm, sign


class _OrbitIndex:
    r"""Orbit images stored near the canonical chamber, so a query needs one small
    matrix product instead of a scan over every orbit (|G| m N flops per query).

    Queries c are canonical: c . r >= (P_g c) . r for all g (r a unit vector). If an
    image y = P_g v (unit) is within eps of c, then for every g',
    (P_g' y) . r <= (P_g' c) . r + eps <= c . r + eps <= y . r + 2 eps, so y is within
    margin 2 eps of the best alignment of v's orbit with r. Storing, for every row v,
    all images with margin <= tau therefore finds every image within tau / 2 of c
    exactly; images further away (weaker candidates) may be missed. Missing a
    candidate never affects soundness, only tightness. tau = 0.3 keeps ~180 of the
    4608 images per row for 3322 and 98 % of the true top-256 (measured).

    Rows are scored as given (unit for cuts: cosine ranking; raw for points). The
    top K is exact over the stored images: block maxima select the K best blocks of
    BLOCK images, which contain the K best images."""
    BLOCK = 32

    def __init__(self, lib: "Library", tau: float, cap: int | None = None):
        self.lib, self.tau, self.cap = lib, tau, cap   # cap: at most this many images per row
        self.rn = lib.r / np.linalg.norm(lib.r)
        m = len(lib.r)
        self.V = np.zeros((0, m), np.float32)
        self.i = np.zeros(0, np.int64)
        self.g = np.zeros(0, np.int64)
        self._dev = None

    def add(self, V: np.ndarray, offset: int):
        """Index rows V (canonical; row k is library row offset + k)."""
        if len(V) == 0:
            return
        lib = self.lib
        Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-300)
        Or = lib.orbit_t(self.rn)                                   # (|G|, m)
        marg = (Vn @ Or.T).max(1, keepdims=True) - Vn @ Or.T       # (n, |G|) margin to the best
        if self.cap is not None and self.cap < marg.shape[1]:
            g = np.argpartition(marg, self.cap - 1, axis=1)[:, :self.cap]
            k = np.repeat(np.arange(len(V)), self.cap)
            g = g.ravel()
            ok = marg[k, g] <= self.tau
            k, g = k[ok], g[ok]
        else:
            k, g = np.nonzero(marg <= self.tau)
        self.V = np.concatenate([self.V, lib._apply(g, V[k]).astype(np.float32)])
        self.i = np.concatenate([self.i, offset + k])
        self.g = np.concatenate([self.g, g])
        self._dev = None

    def __len__(self):
        return len(self.i)

    def query(self, D: np.ndarray, K: int, budget_bytes: float = 2.5e8):
        """Top-K stored images per query row of D: (i (B, k), g (B, k), score (B, k)),
        best first; None if empty. JAX if installed (GPU if present), else numpy."""
        M = len(self.i)
        if M == 0:
            return None
        k = min(K, M)
        D32 = np.asarray(D, np.float32)
        try:
            import jax.numpy as jnp
        except ImportError:
            S = D32 @ self.V.T
            top = np.argpartition(-S, k - 1, axis=1)[:, :k] if k < M else np.tile(np.arange(M), (len(D), 1))
            sc = np.take_along_axis(S, top, 1)
            o = np.argsort(-sc, axis=1)
            top, sc = np.take_along_axis(top, o, 1), np.take_along_axis(sc, o, 1)
            return self.i[top], self.g[top], sc
        Bk = self.BLOCK
        if self._dev is None:                        # pad to a power of two of blocks: few compiles
            nb = max(1, 1 << (-(-M // Bk) - 1).bit_length())
            Vp = np.zeros((nb * Bk, self.V.shape[1]), np.float32)
            Vp[:M] = self.V                          # padding rows score 0 and are dropped later
            self._dev = jnp.asarray(Vp.reshape(nb, Bk, -1))
        nb = self._dev.shape[0]
        kb = min(k, nb)
        f = _index_fn(kb, k)
        q = max(1, min(256, int(budget_bytes // (4 * nb * Bk))))
        B = len(D32)
        Dp = np.concatenate([D32, np.zeros((-B % q, D32.shape[1]), np.float32)])
        parts = [f(jnp.asarray(Dp[s:s + q]), self._dev) for s in range(0, len(Dp), q)]
        sc = np.concatenate([np.asarray(p[0]) for p in parts])[:B]
        j = np.concatenate([np.asarray(p[1]) for p in parts])[:B]
        sc = np.where(j < M, sc, 0.0)                # padding rows: score 0, dropped by score > 0
        j = np.minimum(j, M - 1)
        return self.i[j], self.g[j], sc


_INDEX_FNS: dict = {}


def _index_fn(kb: int, k: int):
    if (kb, k) not in _INDEX_FNS:
        import jax
        import jax.numpy as jnp

        @jax.jit
        def f(D, V):                                             # D (q, m), V (nb, Bk, m)
            S = jnp.einsum("qm,nbm->qnb", D, V)
            Bk = S.shape[2]
            _, bi = jax.lax.top_k(S.max(2), kb)                  # best blocks
            sub = jnp.take_along_axis(S, bi[:, :, None], axis=1).reshape(S.shape[0], -1)
            val, j = jax.lax.top_k(sub, k)
            return val, jnp.take_along_axis(bi, j // Bk, axis=1) * Bk + j % Bk
        _INDEX_FNS[(kb, k)] = f
    return _INDEX_FNS[(kb, k)]


@dataclass
class Library:
    """Certified cuts and inner points of one level, in correlator coordinates.

    Orbits: since beta_k(P c) = beta_k(c) for every relabelling P, a query c is first
    mapped to its canonical form c* = P_h c (the image best aligned with a fixed
    generic reference vector r; a Dirichlet-domain choice, so nearby directions get
    the same P_h). Library cuts and points are stored in canonical form too. Candidates
    are ranked by their best orbit image, max_g (P_g v) . c, in float32 (one matrix
    product, |G| m N flops), and only the `pre` best are expanded in FP64. (Ranking
    by canonical forms alone was tried: much cheaper, but nearby directions often fall
    in different chambers, and the settled fraction dropped from 0.55 to 0.36 at N = 4096.)

    tau: with tau set (default), cuts and points are also kept in an _OrbitIndex
    (images near the canonical chamber), and screen() ranks with it: one small matrix
    product per query instead of the full orbit scan (~100x less work for 3322).
    tau=None ranks by the full orbit scan."""
    sc: Scenario
    perm: np.ndarray                                # (|G|, m)
    sign: np.ndarray                                # (|G|, m)
    r: np.ndarray                                   # (m,) reference direction
    C: np.ndarray = None                            # (N, m) canonical cut normals
    Cn: np.ndarray = None                           # (N, m) unit versions
    b: np.ndarray = None                            # (N,) cut offsets (rigorous)
    Y: np.ndarray = None                            # (M, m) canonical inner points
    e: np.ndarray = None                            # (M,) their error bounds
    stats: dict = field(default_factory=dict)
    _c32: np.ndarray = None
    _y32: np.ndarray = None
    tau: float | None = 0.3
    cut_index: _OrbitIndex = None
    point_index: _OrbitIndex = None
    N: np.ndarray = None                            # static walls N y <= h (every transfer LP)
    h: np.ndarray = None

    @classmethod
    def empty(cls, sc: Scenario, orbits: bool = True, seed: int = 7, tau: float | None = 0.3,
              point_cap: int | None = 128, static: str | None = None, level=None):
        """level: the NPA level whose values the library bounds (the last one, if several are run).
        static: rows added to every transfer LP (geometry.static_walls): "ns+tsirelson", "tsirelson" or "none".
        By default the level decides: the no-signalling rows are used if it contains every row A_x B_y. They are
        not valid at level 1, so without a level only the Tsirelson rows are used, which hold at every level."""
        m = dim(sc)
        P = relabelling_group(sc) if orbits else np.eye(m)[None]
        perm, sign = _signed_perms(P)
        r = np.random.default_rng(seed).standard_normal(m)
        z = np.zeros((0, m))
        lib = cls(sc, perm, sign, r, z, z, np.zeros(0), z, np.zeros(0), tau=tau)
        products = level is not None and has_product_rows(sc, level)
        if static is None:
            static = "ns+tsirelson" if products else "tsirelson"
        if static not in ("ns+tsirelson", "tsirelson", "none"):
            raise ValueError(f"unknown static walls {static!r}")
        if static == "ns+tsirelson" and level is not None and not products:
            raise ValueError(f"the no-signalling walls are not valid at level {level}")
        lib.N, lib.h = (z, np.zeros(0)) if static == "none" else static_walls(sc, static != "tsirelson")
        if tau is not None:
            # points: rule 2 needs only a few good images; their orbits are far more
            # symmetric (~700 images within tau=0.3 per point vs ~180 per cut), so cap them:
            # 128 keeps every rule-2 instance of the 3322 replay, 32 loses some (measured)
            lib.cut_index, lib.point_index = _OrbitIndex(lib, tau), _OrbitIndex(lib, tau, cap=point_cap)
        return lib

    def snapshot(self) -> "Library":
        """A view frozen at the current size, safe to screen from another thread while
        cuts or points are added here (adding replaces arrays, never mutates them)."""
        import copy
        import dataclasses
        return dataclasses.replace(self, cut_index=copy.copy(self.cut_index),
                                   point_index=copy.copy(self.point_index))

    def lite(self) -> "Library":
        """A copy without the orbit indices (device arrays) or float32 caches: what
        worker processes need to compute bounds from ranked candidates."""
        import dataclasses
        return dataclasses.replace(self, cut_index=None, point_index=None, _c32=None, _y32=None)

    @property
    def order(self) -> int:
        return len(self.perm)

    def images(self, V: np.ndarray) -> np.ndarray:
        """(B, m) -> (B, |G|, m): every P_g v (exact)."""
        return self.sign[None] * V[:, self.perm]

    def orbit_t(self, c: np.ndarray) -> np.ndarray:
        """(|G|, m): rows P_g^T c, so that (P_g v) . c = v . (P_g^T c) (exact)."""
        O = np.empty((self.order, len(c)))
        np.put_along_axis(O, self.perm, self.sign * c[None, :], axis=1)
        return O

    def _apply(self, g: np.ndarray, V: np.ndarray) -> np.ndarray:
        """Rows P_{g_k} v_k (exact)."""
        return self.sign[g] * np.take_along_axis(V, self.perm[g], axis=1)

    def canonical(self, V: np.ndarray) -> np.ndarray:
        """(B, m) -> (B, m): the orbit image of each row best aligned with r (exact)."""
        V = np.atleast_2d(V)
        g = (V @ self.orbit_t(self.r).T).argmax(axis=1)
        return self._apply(g, V)

    def add_cuts(self, cg: np.ndarray, bound: np.ndarray):
        """Certified upper bounds 'bound' on c0 + cg . p over Q_k."""
        ok = np.isfinite(bound)
        d0, d, err = cg_to_corr(self.sc, cg[ok])
        b = safe_sum_up(bound[ok], -d0, err)
        d = self.canonical(d)
        dn = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-300)
        if self.cut_index is not None:
            self.cut_index.add(dn, len(self.b))
        self.C = np.concatenate([self.C, d])
        self.Cn = np.concatenate([self.Cn, dn])
        self.b = np.concatenate([self.b, b])

    def add_points(self, y: np.ndarray, e: np.ndarray):
        y = self.canonical(y)
        if self.point_index is not None:
            self.point_index.add(y, len(self.e))
        self.Y = np.concatenate([self.Y, y])
        self.e = np.concatenate([self.e, e])

    @property
    def Cn32(self):
        if self._c32 is None or len(self._c32) != len(self.Cn):
            self._c32 = self.Cn.astype(np.float32)
        return self._c32

    @property
    def Y32(self):
        if self._y32 is None or len(self._y32) != len(self.Y):
            self._y32 = self.Y.astype(np.float32)
        return self._y32

    def rank_batch(self, V32: np.ndarray, D: np.ndarray, pre: int, K: int, normalize: bool,
                   budget_bytes: float = 2.5e8):
        """For each query c (rows of D): the K orbit images P_g v_i with the largest
        scores (P_g v_i) . c, searched over the full orbits of the `pre` rows whose
        best image scores highest. JAX (jit; GPU if present), float32, everything on
        device; queries are chunked so the (b, N, |G|) scores fit the budget.
        Returns (i (B, k), g (B, k), score (B, k)), best first, or None if V32 is empty."""
        N = len(V32)
        if N == 0:
            return None
        p = min(pre, N)
        k = min(K, p * self.order)
        if normalize:
            D = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-300)
        O = np.stack([self.orbit_t(c) for c in D]).astype(np.float32)    # (B, |G|, m)
        b = max(1, min(64, int(budget_bytes // (4 * N * self.order))))
        f = _rank_fn(p, k)
        import jax.numpy as jnp
        Vj = jnp.asarray(V32)
        B = len(O)
        O = np.concatenate([O, np.zeros((-B % b,) + O.shape[1:], np.float32)])  # one shape: one compile
        parts = [f(Vj, jnp.asarray(O[s:s + b])) for s in range(0, len(O), b)]
        return tuple(np.concatenate([np.asarray(q[j]) for q in parts])[:B] for j in range(3))

    def _best_image_scores(self, V32: np.ndarray, c: np.ndarray, chunk: int = 2048) -> np.ndarray:
        """(N,) max_g (P_g v_i) . c for every row, in float32 (used only to rank)."""
        Ot = self.orbit_t(c).astype(np.float32).T          # (m, |G|)
        return np.concatenate([(V32[s:s + chunk] @ Ot).max(1) for s in range(0, len(V32), chunk)]
                              or [np.zeros(0, np.float32)])

    # -------------------------------------------------------- bounds for one canonical direction
    def ranked_cuts(self, c: np.ndarray, K: int, pre: int, idx=None):  # numpy fallback
        """The K orbit images of cuts best aligned with c (by cosine), best first, among
        the full orbits of the `pre` cuts whose best image aligns best with c (float32
        ranking; the returned cuts are exact). Returns (Ck (k, m), bk (k,))."""
        N = len(self.b)
        if N == 0:
            return np.zeros((0, len(c))), np.zeros(0)
        cn = c / (np.linalg.norm(c) + 1e-300)
        if idx is None:
            s = self._best_image_scores(self.Cn32, cn)
            p = min(pre, N)
            idx = np.argpartition(-s, p - 1)[:p] if p < N else np.arange(N)
        S = self.Cn32[idx] @ self.orbit_t(cn).astype(np.float32).T   # (p, |G|): (P_g d_i).c/|d_i|
        k = min(K, S.size)
        flat = np.argpartition(-S.ravel(), k - 1)[:k] if k < S.size else np.arange(S.size)
        flat = flat[np.argsort(-S.ravel()[flat])]
        i, g = np.unravel_index(flat, S.shape)
        keep = S[i, g] > 0
        i, g = idx[i[keep]], g[keep]
        return self._apply(g, self.C[i]), self.b[i]

    def upper(self, c: np.ndarray, Ks=(256,), pre: int = 256, target: float = -np.inf,
              cand=None, lp: str = "dsimplex"):
        """Rigorous upper bound on max c.y over Q_k. Tries the cut counts in Ks (the
        best-aligned prefix of one ranking) in order and stops as soon as the bound is
        <= target. cand = (i, g, score) from rank_batch, else ranked here (numpy).
        lp: the transfer-LP method (see _lp_alpha). Returns (U, cuts used)."""
        box = float(round_up(np.abs(c).sum() * (1 + 2 * gamma(len(c)))))
        best, used = box, 0
        if cand is None:
            Call, ball = self.ranked_cuts(c, max(Ks), pre)
        else:
            i, g, sc = cand
            keep = sc > 0
            Call, ball = self._apply(g[keep], self.C[i[keep]]), self.b[i[keep]]
        n0 = len(self.h)
        Call, ball = np.concatenate([self.N, Call]), np.concatenate([self.h, ball])
        if lp == "dsimplex":                 # one solve: the cuts of the next step are only added
            if len(ball) == 0:
                return best, 0
            alpha, rows = _dual_simplex_cascade(c, Call, ball, [n0 + K for K in Ks], target)
            return min(best, _rigorous_U(c, Call, ball, alpha)), max(0, rows - n0)
        for K in Ks:
            Ck, bk = Call[:n0 + K], ball[:n0 + K]
            if len(bk) == 0:
                break
            alpha = _lp_alpha(c, Ck, bk, lp, target)
            used = len(bk) - n0
            if alpha is not None:
                best = min(best, _rigorous_U(c, Ck, bk, alpha))
            if best <= target or n0 + K >= len(ball):
                break
        return best, used

    def lower(self, c: np.ndarray, pre: int = 64, cand=None) -> float:
        """Rigorous lower bound on max c.y over Q_k from inner points and their orbits.
        cand = (j, g, score) from rank_batch (a few best images, re-evaluated in FP64),
        else searched here (numpy)."""
        M = len(self.e)
        if M == 0:
            return -np.inf
        if cand is None:
            s = self._best_image_scores(self.Y32, c)
            p = min(pre, M)
            idx = np.argpartition(-s, p - 1)[:p] if p < M else np.arange(M)
            V = self.Y[idx] @ self.orbit_t(c).T           # (p, |G|): c . P_g y_j
            j, g = np.unravel_index(int(V.argmax()), V.shape)
            js, gs = idx[[j]], np.array([g])
        else:
            js, gs = cand[0], cand[1]
        Yc = self._apply(gs, self.Y[js])                   # exact images
        v = Yc @ c
        E = gamma(len(c) + 2) * (np.abs(Yc) @ np.abs(c)) + np.abs(c).sum() * self.e[js]
        return float(round_down(v - 2 * E).max())


_RANK_FNS: dict = {}


def _rank_fn(p: int, k: int):
    if (p, k) not in _RANK_FNS:
        import jax
        import jax.numpy as jnp

        @jax.jit
        def f(V, O):
            S = jnp.einsum("nm,bgm->bng", V, O)                    # (b, N, |G|)
            ci = jax.lax.top_k(S.max(axis=2), p)[1]                # (b, p) best rows
            Ssub = jnp.take_along_axis(S, ci[:, :, None], axis=1)  # (b, p, |G|)
            G = S.shape[2]
            val, fi = jax.lax.top_k(Ssub.reshape(S.shape[0], -1), k)
            return jnp.take_along_axis(ci, fi // G, axis=1), fi % G, val
        _RANK_FNS[(p, k)] = f
    return _RANK_FNS[(p, k)]


def _rigorous_U(c, Ck, bk, alpha) -> float:
    """b^T alpha + ||c - Ck^T alpha||_1 for alpha >= 0, rounded up rigorously."""
    use = alpha > 0                          # at most m rows for a vertex solution
    Ck, bk, alpha = Ck[use], bk[use], alpha[use]
    r = c - Ck.T @ alpha
    kk = len(bk) + len(c) + 2
    Ec = 2 * gamma(kk) * (np.abs(bk) @ alpha + np.abs(r).sum() + np.abs(c).sum()
                          + np.abs(Ck).sum(1) @ alpha)
    return float(round_up(bk @ alpha + np.abs(r).sum() + Ec))


LP_METHODS = ("dsimplex", "highs-ds", "highs-ipm", "mosek-primal", "mosek-dual", "mosek-ipm")


def _lp_alpha(c, Ck, bk, method: str = "dsimplex", target: float = -np.inf):
    """argmin_{alpha >= 0} b^T alpha + ||c - Ck^T alpha||_1, via its dual
    max c.y s.t. Ck y <= bk, -1 <= y <= 1 (m variables). alpha = the multipliers of
    the cut rows. None on failure. Any alpha >= 0 is valid (U is evaluated
    rigorously afterwards), so the method only changes speed and tightness.
    method: 'dsimplex' (dense dual simplex below; may stop early at target),
    'highs-ds' / 'highs-ipm' (scipy), 'mosek-primal' / 'mosek-dual' / 'mosek-ipm'."""
    if method == "dsimplex":
        return _dual_simplex_alpha(c, Ck, bk, target)
    if method.startswith("mosek"):
        return _mosek_alpha(c, Ck, bk, method[6:])
    from scipy.optimize import linprog
    # presolve only pays off for small LPs (measured: K = 1024 is 10 vs 17 ms without it)
    res = linprog(-c, A_ub=Ck, b_ub=bk, bounds=(-1, 1), method=method,
                  options={"presolve": len(bk) <= 256})
    if res.status != 0:
        return None
    return np.maximum(-res.ineqlin.marginals, 0.0)


def _dual_simplex_alpha(c, Ck, bk, target=-np.inf, tol=1e-10):
    """_dual_simplex_cascade with all rows from the start."""
    return _dual_simplex_cascade(c, Ck, bk, [len(bk)], target, tol)[0]


def _dual_simplex_cascade(c, Ck, bk, Rs, target=-np.inf, tol=1e-10):
    """Dense dual simplex for max c.y s.t. Ck y <= bk, |y| <= 1, on an active set of
    m rows (cuts or box faces). The LPs are skinny (m ~ 15 columns, K <= ~1e3 rows),
    so a solver call to HiGHS/MOSEK is mostly overhead; this is ~10x faster.

    Starts at the box vertex y = sign(c), whose multipliers |c| are dual feasible.
    Each pivot brings in the most violated row (by distance) and keeps the multipliers
    lam >= 0, so every iterate's cut multipliers are a valid alpha, with
    U(alpha) <= b_W . lam (the box multipliers only overpay the l1 term). Stops at
    primal feasibility (optimal), when b_W . lam <= target (enough for rule 1), or at
    an iteration cap (degenerate cycling): all three return a usable alpha.

    Rs: increasing row counts. Pricing sees the first Rs[0] rows until they are satisfied,
    then the first Rs[1], and so on; the basis is kept, since adding rows leaves it dual
    feasible. Returns (alpha, rows priced)."""
    K, m = Ck.shape
    A = np.vstack([np.eye(m), -np.eye(m), Ck])
    b = np.concatenate([np.ones(2 * m), bk])
    nrm = np.concatenate([np.ones(2 * m), np.sqrt(np.einsum("ij,ij->i", Ck, Ck)) + 1e-300])
    An, bn = A / nrm[:, None], b / nrm
    W = np.where(c >= 0, np.arange(m), m + np.arange(m))
    Minv = np.diag(np.where(c >= 0, 1.0, -1.0))
    lam = np.abs(c).astype(float)
    stop = target - 1e-9 * (1 + abs(target)) if np.isfinite(target) else -np.inf
    Rs = [min(R, K) for R in Rs]
    j = 0
    for it in range(20 * m + K):
        if b[W] @ lam <= stop:
            break
        y = Minv @ b[W]
        R = 2 * m + Rs[j]
        s = bn[:R] - An[:R] @ y
        r = int(np.argmin(s))
        while s[r] >= -tol * (1 + abs(bn[r])) and j + 1 < len(Rs) and Rs[j] < K:
            j += 1                           # satisfied: price the next block too
            lo, R = R, 2 * m + Rs[j]
            if R > lo:
                s2 = bn[lo:R] - An[lo:R] @ y
                r2 = int(np.argmin(s2))
                s = np.concatenate([s, s2])
                r = lo + r2 if s2[r2] < s[r] else r
        if s[r] >= -tol * (1 + abs(bn[r])):
            break
        u = Minv.T @ A[r]
        pos = u > 1e-12
        if not pos.any():
            break                            # primal infeasible (cannot happen for valid cuts)
        ratios = np.where(pos, lam / np.where(pos, u, 1.0), np.inf)
        k = int(np.argmin(ratios))
        lam = np.maximum(lam - ratios[k] * u, 0.0)
        lam[k] = ratios[k]
        # Sherman-Morrison for row k of A[W] replaced by A[r] (denominator u[k] > 0)
        Minv -= np.outer(Minv[:, k], (A[r] - A[W[k]]) @ Minv) / u[k]
        W[k] = r
        if it % 25 == 24:                    # refactor to keep the inverse accurate
            Minv = np.linalg.inv(A[W])
            lam = np.maximum(Minv.T @ c, 0.0)
    alpha = np.zeros(K)
    cut = W >= 2 * m
    alpha[W[cut] - 2 * m] = lam[cut]
    return alpha, Rs[j]


_MOSEK_ENV = None


def _mosek_alpha(c, Ck, bk, opt: str):
    """The same LP with MOSEK (single thread, no presolve). opt: primal | dual | ipm."""
    import mosek
    global _MOSEK_ENV
    if _MOSEK_ENV is None:
        _MOSEK_ENV = mosek.Env()
    O = mosek.optimizertype
    o = {"primal": O.primal_simplex, "dual": O.dual_simplex, "ipm": O.intpnt}[opt]
    K, m = Ck.shape
    with _MOSEK_ENV.Task() as t:
        t.putintparam(mosek.iparam.num_threads, 1)
        t.putintparam(mosek.iparam.optimizer, o)
        t.putintparam(mosek.iparam.presolve_use, mosek.presolvemode.off)
        if o == O.intpnt:
            t.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        t.appendvars(m)
        t.appendcons(K)
        t.putvarboundsliceconst(0, m, mosek.boundkey.ra, -1.0, 1.0)
        t.putclist(range(m), (-c).tolist())
        rows, cols = np.nonzero(Ck)
        t.putaijlist(rows.tolist(), cols.tolist(), Ck[rows, cols].tolist())
        t.putconboundlist(range(K), [mosek.boundkey.up] * K, [-np.inf] * K, bk.tolist())
        t.putobjsense(mosek.objsense.minimize)
        t.optimize()
        st = mosek.soltype.itr if o == O.intpnt else mosek.soltype.bas
        if t.getsolsta(st) != mosek.solsta.optimal:
            return None
        return np.maximum(np.array(t.getsucslice(st, 0, K)), 0.0)


# ---------------------------------------------------------------- screening rules
def _bounds(lib, d0, d, err, thr, cuts, pts, Ks, pre, pre_points, lp):
    """Per-instance lower and upper bounds (the screen() loop; module level so that
    worker processes can run it). Returns (upper, lower, cuts used)."""
    B = len(d)
    up, lo, ncut = np.full(B, np.inf), np.full(B, -np.inf), np.zeros(B, int)
    pick = lambda r, k: None if r is None else tuple(x[k] for x in r)
    for k in range(B):
        l = lib.lower(d[k], pre_points, pick(pts, k))
        if np.isfinite(l):
            lo[k] = safe_sum_down(np.array(d0[k]), np.array(l), -np.array(err[k]))
        if lo[k] > thr[k]:
            continue                         # rule 2; upper not needed
        # rule 1 holds iff d0 + u + err (rounded up) <= thr: aim u at a safe target
        target = thr[k] - d0[k] - err[k] - 1e-12 * (abs(thr[k]) + abs(d0[k]) + err[k])
        u, ncut[k] = lib.upper(d[k], Ks, pre, target, pick(cuts, k), lp)
        up[k] = safe_sum_up(np.array(d0[k]), np.array(u), np.array(err[k]))
    return up, lo, ncut


def _settle_rows(lib, d0, d, err, lower0, eps, cuts, pts, Ks, lp):
    B = len(d)
    up, lo, ncut = np.empty(B), np.asarray(lower0, float).copy(), np.zeros(B, int)
    pick = lambda r, k: None if r is None else tuple(x[k] for x in r)
    for k in range(B):
        l = lib.lower(d[k], cand=pick(pts, k)) if pts is not None else -np.inf
        if np.isfinite(l):
            lo[k] = max(lo[k], safe_sum_down(np.array(d0[k]), np.array(l), -np.array(err[k])))
        target = lo[k] + eps[k] - d0[k] - err[k] - 1e-12 * (abs(lo[k]) + abs(d0[k]) + err[k])
        none = (np.zeros(0, int), np.zeros(0, int), np.zeros(0))
        u, ncut[k] = lib.upper(d[k], Ks, 0, target, none if cuts is None else pick(cuts, k), lp)
        up[k] = safe_sum_up(np.array(d0[k]), np.array(u), np.array(err[k]))
    return up, lo, ncut


def settle(lib: Library, cg: np.ndarray, lower0: np.ndarray, eps: np.ndarray, Ks=(64, 256, 1024),
           lp: str = "dsimplex", pool=None) -> dict:
    """Two-sided screening: proven (lower, upper) on the value of each instance from the
    library alone; an instance is settled when upper - lower <= eps. lower0: a proven lower
    bound known beforehand (e.g. the local bound). If every point in the library is a point of
    the quantum set, the interval holds for the quantum value itself, otherwise for the level
    of the points. Needs the orbit index (lib.tau set)."""
    import time
    t0 = time.perf_counter()
    cg = np.atleast_2d(cg)
    d0, d, err = cg_to_corr(lib.sc, cg)
    d = lib.canonical(d)
    cuts = lib.cut_index.query(d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-300), max(Ks))
    pts = lib.point_index.query(d, 8)
    t1 = time.perf_counter()
    B = len(cg)
    if pool is None or B < 2:
        up, lo, ncut = _settle_rows(lib, d0, d, err, lower0, eps, cuts, pts, Ks, lp)
    else:
        lite = lib.lite()
        sub = lambda r, s: None if r is None else tuple(x[s] for x in r)
        futs = [pool.submit(_settle_rows, lite, d0[s], d[s], err[s], lower0[s], eps[s], sub(cuts, s),
                            sub(pts, s), Ks, lp)
                for s in np.array_split(np.arange(B), min(B, getattr(pool, "_max_workers", 4)))]
        up, lo, ncut = (np.concatenate(x) for x in zip(*(f.result() for f in futs)))
    return {"upper": up, "lower": lo, "settled": up - lo <= eps, "cuts": ncut,
            "rank_s": t1 - t0, "bounds_s": time.perf_counter() - t1}


def screen(lib: Library, cg: np.ndarray, L: np.ndarray, Lmin: np.ndarray,
           delta_rel: float = 1e-4, Ks=(64, 256, 1024), pre: int = 256, pre_points: int = 64,
           rank_on_device: bool | None = None, lp: str = "dsimplex", pool=None):
    """Screen a batch of CG instances. Returns dict of arrays: upper, lower (rigorous
    bounds on beta_k), label in {+1: rule 1 (no violation), -1: rule 2 (exceeds),
    0: unsettled}, and the number of cuts in the last LP.

    Cascade per instance: lower bound first (rule 2 needs no LP), then LPs with
    increasing cut counts Ks until rule 1 holds. Candidates come from the orbit index
    (lib.tau set; JAX if installed, else numpy) or, with tau=None, from the full orbit
    scan (batched in JAX when installed; rank_on_device=None: auto). pool: an optional
    concurrent.futures executor (processes) for the per-instance bounds and LPs.
    rank_s / bounds_s split the time between ranking and bounds."""
    if np.isscalar(Ks):
        Ks = (int(Ks),)
    cg = np.atleast_2d(cg)
    d0, d, err = cg_to_corr(lib.sc, cg)
    d = lib.canonical(d)                     # beta_k is relabelling-invariant
    B = len(cg)
    eps = delta_rel * (L - Lmin)
    thr = L + eps
    # candidate ranking for the whole batch at once (JAX; the expensive |G| N m part)
    import time
    t0 = time.perf_counter()
    if rank_on_device is None:   # batched JAX beat per-instance numpy even on the laptop CPU
        try:
            import jax  # noqa: F401
            rank_on_device = True
        except ImportError:
            rank_on_device = False
    if lib.cut_index is not None:            # stored near-chamber images: one product per query
        cuts = lib.cut_index.query(d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-300), max(Ks))
        pts = lib.point_index.query(d, 8)
    elif rank_on_device:
        cuts = lib.rank_batch(lib.Cn32, d, pre, max(Ks), normalize=True)
        pts = lib.rank_batch(lib.Y32, d, pre_points, 8, normalize=False)
    else:
        cuts = pts = None        # ranked per instance in numpy
    t_rank = time.perf_counter() - t0
    if pool is None or B < 2:
        up, lo, ncut = _bounds(lib, d0, d, err, thr, cuts, pts, Ks, pre, pre_points, lp)
    else:                                    # LPs on CPU processes (they hold the GIL in threads)
        lite = lib.lite()
        parts = np.array_split(np.arange(B), min(B, 2 * getattr(pool, "_max_workers", 4)))
        sub = lambda r, s: None if r is None else tuple(x[s] for x in r)
        futs = [pool.submit(_bounds, lite, d0[s], d[s], err[s], thr[s], sub(cuts, s), sub(pts, s),
                            Ks, pre, pre_points, lp) for s in parts]
        res = [f.result() for f in futs]
        up, lo, ncut = (np.concatenate([r[j] for r in res]) for j in range(3))
    label = np.where(up <= thr, 1, np.where(lo > thr, -1, 0))
    return {"upper": up, "lower": lo, "label": label, "cuts": ncut,
            "rank_s": t_rank, "bounds_s": time.perf_counter() - t0 - t_rank}
