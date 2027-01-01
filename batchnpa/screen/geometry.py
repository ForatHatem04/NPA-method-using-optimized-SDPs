r"""Geometry of the level-k NPA set Q_k in correlator coordinates (binary outcomes).

Instances are stored in Collins–Gisin (CG) form, c0 + c_cg . p with p the
projector moments (pA(0|x), pB(0|y), pAB(00|xy)) in [0, 1]. For screening we use
correlator coordinates

    y = (<A_x>, <B_y>, <A_x B_y>) in [-1, 1]^m,   m = m_A + m_B + m_A m_B,

with A_x = 2 P_A(0|x) - 1 (and likewise for Bob), because there the box is
[-1, 1]^m and every relabelling of parties, inputs and outputs is a signed
permutation of y. Coordinates are ordered [A_x for x | B_y for y | A_x B_y for
x, y], which matches the CG layout without its constant.

    pA = (1 + <A>)/2,   pB = (1 + <B>)/2,   pAB = (1 + <A> + <B> + <AB>)/4

so  c0 + c_cg . p = d0 + d . y  with (d0, d) from ``cg_to_corr``.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product

import numpy as np

from ..builder.moment import MomentStructure
from ..builder.objectives import cg_words
from ..builder.operators import Scenario

from ..certify.verified import U, gamma  # noqa: E402,F401  (re-exported)


def _check_binary(sc: Scenario):
    if sc.outputs_a != 2 or sc.outputs_b != 2:
        raise ValueError("correlator screening needs binary outcomes (e.g. CHSH, I3322)")


def dim(sc: Scenario) -> int:
    return sc.inputs_a + sc.inputs_b + sc.inputs_a * sc.inputs_b


# ---------------------------------------------------------------- coordinates
def cg_to_corr(sc: Scenario, cg: np.ndarray):
    """CG vectors (B, n_cg) -> (d0 (B,), d (B, m), err (B,)) with

        |(c0 + c_cg . p) - (d0 + d . y)| <= err   for every y in [-1, 1]^m

    where (d0, d) are the computed floating-point values; err bounds their
    rounding (each coordinate is a short sum)."""
    _check_binary(sc)
    cg = np.atleast_2d(np.asarray(cg, dtype=np.float64))
    ma, mb = sc.inputs_a, sc.inputs_b
    c0 = cg[:, 0]
    cA = cg[:, 1:1 + ma]
    cB = cg[:, 1 + ma:1 + ma + mb]
    cAB = cg[:, 1 + ma + mb:].reshape(-1, ma, mb)
    d = np.concatenate([cA / 2 + cAB.sum(2) / 4,          # <A_x>
                        cB / 2 + cAB.sum(1) / 4,          # <B_y>
                        (cAB / 4).reshape(-1, ma * mb)], axis=1)
    d0 = c0 + cA.sum(1) / 2 + cB.sum(1) / 2 + cAB.sum((1, 2)) / 4
    # rounding: every computed number is a sum of at most K = 1 + ma + mb + ma*mb terms
    # (divisions by 2 and 4 are exact), so its error is <= gamma_K * sum|terms|. Each CG
    # coefficient enters at most 3 correlator coordinates and d0, and |y_j| <= 1, so the
    # total is <= 4 gamma_K ||c_cg||_1; we use a factor 2 more.
    K = 1 + ma + mb + ma * mb
    err = 8 * gamma(K) * np.abs(cg).sum(1)
    return d0, d, err


def cg_moments_to_corr(sc: Scenario, p: np.ndarray) -> np.ndarray:
    """CG moments (B, n_cg - 1) (no constant) -> correlator moments (B, m)."""
    ma, mb = sc.inputs_a, sc.inputs_b
    p = np.atleast_2d(p)
    pA, pB = p[:, :ma], p[:, ma:ma + mb]
    pAB = p[:, ma + mb:].reshape(-1, ma, mb)
    EA, EB = 2 * pA - 1, 2 * pB - 1
    EAB = 4 * pAB - 2 * pA[:, :, None] - 2 * pB[:, None, :] + 1
    return np.concatenate([EA, EB, EAB.reshape(-1, ma * mb)], axis=1)


def deterministic_corr(sc: Scenario) -> np.ndarray:
    """(2^(mA+mB), m) exact +-1 correlator vectors of deterministic strategies."""
    _check_binary(sc)
    ma, mb = sc.inputs_a, sc.inputs_b
    pts = []
    for a in product((1.0, -1.0), repeat=ma):
        for b in product((1.0, -1.0), repeat=mb):
            a_, b_ = np.array(a), np.array(b)
            pts.append(np.concatenate([a_, b_, np.outer(a_, b_).ravel()]))
    return np.array(pts)


def has_product_rows(sc: Scenario, level) -> bool:
    """Whether the NPA level contains every row A_x B_y, which the no-signalling walls need."""
    from ..builder.operators import ALICE, BOB, generating_words
    words = set(generating_words(sc, level))
    return all((a, b) in words for a in sc.ops(ALICE) for b in sc.ops(BOB))


def static_walls(sc: Scenario, ns: bool = True):
    r"""Inequalities N y <= h that hold on every Q_k, without solving any SDP.

    Tsirelson cuts (72 for 3322), valid at every level k >= 1: for two settings of each
    party, |s_00 E_00 + s_01 E_01 + s_10 E_10 + s_11 E_11| <= 2 sqrt(2) for signs with
    product -1. Level-1 proof: with unit vectors a_x, b_y (rows A_x, B_y of a PSD matrix with
    unit diagonal in observable form) and signs moved into the vectors,
    a_0.(b_0 + b_1) + a_1.(b_0 - b_1) <= |b_0 + b_1| + |b_0 - b_1|
    <= sqrt(2 (|b_0 + b_1|^2 + |b_0 - b_1|^2)) = 2 sqrt(2) (Tsirelson, 1980).

    No-signalling rows (36), i.e. p(ab|xy) >= 0: (1 + a <A_x> + b <B_y> + ab <A_x B_y>)/4 >= 0.
    They need the row A_x B_y, so they hold at every level containing 1+AB (each p(ab|xy) is
    the squared norm of (projector a of A_x)(projector b of B_y)|psi>, a combination of the
    rows 1, A_x, B_y, A_x B_y), but NOT at level 1: I3322 has 0.375 there and 0.3660 with
    them. Use ns=False for level 1 (Library.empty chooses by the level, see has_product_rows).

    h is 1 (exact) and 2 sqrt(2) rounded up."""
    _check_binary(sc)
    ma, mb, m = sc.inputs_a, sc.inputs_b, dim(sc)
    iAB = lambda x, y: ma + mb + x * mb + y
    rows, h = [], []
    if ns:
        for x, y, a, b in product(range(ma), range(mb), (1.0, -1.0), (1.0, -1.0)):
            r = np.zeros(m)
            r[x], r[ma + y], r[iAB(x, y)] = -a, -b, -a * b
            rows.append(r)
            h.append(1.0)
    tsirelson = float(np.nextafter(2 * np.sqrt(2.0), np.inf))
    for x0 in range(ma):
        for x1 in range(x0 + 1, ma):
            for y0 in range(mb):
                for y1 in range(y0 + 1, mb):
                    for sg in product((1.0, -1.0), repeat=4):
                        if np.prod(sg) < 0:
                            r = np.zeros(m)
                            r[[iAB(x0, y0), iAB(x0, y1), iAB(x1, y0), iAB(x1, y1)]] = sg
                            rows.append(r)
                            h.append(tsirelson)
    return np.array(rows), np.array(h)


# ---------------------------------------------------------------- moment extraction
def cg_positions(ms: MomentStructure) -> np.ndarray:
    """(n_cg - 1, 2) one matrix position (i, j) holding each CG moment."""
    pos = []
    for w in cg_words(ms.scenario)[1:]:
        g = ms.group_of(w)
        i, j = np.argwhere(ms.cls == g)[0]
        pos.append((i, j))
    return np.array(pos)


def affine_feasible(ms: MomentStructure, X: np.ndarray) -> np.ndarray:
    """(B,) bool: each X (B, n, n) is symmetric and satisfies every equality group and
    fixed entry EXACTLY (bitwise), so it is affine-feasible as a real matrix."""
    X = np.asarray(X, dtype=np.float64)
    B, n = X.shape[0], ms.n
    flat = X.reshape(B, n * n)
    cls = ms.cls.ravel()
    ok = np.all(X == np.swapaxes(X, 1, 2), axis=(1, 2))
    for g in range(ms.G):
        vals = flat[:, cls == g]
        ok &= vals.max(1) == vals.min(1)
        if ms.fixed_mask[g]:
            ok &= vals[:, 0] == ms.fixed_vals[g]
    return ok


def corr_moments(ms: MomentStructure, X: np.ndarray) -> np.ndarray:
    """Correlator moment vectors (B, m) read from moment matrices X (B, n, n)."""
    pos = cg_positions(ms)
    p = np.asarray(X, dtype=np.float64)[:, pos[:, 0], pos[:, 1]]
    return cg_moments_to_corr(ms.scenario, p)


# ---------------------------------------------------------------- symmetry group
@dataclass
class SignedPerm:
    perm: np.ndarray    # y' = sign * y[perm]
    sign: np.ndarray

    def matrix(self) -> np.ndarray:
        m = len(self.perm)
        P = np.zeros((m, m))
        P[np.arange(m), self.perm] = self.sign
        return P


def relabelling_group(sc: Scenario) -> np.ndarray:
    """All relabellings as signed-permutation matrices (|G|, m, m), duplicates removed.

    Generators: permute Alice's inputs, permute Bob's inputs, flip the outcomes of
    any observable (A_x -> -A_x), and swap the parties when m_A == m_B. Each maps
    Q_k onto itself (it maps the word set to itself up to signs)."""
    _check_binary(sc)
    ma, mb = sc.inputs_a, sc.inputs_b
    m = dim(sc)
    iA = lambda x: x
    iB = lambda y: ma + y
    iAB = lambda x, y: ma + mb + x * mb + y
    mats = {}
    swaps = (False, True) if ma == mb else (False,)
    for swap in swaps:
        for pa in permutations(range(ma)):
            for pb in permutations(range(mb)):
                for sa in product((1.0, -1.0), repeat=ma):
                    for sb in product((1.0, -1.0), repeat=mb):
                        P = np.zeros((m, m))
                        # A_x -> sa[x] A_{pa[x]}: new coordinate pa[x] reads old x
                        for x in range(ma):
                            P[iA(pa[x]), iA(x)] = sa[x]
                        for y in range(mb):
                            P[iB(pb[y]), iB(y)] = sb[y]
                        for x in range(ma):
                            for y in range(mb):
                                P[iAB(pa[x], pb[y]), iAB(x, y)] = sa[x] * sb[y]
                        if swap:
                            S = np.zeros((m, m))
                            for x in range(ma):
                                S[iA(x), iB(x)] = 1.0
                                S[iB(x), iA(x)] = 1.0
                                for y in range(mb):
                                    S[iAB(x, y), iAB(y, x)] = 1.0
                            P = S @ P
                        mats[P.tobytes()] = P
    return np.stack(list(mats.values()))


def group_order(sc: Scenario) -> int:
    """|G| = (2 if m_A == m_B) * m_A! 2^m_A * m_B! 2^m_B."""
    from math import factorial
    ma, mb = sc.inputs_a, sc.inputs_b
    return (2 if ma == mb else 1) * factorial(ma) * 2 ** ma * factorial(mb) * 2 ** mb


# ---------------------------------------------------------------- strictly feasible point
def _classical_word_value(word, fa, fb) -> float:
    """Value of a projector word under deterministic outcomes fa[x], fb[y] (0/1)."""
    from ..builder.reduce import ALICE
    v = 1.0
    for party, x, a in word:
        v *= 1.0 if (fa if party == ALICE else fb)[x] == a else 0.0
    return v


def _quantum_moment_matrix(ms: MomentStructure, rng, d: int = 2) -> np.ndarray:
    """Real part of the moment matrix of a random quantum strategy: a random pure state
    on C^d x C^d and, per input, orthogonal rank-1 projectors for all outcomes but the last
    (d is raised to the number of outcomes if needed)."""
    from ..builder.reduce import ALICE, BOB
    sc = ms.scenario
    d = max(d, sc.outputs_a, sc.outputs_b)

    def projectors(count):
        out = []
        for _ in range(count):
            v = rng.standard_normal(d) + 1j * rng.standard_normal(d)
            for u in out:                                 # Gram-Schmidt: orthogonal outcomes
                v = v - (u.conj() @ v) * u
            out.append(v / np.linalg.norm(v))
        return [np.outer(v, v.conj()) for v in out]

    I = np.eye(d)
    ops = {}
    for x in range(sc.inputs_a):
        for a, P in enumerate(projectors(sc.outputs_a - 1)):
            ops[(ALICE, x, a)] = np.kron(P, I)
    for y in range(sc.inputs_b):
        for b, P in enumerate(projectors(sc.outputs_b - 1)):
            ops[(BOB, y, b)] = np.kron(I, P)
    psi = rng.standard_normal(d * d) + 1j * rng.standard_normal(d * d)
    psi /= np.linalg.norm(psi)
    vecs = []
    for w in ms.words:
        v = psi.copy()
        for letter in reversed(w):       # word u = l1 l2 ... ; u|psi> applies the last first
            v = ops[letter] @ v
        vecs.append(v)
    V = np.array(vecs)                   # rows u|psi>; Gamma[u, v] = <u psi | v psi>
    return (V.conj() @ V.T).real


def _affine_project(ms: MomentStructure, M: np.ndarray) -> np.ndarray:
    """Average every equality group and set fixed entries: the result satisfies the
    affine constraints exactly in floating point (one value per group)."""
    flat = M.ravel()
    cls = ms.cls.ravel()
    vals = np.bincount(cls, weights=flat, minlength=ms.G) / ms.counts
    vals[ms.fixed_mask] = ms.fixed_vals[ms.fixed_mask]
    return vals[ms.cls]


def interior_point(ms: MomentStructure, n_quantum: int = 16, seed: int = 12345):
    """Gamma0: a strictly feasible moment matrix, and mu, a rigorous lower bound on
    lambda_min(Gamma0) > 0.

    Average of the moment matrices of all deterministic strategies and of n_quantum
    random qubit strategies (real parts; the real part of a Hermitian PSD matrix is
    PSD and keeps the equality groups). Deterministic strategies alone are singular at
    level 2 (A_0 A_1 and A_1 A_0 take equal classical values). The average is then
    projected onto the affine constraints (group means), so Gamma0 satisfies them
    exactly as stored; its PSD-ness is then *proved* by the Cholesky test (mu > 0).

    From level 3 on qubits are not enough: 2 x 2 matrices satisfy polynomial identities
    (A_0 A_1 A_2 - A_2 A_1 A_0 is a multiple of the identity, the same one for every cyclic
    order), so degree-3 words are linearly dependent in every qubit strategy. If the qubit
    average is singular, strategies of dimension 3 and then 4 are used instead."""
    from .rigor import lam_min_lower
    sc = ms.scenario
    ia, ib = sc.inputs_a, sc.inputs_b
    V = []
    for fa in product(range(sc.outputs_a), repeat=ia):
        for fb in product(range(sc.outputs_b), repeat=ib):
            V.append([_classical_word_value(w, fa, fb) for w in ms.words])
    V = np.array(V)
    M = (V.T @ V) / V.shape[0]
    for d in ((2, 3, 4) if n_quantum else (2,)):
        G0 = M
        if n_quantum:
            rng = np.random.default_rng(seed)
            # one strategy has rank <= 2 d^2 (real parts); use enough of them to span the rows
            count = max(n_quantum, -(-2 * ms.n // (2 * d * d)))
            Q = sum(_quantum_moment_matrix(ms, rng, d) for _ in range(count)) / count
            G0 = 0.5 * M + 0.5 * Q
        G0 = _affine_project(ms, G0)
        mu = float(lam_min_lower(G0[None])[0])
        if mu > 1e-10:
            break
    else:
        raise RuntimeError(f"Gamma0 is not strictly feasible (mu = {mu})")
    if not affine_feasible(ms, G0[None])[0]:
        raise RuntimeError("Gamma0 violates an equality group")
    return G0, mu
