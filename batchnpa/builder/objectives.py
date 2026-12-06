"""Bell expressions and batch objective matrices.

Bell expressions are stored as Collins–Gisin (CG) coefficient vectors of length
``Scenario.n_cg`` with layout

    [ const | pA(a|x) for x, a | pB(b|y) for y, b | pAB(a,b|x,y) for x, y, a, b ]

(outcomes run over all but the last one).  ``objective_matrices`` turns a batch
of CG vectors into matrices C_b with  <C_b, X> + offset_b = Bell value.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .moment import MomentStructure
from .operators import CGLMP3_SCENARIO, CHSH_SCENARIO, I3322_SCENARIO, Scenario
from .reduce import ALICE, BOB, Word


def cg_words(sc: Scenario) -> List[Word]:
    """Operator word of each CG term, in CG-vector order (constant -> ())."""
    ia, ib, oa, ob = sc.inputs_a, sc.inputs_b, sc.outputs_a, sc.outputs_b
    words: List[Word] = [()]
    words += [((ALICE, x, a),) for x in range(ia) for a in range(oa - 1)]
    words += [((BOB, y, b),) for y in range(ib) for b in range(ob - 1)]
    words += [((ALICE, x, a), (BOB, y, b))
              for x in range(ia) for y in range(ib)
              for a in range(oa - 1) for b in range(ob - 1)]
    return words


def _cg_index(sc: Scenario):
    ia, ib, oa, ob = sc.inputs_a, sc.inputs_b, sc.outputs_a, sc.outputs_b
    ka, kb = ia * (oa - 1), ib * (ob - 1)
    iA = lambda x, a: 1 + x * (oa - 1) + a
    iB = lambda y, b: 1 + ka + y * (ob - 1) + b
    iAB = lambda x, y, a, b: 1 + ka + kb + ((x * ib + y) * (oa - 1) + a) * (ob - 1) + b
    return iA, iB, iAB


def full_to_cg(sc: Scenario, c: np.ndarray) -> np.ndarray:
    """Convert sum_{abxy} c[a,b,x,y] p(ab|xy) into a CG vector (no-signalling)."""
    ia, ib, oa, ob = sc.inputs_a, sc.inputs_b, sc.outputs_a, sc.outputs_b
    c = np.asarray(c, dtype=np.float64)
    if c.shape != (oa, ob, ia, ib):
        raise ValueError(f"expected shape {(oa, ob, ia, ib)}, got {c.shape}")
    iA, iB, iAB = _cg_index(sc)
    g = np.zeros(sc.n_cg)
    la, lb = oa - 1, ob - 1  # last outcomes
    for x in range(ia):
        for y in range(ib):
            for a in range(oa):
                for b in range(ob):
                    w = c[a, b, x, y]
                    if w == 0.0:
                        continue
                    if a < la and b < lb:
                        g[iAB(x, y, a, b)] += w
                    elif a < la:  # p(a,last) = pA(a|x) - sum_b' pAB(a,b')
                        g[iA(x, a)] += w
                        for bb in range(lb):
                            g[iAB(x, y, a, bb)] -= w
                    elif b < lb:  # p(last,b) = pB(b|y) - sum_a' pAB(a',b)
                        g[iB(y, b)] += w
                        for aa in range(la):
                            g[iAB(x, y, aa, b)] -= w
                    else:  # p(last,last) = 1 - sum pA - sum pB + sum pAB
                        g[0] += w
                        for aa in range(la):
                            g[iA(x, aa)] -= w
                        for bb in range(lb):
                            g[iB(y, bb)] -= w
                        for aa in range(la):
                            for bb in range(lb):
                                g[iAB(x, y, aa, bb)] += w
    return g


def cg_group_map(ms: MomentStructure) -> np.ndarray:
    """(n_cg, G) matrix sending CG coefficients to group coefficients.

    The constant row is left zero; constants go into the objective offset.
    """
    words = cg_words(ms.scenario)
    M = np.zeros((len(words), ms.G))
    for t, w in enumerate(words[1:], start=1):
        M[t, ms.group_of(w)] = 1.0
    return M


def objective_matrices(ms: MomentStructure, cg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Batch of CG vectors (B, n_cg) -> objective matrices (B, n, n), offsets (B,)."""
    cg = np.atleast_2d(np.asarray(cg, dtype=np.float64))
    M = cg_group_map(ms)
    g = cg @ M  # (B, G)
    if np.any(g[:, ms.fixed_mask] != 0.0):
        raise ValueError("Bell term maps to a fixed moment; check the scenario")
    C = (g / ms.counts)[:, ms.cls]
    return C, cg[:, 0].copy()


# --------------------------------------------------------------------------
# Families
# --------------------------------------------------------------------------

def chsh() -> np.ndarray:
    """CHSH = sum_xy (-1)^{xy} E_xy.  Local bound 2, quantum 2*sqrt(2)."""
    c = np.zeros((2, 2, 2, 2))
    for a in range(2):
        for b in range(2):
            for x in range(2):
                for y in range(2):
                    c[a, b, x, y] = (-1) ** (x * y) * (-1) ** (a + b)
    return full_to_cg(CHSH_SCENARIO, c)


def i3322() -> np.ndarray:
    """I3322 in Collins–Gisin form.  Local bound 0, quantum ~0.25087."""
    sc = I3322_SCENARIO
    iA, iB, iAB = _cg_index(sc)
    g = np.zeros(sc.n_cg)
    signs = [[1, 1, 1], [1, 1, -1], [1, -1, 0]]
    for x in range(3):
        for y in range(3):
            g[iAB(x, y, 0, 0)] = signs[x][y]
    g[iA(0, 0)] = -1.0
    g[iB(0, 0)] = -2.0
    g[iB(1, 0)] = -1.0
    return g


def cglmp(d: int = 3) -> np.ndarray:
    """CGLMP_d (Collins et al. 2002).  d = 3: local bound 2, quantum ~2.9149."""
    if d != 3:
        raise NotImplementedError("only CGLMP d = 3 has a predefined scenario")
    c = np.zeros((d, d, 2, 2))

    def add(x, y, rel, w):
        for a in range(d):
            for b in range(d):
                if rel(a, b):
                    c[a, b, x, y] += w

    for k in range(d // 2):
        wk = 1.0 - 2.0 * k / (d - 1)
        # + [P(A1=B1+k) + P(B1=A2+k+1) + P(A2=B2+k) + P(B2=A1+k)]
        add(0, 0, lambda a, b: a == (b + k) % d, wk)
        add(1, 0, lambda a, b: b == (a + k + 1) % d, wk)
        add(1, 1, lambda a, b: a == (b + k) % d, wk)
        add(0, 1, lambda a, b: b == (a + k) % d, wk)
        # - [P(A1=B1-k-1) + P(B1=A2-k) + P(A2=B2-k-1) + P(B2=A1-k-1)]
        add(0, 0, lambda a, b: a == (b - k - 1) % d, -wk)
        add(1, 0, lambda a, b: b == (a - k) % d, -wk)
        add(1, 1, lambda a, b: a == (b - k - 1) % d, -wk)
        add(0, 1, lambda a, b: b == (a - k - 1) % d, -wk)
    return full_to_cg(CGLMP3_SCENARIO, c)


_FULL_TO_CG_CACHE: dict = {}


def full_to_cg_matrix(sc: Scenario) -> np.ndarray:
    """(n_cg, oa*ob*ia*ib) matrix of the linear map full_to_cg (cached per scenario)."""
    if sc not in _FULL_TO_CG_CACHE:
        shape = (sc.outputs_a, sc.outputs_b, sc.inputs_a, sc.inputs_b)
        m = int(np.prod(shape))
        eye = np.eye(m)
        _FULL_TO_CG_CACHE[sc] = np.stack([full_to_cg(sc, eye[j].reshape(shape)) for j in range(m)], 1)
    return _FULL_TO_CG_CACHE[sc]


def full_to_cg_batch(sc: Scenario, c: np.ndarray) -> np.ndarray:
    """Vectorized full_to_cg for a (B, oa, ob, ia, ib) batch.

    Each instance is mapped with its own small matmul so the result for instance
    ``i`` is identical whether the batch is run whole or split across ranks (the
    census and sweep split batches this way). A single large matmul is BLAS-blocking
    dependent and its output can differ in the last bit depending on batch size,
    which breaks split invariance.
    """
    c = np.asarray(c, dtype=np.float64)
    M = full_to_cg_matrix(sc).T  # (oa*ob*ia*ib, n_cg)
    if c.shape[0] == 0:
        return np.zeros((0, sc.n_cg))
    return np.stack([row.reshape(-1) @ M for row in c])


def random_batch(sc: Scenario, size: int, seed_base: int = 0, start: int = 0) -> np.ndarray:
    """Random Bell expressions; instance i always uses seed ``seed_base + i``.

    Coefficients of the full probability table are i.i.d. N(0, 1), so the
    batch content does not depend on how instances are split across ranks.
    """
    shape = (sc.outputs_a, sc.outputs_b, sc.inputs_a, sc.inputs_b)
    c = np.stack([np.random.default_rng(seed_base + start + k).standard_normal(shape)
                  for k in range(size)]) if size else np.zeros((0,) + shape)
    return full_to_cg_batch(sc, c)


FAMILIES = {
    "chsh": (CHSH_SCENARIO, chsh),
    "i3322": (I3322_SCENARIO, i3322),
    "cglmp3": (CGLMP3_SCENARIO, lambda: cglmp(3)),
}


def family_batch(name: str, size: int, seed_base: int = 0, start: int = 0,
                 scenario: Scenario = CHSH_SCENARIO) -> Tuple[Scenario, np.ndarray]:
    """Scenario and (size, n_cg) CG batch for a named family or 'random'."""
    if name == "random":
        return scenario, random_batch(scenario, size, seed_base, start)
    sc, fn = FAMILIES[name]
    return sc, np.tile(fn(), (size, 1))


# --------------------------------------------------------------------------
# Local (classical) bound
# --------------------------------------------------------------------------

def deterministic_points(sc: Scenario) -> np.ndarray:
    """(n_det, n_cg) CG moment vectors of all deterministic local strategies.

    Local strategies are mixtures of these, so the local bound of a linear Bell
    expression is the maximum over this finite set.
    """
    from itertools import product
    ia, ib, oa, ob = sc.inputs_a, sc.inputs_b, sc.outputs_a, sc.outputs_b
    iA, iB, iAB = _cg_index(sc)
    pts = []
    for fa in product(range(oa), repeat=ia):
        for fb in product(range(ob), repeat=ib):
            m = np.zeros(sc.n_cg)
            m[0] = 1.0
            for x in range(ia):
                if fa[x] < oa - 1:
                    m[iA(x, fa[x])] = 1.0
            for y in range(ib):
                if fb[y] < ob - 1:
                    m[iB(y, fb[y])] = 1.0
            for x in range(ia):
                for y in range(ib):
                    if fa[x] < oa - 1 and fb[y] < ob - 1:
                        m[iAB(x, y, fa[x], fb[y])] = 1.0
            pts.append(m)
    return np.array(pts)


def local_bound(sc: Scenario, cg: np.ndarray) -> np.ndarray:
    """Exact local bound of each CG vector in a (B, n_cg) batch."""
    return (np.atleast_2d(cg) @ deterministic_points(sc).T).max(axis=1)


def correlator_marginal_batch(sc: Scenario, size: int, lam: float, seed_base: int = 0,
                              start: int = 0) -> np.ndarray:
    """Random binary-outcome Bell expressions: correlators plus lam x marginals.

        c[a,b,x,y] = w_xy s_a s_b + lam (alpha_x s_a / m_B + beta_y s_b / m_A),  s_a = (-1)^a,

    with w, alpha, beta i.i.d. N(0,1), drawn in that order from seed base + i.
    lam = 0 gives XOR games (NPA level 1 is exact by Tsirelson's theorem); larger
    lam adds marginal terms.
    """
    if sc.outputs_a != 2 or sc.outputs_b != 2:
        raise ValueError("correlator family needs binary outcomes")
    ma, mb = sc.inputs_a, sc.inputs_b
    s = np.array([1.0, -1.0])
    cs = []
    for k in range(size):
        g = np.random.default_rng(seed_base + start + k)
        w, al, be = g.standard_normal((ma, mb)), g.standard_normal(ma), g.standard_normal(mb)
        cs.append(w[None, None] * s[:, None, None, None] * s[None, :, None, None]
                  + lam * (al[None, None, :, None] * s[:, None, None, None] / mb
                           + be[None, None, None, :] * s[None, :, None, None] / ma))
    return full_to_cg_batch(sc, np.stack(cs) if cs else np.zeros((0, 2, 2, ma, mb)))
