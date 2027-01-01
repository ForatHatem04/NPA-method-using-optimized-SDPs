r"""Symmetry reduction of the moment-selection lattice.

A subset is a bitmask over the candidate rows (builder.masks.candidate_rows). A
relabelling g of inputs and outcomes maps the relaxation of row set S to the relaxation
of g(S) with objective g.c. For the stabilizer H = {g : g.c = c} the value is therefore
constant on H-orbits of subsets, and one representative per orbit is enough.

Rows are products of projectors P = (1 + A)/2. An outcome flip sends P to 1 - P, so it does
not permute the rows, but the row spaces still match: the level-1 rows (1 and every single
letter) are in every S, and

    P_x P_x' = (1 + A_x + A_x' + A_x A_x') / 4,   P_x Q_y = (1 + A_x + B_y + A_x B_y) / 4,

so span{level 1, P P'} = span{level 1, A A'}. A change of basis of the rows is a congruence
of X_SS, which preserves PSD-ness, hence S is mapped to g(S) with signs dropped. The same
identity shows that selecting projector words (this code) and selecting +-1 observable
words (Flora et al., arXiv:2607.14755) are the same problem, word by word.
"""
from __future__ import annotations

import numpy as np

from ..builder.masks import candidate_rows
from ..builder.moment import MomentStructure
from ..screen.geometry import cg_to_corr, relabelling_group


def stabilizer(ms: MomentStructure, cg: np.ndarray) -> np.ndarray:
    """(|H|, m, m) signed permutations g with g.c == c exactly (c in correlator form)."""
    _, d, _ = cg_to_corr(ms.scenario, np.asarray(cg)[None])
    d = 8 * d[0]                       # integral for integer CG coefficients
    if not np.array_equal(d, np.rint(d)):
        raise ValueError("exact stabilizer needs CG coefficients that are integers")
    P = relabelling_group(ms.scenario)
    return P[(P @ d == d).all(axis=1)]


def row_action(ms: MomentStructure, H: np.ndarray, base="1") -> np.ndarray:
    """(|H|, N) permutations: element h sends candidate j to candidate perm[h, j]."""
    ma, mb = ms.scenario.inputs_a, ms.scenario.inputs_b
    words = [ms.words[r] for r in candidate_rows(ms, base)]
    index = {w: j for j, w in enumerate(words)}
    out = np.empty((len(H), len(words)), dtype=np.int64)
    for k, h in enumerate(H):
        img = np.abs(h[: ma + mb, : ma + mb]).argmax(axis=0)     # letter -> letter
        letter = lambda op: (lambda i: (0, i, 0) if i < ma else (1, i - ma, 0))(
            int(img[op[1] + ma * op[0]]))
        for j, w in enumerate(words):
            v = [letter(op) for op in w]
            v = tuple(o for o in v if o[0] == 0) + tuple(o for o in v if o[0] == 1)
            out[k, j] = index[v]
    return out


def apply_action(perm: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """Images of bitmasks under one row permutation."""
    bits = np.asarray(bits, dtype=np.uint32)
    out = np.zeros_like(bits)
    for j, t in enumerate(perm):
        out |= ((bits >> np.uint32(j)) & np.uint32(1)) << np.uint32(t)
    return out


def canonical(perms: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """Smallest bitmask in the orbit of each subset."""
    return np.minimum.reduce([apply_action(p, bits) for p in perms])


def popcount(bits: np.ndarray) -> np.ndarray:
    """Number of set bits. Not np.bitwise_count, which needs NumPy 2."""
    b = np.ascontiguousarray(bits, dtype=np.uint32)
    return np.unpackbits(b.view(np.uint8).reshape(-1, 4), axis=1).sum(1, dtype=np.int64).reshape(np.shape(bits))


def orbit_table(perms: np.ndarray, N: int) -> dict:
    """Canonical representatives of all 2^N subsets, orbits per size k, and the Burnside
    count (the average number of size-k subsets fixed by an element), which must agree."""
    bits = np.arange(1 << N, dtype=np.uint32)
    k = popcount(bits)
    can, fixed = bits.copy(), np.zeros(N + 1, dtype=np.int64)
    for p in perms:
        im = apply_action(p, bits)
        fixed += np.bincount(k[im == bits], minlength=N + 1)
        np.minimum(can, im, out=can)
    reps = bits[can == bits]
    per_k = np.bincount(popcount(reps), minlength=N + 1)
    if not np.array_equal(per_k * len(perms), fixed):
        raise AssertionError("orbit count disagrees with Burnside's lemma")
    return {"canonical": can, "reps": reps, "orbits_per_k": per_k, "order": len(perms)}
