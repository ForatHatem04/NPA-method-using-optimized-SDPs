r"""Moment relaxations for qubits measured with rank-one projectors, compiled without sampling.

Six reflections S_i = 2 P_i - 1 = a_i . sigma, real unit vectors a_i, letters 0, 1, 2 for Alice and 3, 4, 5 for
Bob. They satisfy S_i^2 = 1, S_i S_j + S_j S_i = 2 g_ij inside a party (g_ij = a_i . a_j a number) and commute
across parties. So every product of reflections is a combination of labels g^alpha E_J (x) E_K, with E_J the
antisymmetrized product of the letters J, and the rule for one more letter on the left is

    S_i E_J = E_{i ^ J} + sum_r (-1)^r g_{i J_r} E_{J without J_r}        (g_ii = 1, E = 0 on repetitions).

Reversing a product multiplies E_J by (-1)^{|J| (|J| - 1) / 2}. In u^* v only the Hermitian labels contribute to a
real moment matrix, a pair of skew factors among them. One variable per label, every label of norm at most
one: X(y) = F_0 + sum_l y_l F_l is positive semidefinite for every qubit strategy. The labels are linearly
independent functions of the vectors and the letters, so none is missing and none is double. Unlike in the
projector problem the F_l overlap, so solvers.ipm_native does not apply.

The rows are words in *reflections*. For a word set that is not closed under subwords, such as
1+AB+AAB+ABB, they do not span the same space as the projector words of the same names.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .moment import build_moment_structure
from .operators import I3322_SCENARIO


@lru_cache(maxsize=None)
def exterior(word: tuple) -> dict:
    """One party's product of reflections as {(sorted pairs with a factor g, sorted letters): integer}."""
    if not word:
        return {((), ()): 1}
    i, out = word[0], {}
    for (g, J), v in exterior(word[1:]).items():
        if i not in J:
            k = (g, tuple(sorted(J + (i,))))
            out[k] = out.get(k, 0) + v * (-1) ** sum(j < i for j in J)
        for r, j in enumerate(J):
            k = (g if i == j else tuple(sorted(g + ((min(i, j), max(i, j)),))), J[:r] + J[r + 1:])
            out[k] = out.get(k, 0) + v * (-1) ** r
    return {k: v for k, v in out.items() if v}


def product_labels(word: tuple) -> dict:
    """The Hermitian part of a product of reflections of both parties: {(pairs, letters): integer}."""
    out = {}
    for (g, J), v in exterior(tuple(i for i in word if i < 3)).items():
        for (h, K), u in exterior(tuple(i for i in word if i > 2)).items():
            if (len(J) // 2 + len(K) // 2) % 2 == 0:
                k = (g + h, J + K)
                out[k] = out.get(k, 0) + v * u
    return out


def mean_label(label: tuple) -> float:
    """Average of a label over independent uniform vectors and the maximally mixed state: a strictly
    feasible point once dependent rows are removed. Implemented up to six letters per party."""
    pairs, letters = label
    if letters:
        return 0.0
    out = 1.0
    for party in (0, 1):
        g = [p for p in pairs if p[0] // 3 == party]
        if len(g) > 3:
            raise ValueError("averages are implemented up to six letters per party")
        if len(g) == 2 and g[0] == g[1]:
            out /= 3                                         # E (a.b)^2
        elif len(g) == 3 and len(set(g)) == 3:
            out /= 9                                         # E (a.b)(b.c)(a.c)
        elif g:
            return 0.0
    return out


class QubitStructure:
    """The compiled relaxation for a list of words, or for the words of a named 3322 level."""

    def __init__(self, level="2"):
        import scipy.sparse as sp
        if isinstance(level, str):
            level = [tuple(3 * p + x for p, x, _ in w) for w in build_moment_structure(I3322_SCENARIO, level).words]
        self.words = [tuple(w) for w in level]
        n = self.n = len(self.words)
        index = {((), ()): 0}
        rows, cols, data = [], [], []
        for i, u in enumerate(self.words):
            for j, v in enumerate(self.words):
                for k, x in product_labels(u[::-1] + v).items():
                    rows.append(i * n + j), cols.append(index.setdefault(k, len(index))), data.append(x)
        self.labels = list(index)
        self.m = len(index) - 1
        self.A = sp.csr_matrix((np.array(data, float), (rows, cols)), shape=(n * n, self.m + 1))
        self.F0 = self.A[:, 0].toarray().reshape(n, n)
        self.F = self.A[:, 1:].tocsr()
        c = self.F.tocoo()
        self.left = sp.csr_matrix((c.data, (c.col * n + c.row // n, c.row % n)), shape=(self.m * n, n))
        self.Ft = self.F.T.tocsr()
        self.X0 = (self.A @ np.array([mean_label(k) for k in self.labels])).reshape(n, n)
        # positions of <S_i> and <S_i S_j> among the free labels, in the order of screen.geometry.cg_to_corr
        self.objective = np.array([index[(), t] for t in [(i,) for i in range(6)]
                                   + [(i, j) for i in range(3) for j in range(3, 6)]]) - 1

    def weights(self, d: np.ndarray) -> np.ndarray:
        """(15,) correlator coefficients -> (m,) label coefficients."""
        w = np.zeros(self.m)
        w[self.objective] = d
        return w
