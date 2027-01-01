"""Qubit relaxations, the exact checkers, ties at a deterministic point, and the efficiency theorem."""
import copy
import gzip
import importlib.util
import json
from fractions import Fraction as Fr
from itertools import permutations, product
from pathlib import Path

import numpy as np
import pytest

from batchnpa import native
from batchnpa.bench import dimension, threshold
from batchnpa.builder import I3322_SCENARIO as sc, deterministic_points, random_batch
from batchnpa.builder.pauli import QubitStructure, product_labels
from batchnpa.certify import sos
from batchnpa.solvers import qubit

ROOT = Path(__file__).resolve().parents[1]
V = dimension.checker()
needs_native = pytest.mark.skipif(not native.available(), reason="no C compiler")
SIGMA = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "proofs" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Qubits:
    """Six random reflections on C^2 x C^2 as explicit complex matrices."""

    def __init__(self, seed):
        r = np.random.default_rng(seed)
        a = r.normal(size=(6, 3))
        self.a = a / np.linalg.norm(a, axis=1)[:, None]
        R = np.einsum("ix,xjk->ijk", self.a, SIGMA)
        self.S = [np.kron(m, np.eye(2)) if i < 3 else np.kron(np.eye(2), m) for i, m in enumerate(R)]
        psi = r.normal(size=4) + 1j * r.normal(size=4)
        self.psi = psi / np.linalg.norm(psi)

    def g(self, pairs):
        return float(np.prod([self.a[i] @ self.a[j] for i, j in pairs])) if pairs else 1.0

    def word(self, w):
        M = np.eye(4, dtype=complex)
        for i in w:
            M = M @ self.S[i]
        return M

    def antisymmetrized(self, J):
        out = np.zeros((4, 4), complex)
        P = list(permutations(range(len(J))))
        for p in P:
            sign = (-1) ** sum(p[x] > p[y] for x in range(len(p)) for y in range(x + 1, len(p)))
            out = out + sign * self.word([J[k] for k in p])
        return out / len(P)

    def score(self, c):
        """Value of a Collins-Gisin objective with P_i = (1 + S_i) / 2."""
        P = [(np.eye(4) + s) / 2 for s in self.S]
        ev = lambda M: (self.psi.conj() @ M @ self.psi).real
        return (float(c[0]) + sum(float(c[1 + i]) * ev(P[i]) for i in range(6))
                + sum(float(c[7 + 3 * i + j]) * ev(P[i] @ P[3 + j]) for i in range(3) for j in range(3)))


# ---------------------------------------------------------------- algebra
@pytest.mark.parametrize("seed", [1, 2])
def test_both_reductions_against_explicit_matrices(seed):
    """The compiler (exterior products) and the checker (ordered products) against complex 4 x 4 matrices."""
    q, words = Qubits(seed), QubitStructure("3").words
    rng = np.random.default_rng(seed)
    skew = 0
    for _ in range(400):
        u, v = words[rng.integers(88)], words[rng.integers(88)]
        w = u[::-1] + v
        M = q.word(w)
        ordered = sum(x * q.g(g) * q.word(J) for (g, J), x in V.reflection_word(w))
        assert np.abs(ordered - M).max() < 1e-12
        lab = product_labels(w)
        skew += any(len([i for i in J if i < 3]) in (2, 3) for _, J in lab)
        split = lambda J: q.antisymmetrized([i for i in J if i < 3]) @ q.antisymmetrized([i for i in J if i > 2])
        herm = sum((x * q.g(g) * split(J) for (g, J), x in lab.items()), np.zeros((4, 4), complex))
        assert np.abs(herm - (M + M.conj().T) / 2).max() < 1e-12
    assert skew > 10                                          # pairs of skew factors do occur


def test_sizes_and_strict_start():
    for level, n, m, nnz in (("1+AB", 16, 57, 276), ("2", 28, 141, 1176), ("1+AB+AAB+ABB", 52, 373, 6792), ("3", 88, 573, 20748)):
        S = QubitStructure(level)
        assert (S.n, S.m, S.F.nnz) == (n, m, nnz)
        e = np.linalg.eigvalsh(S.X0)
        assert (e > 1e-9).sum() == (84 if level == "3" else n) and e[0] > -1e-9
        if n < 50:
            assert np.linalg.matrix_rank(S.A.toarray()) == m + 1


def test_projector_ranks_are_covered_by_thirteen_cases():
    for ranks in product((0, 1, 2), repeat=6):
        constant = [(i, r // 2) for i, r in enumerate(ranks) if r != 1]
        assert constant or ranks == (1,) * 6


def test_restriction_matches_the_checker():
    cg = random_batch(sc, 3, 5)
    for c, r in zip(cg, qubit.restricted(cg)):
        q = [int(x) for x in __import__("batchnpa.certify.exact", fromlist=["x"]).rationals(c)]
        obj, h = V.objective(q)
        terms = [()] + [(i,) for i in (0, 1, 3, 4, 5)] + [(i, j) for i in (0, 1) for j in (3, 4, 5)]
        for k in range(12):
            e = V.renamed(V.restrict(obj, k // 2, k % 2), k // 2)
            assert np.allclose([e.get(t, 0) / h for t in terms], r[k], atol=1e-12)


# ---------------------------------------------------------------- bounds
@needs_native
def test_qubit_bounds_hold_and_are_tight():
    from batchnpa.screen.geometry import cg_to_corr
    from batchnpa.screen.seesaw import proven_lower, seesaw_native
    cg = random_batch(sc, 12, 77)
    d = cg_to_corr(sc, cg)[1]
    low = proven_lower(sc, cg, *seesaw_native(sc, d, 2, 200, 500, seed=1)[:3])[0]
    low = np.maximum(low, (cg @ deterministic_points(sc).T).max(1))
    b, _ = qubit.constant_branches(cg, low + 1e-7)
    for level in ("2", "1+AB+AAB+ABB"):
        up = np.maximum(b.max(1), qubit.rank_one(QubitStructure(level), cg)[0])
        assert (up >= low - 1e-9).all()
    assert (up - low).max() < 1e-5
    full = qubit.rank_one(QubitStructure("2"), cg)[0]
    for s in range(40):                                       # rank-one strategies never beat the rank-one bound
        assert all(Qubits(s).score(c) <= u + 1e-9 for c, u in zip(cg, full))


@needs_native
def test_census_decides_and_witnesses_pass(tmp_path):
    names = ["mixed0.25_410707", "mixed0.25_978178", "mixed0.25_39792"]   # closest YES, closest NO, hardest tie
    S = dimension.Study(names, np.array([dimension.generate(n) for n in names]))
    S.run()
    rows = dimension.short_rows()
    jobs = [S.record(k) for k in range(3)]
    for _, r in jobs:
        rows.update(r)
    rec = [list(dimension.finish((r, rows))) for r, _ in jobs]
    assert [x[0]["claim"] for x in rec] == ["YES", "NO", "YES"]
    assert dimension.ties(S, rec, rows, 2) == [] and rec[2][0].get("tie")
    f = tmp_path / "p.json.gz"
    with gzip.open(f, "wt") as g:
        json.dump({"rows": rows, "proofs": [r for r, _ in rec]}, g)
    out = V.verify(f)
    assert out[2]["gap_over_tie"] and not out[0]["gap_over_tie"]


def test_shipped_examples_and_tampering():
    doc = V.load(ROOT / "proofs" / "qubit_examples.json.gz")
    out = {r["id"]: V.check(doc, r) for r in doc["proofs"]}
    assert all(x["claim"] == "YES" and x["gap_over_tie"] for x in out.values())
    assert out["B7"]["L"] == 0 and max(abs(x) for x in doc["proofs"][0]["cg"][:16]) == 5
    r = next(x for x in doc["proofs"] if x["id"] == "CG12")
    assert out["CG12"]["Q"][0] == Fr(26660223033281522, 76626603801806825)

    def broken(change):
        z = copy.deepcopy(r)
        change(z)
        with pytest.raises(V.Invalid):
            V.check(doc, z)
    broken(lambda z: z["fixed"].pop())                                     # a case is missing
    broken(lambda z: z.update(claim="NO"))
    broken(lambda z: z["q"][3].__setitem__(3, z["q"][3][3] + (1 << 43)))    # the dual no longer fits
    broken(lambda z: z["tie"]["q"][0].__setitem__(5, z["tie"]["q"][0][5] + 1))   # exact cancellation off by one unit
    broken(lambda z: z["tie"]["mask"].__setitem__(0, 1))                   # another deterministic point
    broken(lambda z: z["cg"].__setitem__(4, -9))
    broken(lambda z: z["large"]["rays"][0].__setitem__(0, 1.0))            # not an integer


def test_strategy_rejects_invalid_observables():
    c, h = V.objective([0, -1, 0, 0, -2, -1, 0, 1, 1, 1, 1, 1, -1, 1, -1, 0, 1])
    B = 1 << 10
    eye = [[[1, 0], [0, 1]], [[0, 0], [0, 0]]]
    ok = [[[B, 0], [0, -B]], [[0, 0], [0, 0]]]
    assert V.strategy([eye] + [ok] * 6, c, h, 10)[1] == 2
    for bad in ([[[B + 1, 0], [0, 0]], [[0, 0], [0, 0]]], [[[0, 5], [6, 0]], [[0, 0], [0, 0]]], [[[0, 0], [0, 0]], [[0, 3], [3, 0]]]):
        with pytest.raises(V.Invalid):
            V.strategy([eye] + [bad] + [ok] * 5, c, h, 10)


@needs_native
def test_integer_strategy_keeps_the_value():
    from batchnpa.certify.exact import complex_strategy, rationals
    from batchnpa.screen.geometry import cg_to_corr
    from batchnpa.screen.seesaw import proven_lower, seesaw_native
    cg = random_batch(sc, 4, 9)
    for dim in (2, 3):
        P, A, B, _ = seesaw_native(sc, cg_to_corr(sc, cg)[1], dim, 20, 100)
        v = proven_lower(sc, cg, P, A, B)[0]
        for k in range(4):
            c, h = V.objective([int(x) for x in rationals(cg[k])])
            q, d = V.strategy(complex_strategy(P[k], A[k], B[k], 36), c, h, 36)
            assert d == dim and abs(float(q) - v[k]) < 1e-6


# ---------------------------------------------------------------- exact sums of squares
def test_exact_linear_algebra():
    rng = np.random.default_rng(0)
    M = rng.integers(-9, 10, (25, 25))
    x = [Fr(int(a), int(b)) for a, b in zip(rng.integers(-50, 50, 25), rng.integers(1, 30, 25))]
    b = [sum(int(m) * y for m, y in zip(r, x)) for r in M]
    q = int(np.lcm.reduce([v.denominator for v in b]))
    assert [v / q for v in sos.solve_integer(M, [int(v * q) for v in b])] == x
    K = np.array([[1, 2, 0, -1], [0, 3, 1, 1]])
    T = sos.orthogonal(K)
    assert T.shape == (4, 2) and not (K @ T).any()
    assert sos.positive_definite([[Fr(2), Fr(1)], [Fr(1), Fr(1)]]) and not sos.positive_definite([[Fr(1), Fr(1)], [Fr(1), Fr(1)]])


def test_efficiency_theorem_file():
    T = load("verify_threshold")
    T.main(ROOT / "proofs" / "i3322_efficiency.json")
    d = json.loads((ROOT / "proofs" / "i3322_efficiency.json").read_text())
    c, h = T.objective(d["inequality"])
    assert T.remainder(c, h, d["rank_one"], range(6), True) == 0
    z = copy.deepcopy(d["rank_one"])
    z["H"][4][2] = str(int(z["H"][4][2]) + 1)
    with pytest.raises(T.Invalid):
        T.remainder(c, h, z, range(6), True)
    z = copy.deepcopy(d["rank_one"])
    z["H"][0][0] = "-" + z["H"][0][0]
    with pytest.raises(T.Invalid):
        T.remainder(c, h, z, range(6), True)


def test_efficiency_identity_on_explicit_strategies():
    """c + sum Z_ij <w_i^* w_j> = 0 for explicit complex matrices, so c <= 0: no symbolic algebra involved."""
    T = load("verify_threshold")
    d = json.loads((ROOT / "proofs" / "i3322_efficiency.json").read_text())
    words = [tuple(map(int, w)) for w in d["rank_one"]["words"]]
    Z, q = T.gram(d["rank_one"], len(words))
    Z = np.array([[float(Fr(x, q)) for x in r] for r in Z])
    assert np.linalg.eigvalsh(Z)[0] > -1e-12
    for s in range(30):
        Q = Qubits(s)
        v = np.array([Q.word(w) @ Q.psi for w in words])
        assert abs(Q.score(d["inequality"][:16]) + (Z * (v.conj() @ v.T).real).sum()) < 1e-9


@needs_native
def test_efficiency_proof_is_reproducible_and_sharp(tmp_path):
    T = load("verify_threshold")
    for eta in ("3/7", "2/5"):
        threshold.main(["--eta", eta, "--proof", str(tmp_path / "t.json")])
        T.main(tmp_path / "t.json")
    with pytest.raises(ArithmeticError):                                   # above 3/7 there is no such proof
        threshold.rank_one_branch([7 * x for x in threshold.efficiency_inequality("7/16")])
    for k in (3, 10, 50):
        J, p = T.family(Fr(1, k))
        assert 0 <= Fr(7, 3) - J / p <= Fr(25, 9 * k * k)
