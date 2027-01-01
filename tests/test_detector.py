"""Detector limits: the exact checkers, the same statements in floating point, and inputs that must be rejected."""
import importlib.util
import json
import subprocess
import sys
from fractions import Fraction as Fr
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from batchnpa.bench import detector

PROOFS = Path(__file__).resolve().parents[1] / "proofs"
SIGMA = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def load(name):
    sys.path.insert(0, str(PROOFS))
    try:
        spec = importlib.util.spec_from_file_location(name, PROOFS / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(PROOFS))


T, TRI, FLOOR, FIXED, COL = map(load, ("verify_trees", "verify_triangle", "verify_floor", "verify_fixed_settings", "verify_columns"))
Invalid = sys.modules["polynomials"].Invalid
P = sys.modules["polynomials"]


@pytest.mark.parametrize("name", ["verify_trees", "verify_triangle", "verify_floor", "verify_fixed_settings", "verify_columns"])
def test_checkers_run_alone_and_optimized(name):
    r = subprocess.run([sys.executable, "-I", "-S", "-O", str(PROOFS / f"{name}.py")], capture_output=True, text=True, cwd="/")
    assert r.returncode == 0 and "PASS" in r.stdout and "FAILED" not in r.stderr, r.stderr


# ---- polynomials ----

def test_bernstein_coefficients_bound_and_reproduce():
    x, y = P.variables("x", "y")
    f = (x - Fr(1, 3)) ** 2 * (1 + y) - x * y ** 2 + Fr(1, 2)
    c = P.bernstein(f, [(0, 1), (Fr(1, 4), Fr(1, 2))])
    low = min(f.at(Fr(i, 20), Fr(1, 4) + Fr(j, 80)) for i in range(21) for j in range(21))
    assert len(c) == 9 and min(c) <= low and c[0] is not None
    assert min(P.bernstein(f, [(0, 0), (Fr(1, 2), Fr(1, 2))])) == f.at(Fr(0), Fr(1, 2))
    assert P.nonnegative((x - y) ** 2 + Fr(1, 100), [(0, 1), (0, 1)]) > 1
    with pytest.raises(Invalid):
        P.nonnegative((x - Fr(1, 2)) ** 2 - Fr(1, 1000), [(0, 1), (0, 1)])


# ---- trees ----

def psi(Q):
    A, B, C = Q[0, 0].real, abs(Q[0, 1]) ** 2, Q[1, 1].real
    D = B / A if A > 1e-300 else 0.0
    c = C - D
    return max(0.0, 1 - c, 1 + 1 / (1 + 2 * A) - 2 * c - D / (1 + A))


def test_one_step_on_matrices():
    """Psi(Q+P) + Psi(Q+1-P) <= Psi(Q) for tr Q >= 1, and not without that condition."""
    r = np.random.default_rng(0)
    worst, small = 1.0, 1.0
    for _ in range(4000):
        a = r.normal(size=(2, 2)) + 1j * r.normal(size=(2, 2))
        a[0] *= 10 ** r.uniform(-1, 1)
        Q = a @ np.diag([1, 10 ** r.uniform(-4, 0)]) @ a.conj().T
        Q = Q / np.trace(Q).real
        v = r.normal(size=2) + 1j * r.normal(size=2)
        p = np.outer(v, v.conj()) / (v.conj() @ v).real
        gap = lambda Q: psi(Q) - psi(Q + p) - psi(Q + np.eye(2) - p)
        worst, small = min(worst, gap(Q), gap(Q * r.uniform(1, 4))), min(small, gap(0.1 * Q))
    assert worst > -1e-12 and small < -0.1


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_trees_never_exceed_seven_thirds(n):
    r = np.random.default_rng(n)
    for t in detector.shapes(n):
        v, x = detector.best_tree(t, 2, 6, r, cplx=n == 4)
        assert 1.5 < v < 7 / 3 + 1e-9, t                                     # all leaves in use; leaving some out gives 7/3
        W = np.concatenate([(x[:n] + 1j * x[n:] if n == 4 else x)[:, None], np.ones((n, 1))], 1)
        assert abs(detector.tree_value(W, detector.nodes(t)[0])[0] - v) < 1e-9


def test_gradient_of_a_tree():
    r = np.random.default_rng(1)
    inner, n = detector.nodes(detector.shapes(6)[3])
    W = np.concatenate([r.normal(size=(n, 2)), np.ones((n, 1))], 1)
    v, g = detector.tree_value(W, inner)
    for i, k in ((0, 0), (3, 1), (5, 0)):
        D = np.zeros_like(W)
        D[i, k] = 1e-6
        assert abs((detector.tree_value(W + D, inner)[0] - detector.tree_value(W - D, inner)[0]) / 2e-6 - g[i, k]) < 1e-6


def test_physical_strategies_obey_the_tree_limit():
    """Random states and effects without any reduction: J <= 7/3 P(A), for anchors of rank 0, 1 and 2."""
    r = np.random.default_rng(2)
    root = lambda M: (lambda w, v: (v * np.sqrt(np.maximum(w, 0))) @ v.conj().T)(*np.linalg.eigh(M))

    def effect():
        M = r.normal(size=(2, 2)) + 1j * r.normal(size=(2, 2))
        w, v = np.linalg.eigh(M + M.conj().T)
        return (v * r.choice([0.0, 1.0, r.random()], 2)) @ v.conj().T
    err = lambda G, S: (np.trace(G + S).real - abs(np.linalg.eigvalsh(G - S)).sum()) / 2
    for _ in range(400):
        t = 10 ** r.uniform(-2, 0)
        rho = np.diag([1, t * t]).astype(complex) / (1 + t * t)
        for shape in detector.shapes(int(r.integers(3, 6))):
            inner, n = detector.nodes(shape)
            G = np.array([root(rho) @ effect() @ root(rho) for _ in range(n)])
            cost = sum(err(G[a].sum(0), G[b].sum(0)) for a, b in inner)
            w = np.linalg.eigvalsh(G.sum(0) - 7 / 3 * rho)
            assert np.maximum(w, 0).sum() - cost < 1e-12                       # the best anchor


def test_shapes_agree_and_known_inequalities():
    assert [len(T.shapes(n)) for n in range(1, 9)] == [1, 1, 1, 2, 3, 6, 11, 23]
    assert all(T.shapes(n) == detector.shapes(n) for n in range(1, 8))
    balanced = np.array(T.table((("x", "x"), ("x", "x"))))
    known = np.array(detector.FIXED["4x4"][0])                                 # I4422^3, Brunner and Gisin
    found = False                                                              # up to the order of settings and A' = 1 - A
    from itertools import permutations
    for b in permutations(range(4)):
        for a in permutations(range(3)):
            for f in product((0, 1), repeat=3):
                c = balanced[:, [0] + [1 + i for i in b]][[0, 1] + [2 + i for i in a]].copy()
                for k, on in enumerate(f):
                    if on:
                        c[0] += c[2 + k]
                        c[2 + k] *= -1
                found |= (c == known).all()
    assert found


def test_wrong_tree_certificates_are_rejected(monkeypatch):
    with pytest.raises(Invalid):                                               # the multiplier is needed for A < 1
        [P.nonnegative(f, [(0, 1), (0, 1)]) for f in T.one_step(T.leaf_after, T.pair_after, 0 * T.A)]
    right = T.pair_after

    def wrong(side):
        d = right(side)
        d["1"][1] = (1 + 0 * T.A, "1+2A")
        return d
    with pytest.raises(Invalid):
        [P.nonnegative(f, [(0, 1), (0, 1)]) for f in T.one_step(T.leaf_after, wrong, (1 - T.A) / 2)]
    table = T.table

    def damaged(t):
        c = table(t)
        c[0][1] += 1
        return c
    monkeypatch.setattr(T, "table", damaged)
    with pytest.raises(Invalid):
        T.facet(("x", ("x", "x")))


def test_second_proof_for_the_caterpillar():
    """The determinant recursion of the external work order, for I_NN22 only: positive rewards r_i, sizes s_i, and F_n > 0."""
    r = np.random.default_rng(3)
    seen = 0
    for _ in range(4000):
        z = 10 ** r.uniform(-2, 1, 5) * np.exp(2j * np.pi * r.random(5))
        a, b, d, D = 0.0, 0.0, 0.0, -1 / 3
        for i, x in enumerate(z):
            s = abs(x) ** 2
            if i:
                q = (s - a + 1 - i) / 2 + np.sqrt((s - a - 1 + i) ** 2 / 4 + abs(x - b) ** 2) - s
                if q <= 0 or D + q >= 1:
                    break
                D, d = D + q, 2 * d + (s + q) * (i - 1 + a + q)
            a, b = a + s, b + x
            if i:
                assert abs(d - ((i + 1) * a - abs(b) ** 2)) < 1e-8 * (1 + d)
                if D >= 0:
                    seen += 1
                    assert d - D * (i + 1 + a - D) > 0
    assert seen > 500


# ---- triangle ----

def test_triangle_never_exceeds_seven_thirds():
    r = np.random.default_rng(4)
    z = 10 ** r.uniform(-2, 2, (20000, 3)) * np.exp(2j * np.pi * r.random((20000, 3)))
    z[:5000] = z[:5000].real
    z[:2000, 0], z[:2000, 1] = -1 / 3 + 0.03 * r.normal(size=2000), 1 / 3 + 0.03 * r.normal(size=2000)
    W = np.stack([z, np.ones_like(z)], -1)
    H = np.einsum("nia,nib->niab", W, W.conj())
    err = lambda i, j: (abs(W[:, i]) ** 2 + abs(W[:, j]) ** 2).sum(1) / 2 - abs(np.linalg.eigvalsh(H[:, i] - H[:, j])).sum(1) / 2
    v = 3 - err(0, 1) - err(0, 2) - err(1, 2)
    assert 2.3 < v.max() < 7 / 3


# ---- local models for all inequalities ----

def sphere(n=240, m=480):
    x, w = np.polynomial.legendre.leggauss(n)
    u, p = np.meshgrid(x, (np.arange(m) + 0.5) / m * 2 * np.pi, indexing="ij")
    q = np.sqrt(1 - u * u)
    return np.stack([q * np.cos(p), q * np.sin(p), u], -1), w[:, None] / 2 / m * np.ones((1, m))


bloch = lambda M: np.einsum("iab,ba->i", SIGMA, M).real


def test_sphere_part_of_the_weak_limit():
    L, w = sphere()
    h = (9 - 4 * L[..., 2] + 3 * L[..., 2] ** 2) / 4
    assert abs((h * w).sum() - 2.5) < 1e-12
    r = np.random.default_rng(5)
    for _ in range(60):
        z = 10 ** r.uniform(-2, 1.5) * np.exp(2j * np.pi * r.random())
        W = np.array([z, 1])
        f = np.minimum(h, 4 * np.maximum(L @ bloch(np.outer(W, W.conj())), 0))
        mass = (f * w).sum()
        assert mass > 1 - 1e-3                                                  # the lemma
        a = r.normal(size=2) + 1j * r.normal(size=2)
        A = np.outer(a, a.conj()) / (a.conj() @ a).real
        one = (f * w * (L @ bloch(A) > 0)).sum() / mass
        yes = (W.conj() @ A @ W).real
        assert one < yes + 2e-3 and 1 - one < abs(z) ** 2 + 1 - yes + 2e-3


def test_strongly_entangled_states_are_simulated():
    L, w = sphere()
    r = np.random.default_rng(6)
    for k in range(12):
        G = r.normal(size=(4, 1 + k % 3)) + 1j * r.normal(size=(4, 1 + k % 3))
        rho = (G @ G.conj().T / np.trace(G @ G.conj().T).real).reshape(2, 2, 2, 2)
        rv = bloch(np.einsum("aibi->ab", rho))
        n, v = np.linalg.norm(rv), L @ rv
        I = 1 + (1 - n * n) / n * np.arctanh(n)
        eta = (1 - n) / (I - n)
        h = 2 * (v + (1 - eta) * abs(v) + eta * np.sqrt(1 - n * n + v * v)) + 1 - (1 - eta) * n - eta * I
        M = [m @ m.conj().T for m in r.normal(size=(3, 2, 2)) + 1j * r.normal(size=(3, 2, 2))]
        S = np.linalg.inv(np.linalg.cholesky(sum(M)))
        a = r.normal(size=3)
        a, used = a / np.linalg.norm(a), 0
        plus = L @ a > 0
        assert abs((h * w * plus).sum() - (1 + a @ rv) / 2) < 2e-3
        for m in M:
            c = np.einsum("aibj,ji->ab", rho, S @ m @ S.conj().T)
            e, V = np.linalg.eigh(c)
            g = sum(4 * eta * e[i] * np.maximum(L @ bloch(np.outer(V[:, i], V[:, i].conj())), 0) for i in (0, 1))
            used = used + g
            assert abs((g * w * plus).sum() - eta * (np.trace(c).real + a @ bloch(c)) / 2) < 2e-3
        assert (h - used).min() > -1e-9


def test_the_floor_needs_its_density(monkeypatch):
    E1, E2 = FLOOR.averages()
    monkeypatch.setattr(FLOOR, "averages", lambda: (E1 + Fr(1, 100), E2 + Fr(1, 50) * E1 + Fr(1, 10000)))   # h + 1/100
    with pytest.raises(Invalid):
        FLOOR.bounded()


# ---- every inequality, and fixed settings ----

def test_limit_program_on_known_columns():
    """Columns -1/3, 1/3, M: the best inequality gives 7/3 - 16/(9(1+M^2))."""
    M = 20.0
    z = np.array([-1 / 3, 1 / 3, M])
    W = np.stack([z, np.ones(3)], 1)
    rays = np.array([[1, 1], [M, 1]])
    hit = (rays @ W.T) ** 2 / (rays ** 2).sum(1)[:, None]
    v = detector.limit_inequality(detector._limit_program(2, 3), hit, (W ** 2).sum(1) - hit)[0]
    assert abs(v - (7 / 3 - 16 / 9 / (1 + M * M))) < 1e-8


def test_searches_stay_below():
    a = detector.limit(3, 4, 12, 0, False, 20)
    b = detector.finite(3, 3, 0.1, 6, 0, False, 20)
    assert a["starts_above"] == b["starts_above"] == a["failed_programs"] == b["failed_programs"] == 0
    assert a["best"] > 2 and b["best"] > 1.9


def test_finite_program_equals_the_known_boundary():
    c, A, B = detector.FIXED["4x3"]
    a, b, ab = detector.probabilities(Fr(1, 10), A, B)
    alone = np.array([1.0] + [float(x) for x in a])
    joint = np.array([[[float(f) for f in first], [float(x - f) for x, f in zip([Fr(1)] + a, first)]]
                      for first in ([b[y]] + [ab[x][y] for x in range(4)] for y in range(3))])
    v = detector.finite_inequality(detector._finite_program(4, 3), alone, joint)[0]
    assert abs(1 / v - 0.435611047634) < 1e-9


def test_damaged_files_are_rejected():
    d = json.loads((PROOFS / "fixed_settings.json").read_text())
    t = Fr(d["t"])

    def broken(change):
        r = json.loads(json.dumps(d["records"][1]))
        change(r)
        with pytest.raises((Invalid, ValueError, IndexError)):
            FIXED.check(r, t)
    broken(lambda r: r.update(eta="435611/1000000"))
    broken(lambda r: r["table"][1].__setitem__(1, 2))
    broken(lambda r: r["B"].__setitem__(0, [1, 10000]))
    broken(lambda r: r["model"].pop())
    broken(lambda r: r["model"][0].__setitem__(1, "012"))
    c = json.loads((PROOFS / "columns.json").read_text())
    for change in (lambda r: r.update(above="3.5"), lambda r: r["columns"][0].__setitem__(0, 10 ** 7), lambda r: r["tests"].pop(),
                   lambda r: r["columns"][1].__setitem__(-1, 1)):
        r = json.loads(json.dumps(c[0]))
        change(r)
        with pytest.raises(Invalid):
            COL.check(r)
