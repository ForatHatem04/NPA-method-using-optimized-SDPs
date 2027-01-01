#!/usr/bin/env python3
"""Exact check of a theorem on the I3322 inequality with an imperfect detector. Standard library only.

    python proofs/verify_threshold.py [i3322_efficiency.json]

Let I(eta) = -P(A1)/eta - P(B2) - P(B3) + P(A1B1) + P(A1B2) + P(A1B3) + P(A2B2) + P(A3B3) - P(A2B1) - P(A3B1) - P(A3B2),
the I3322 expression for a perfect detector on Alice's side and efficiency eta on Bob's. Local models obey I(eta) <= 0.

THEOREM. Qubits (any state of Schmidt number at most two, any two-outcome measurements, any shared randomness) violate
I(eta) <= 0 if and only if eta > 3/7.

What is checked here, with integers and fractions only:
  (1) eta = 3/7: 3 I(3/7) = -7 P(A1) - 3 P(B2) - ... is <= 0 for all qubit strategies. A score is affine in each effect, so
      projectors suffice; on a qubit each is 0, 1 or of rank one. For each of the 13 cases (an input with a constant
      projector, or six of rank one) the file holds integers T and a rational positive definite H, and
      c + sum_ij (T H T^T)_ij w_i^* w_j has no term left but a constant <= 0. The algebra is that of verify_dimension.py.
  (2) eta < 3/7: I(eta) = I(3/7) - (1/eta - 7/3) P(A1) <= I(3/7).
  (3) eta > 3/7: for the state |00> + r^2 |11> and the rays a1 = (0,1), a2 = (-1,1), a3 = (1,r), b1 = (r^2/3,1),
      b2 = (-r^2/3,1), b3 = (r,1) the ratio J / P(A1), J = I(eta) + P(A1)/eta, is at least 7/3 - 25/9 r^2. Any r > 0 with
      25/9 r^2 < 7/3 - 1/eta gives J / P(A1) > 1/eta, that is I(eta) > 0.
  (4) a qutrit strategy with I(3/7) > 0: so "I(3/7) <= 0" is a dimension witness with no numerical error in it.
"""
import json
import sys
from fractions import Fraction as Fr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_dimension import (Invalid, deterministic, need, objective, projector_word, reflection_word, renamed,  # noqa: E402
                              restrict, strategy, word_list)


def expression(eta):
    """{term: coefficient} of I(eta); inputs A1, A2, A3 = 0, 1, 2 and B1, B2, B3 = 3, 4, 5."""
    c = {(0,): -1 / Fr(eta), (4,): Fr(-1), (5,): Fr(-1)}
    c.update({t: Fr(1) for t in ((0, 3), (0, 4), (0, 5), (1, 4), (2, 5))})
    c.update({t: Fr(-1) for t in ((1, 3), (2, 3), (2, 4))})
    return c


def positive_definite(A):
    """All leading principal minors of an integer matrix, by fraction-free elimination."""
    A, last = [list(r) for r in A], 1
    for k in range(len(A)):
        if A[k][k] <= 0:
            return False
        for i in range(k + 1, len(A)):
            for j in range(k + 1, len(A)):
                A[i][j], rest = divmod(A[i][j] * A[k][k] - A[i][k] * A[k][j], last)
                need(rest == 0, "elimination")
        last = A[k][k]
    return True


def gram(z, n):
    """(integer matrix Z, denominator) from T and the lower triangle of H."""
    T, q, L = z["T"], int(z["denominator"]), [[int(x) for x in r] for r in z["H"]]
    k = len(L)
    need(len(T) == n and all(len(r) == k and all(type(x) is int for x in r) for r in T) and q > 0, "shape of T")
    need(all(len(r) == i + 1 for i, r in enumerate(L)), "shape of H")
    H = [[L[max(i, j)][min(i, j)] for j in range(k)] for i in range(k)]
    need(positive_definite(H), "H is not positive definite")
    TH = [[sum(t * H[a][b] for a, t in enumerate(r) if t) for b in range(k)] for r in T]
    return [[sum(x * t for x, t in zip(u, v) if t) for v in T] for u in TH], q


def remainder(c, h, z, letters, reflections):
    """All coefficients of c + sum Z_ij w_i^* w_j; c has integer values over h."""
    words = word_list(z["words"], letters)
    Z, q = gram(z, len(words))
    total = {}

    def add(key, x):
        total[key] = total.get(key, 0) + x
    for t, v in c.items():
        if not reflections:
            add(t, v * q)
        else:                                               # P = (1 + S) / 2; everything times 4
            for s in {(), t, *((i,) for i in t)}:
                add(((), s), v * q * 4 // 2 ** len(t))
    for i, u in enumerate(words):
        for j, v in enumerate(words):
            if Z[i][j]:
                w = u[::-1] + v
                if reflections:
                    for key, x in reflection_word(w):
                        add(key, 4 * h * Z[i][j] * x)
                else:
                    add(projector_word(w), h * Z[i][j])
    one = ((), ()) if reflections else ()
    constant = total.pop(one, 0)
    need(not any(total.values()), "a term is left over")
    return Fr(constant, (4 if reflections else 1) * h * q)


def family(r):
    """(J, P(A1)) of the strategy in (3), from explicit vectors."""
    t = r * r
    a, b = [(0, 1), (-1, 1), (1, r)], [(t / 3, 1), (-t / 3, 1), (r, 1)]
    norm = lambda v: v[0] ** 2 + v[1] ** 2
    joint = lambda x, y: Fr((a[x][0] * b[y][0] + t * a[x][1] * b[y][1]) ** 2) / (norm(a[x]) * norm(b[y]) * (1 + t * t))
    alone = lambda v: Fr(v[0] ** 2 + t * t * v[1] ** 2) / (norm(v) * (1 + t * t))
    c = expression(1)
    val = sum(x * (joint(k[0], k[1] - 3) if len(k) == 2 else alone(a[k[0]] if k[0] < 3 else b[k[0] - 3])) for k, x in c.items())
    return val + alone(a[0]), alone(a[0])


def main(path):
    d = json.loads(Path(path).read_text())
    eta, m = Fr(d["eta"]), d["multiplied_by"]
    c, h = objective(d["inequality"])
    need(h == 1 and {k: Fr(v) for k, v in c.items() if v} == {k: m * v for k, v in expression(eta).items()} and m > 0, "the inequality")
    need(max(deterministic(c).values()) == 0, "local bound")
    need(len(d["constant"]) == 12, "twelve constant cases")
    print("%d I(%s) has coefficients %s; local maximum 0" % (m, eta, sorted({v for v in c.values() if v})))
    worst = max(remainder(renamed(restrict(c, k // 2, k % 2), k // 2), h, z, (0, 1, 3, 4, 5), False) for k, z in enumerate(d["constant"]))
    last = remainder(c, h, d["rank_one"], range(6), True)
    need(worst <= 0 and last <= 0, "a positive constant is left")
    print("PASS (1): no qubit strategy has I(%s) > 0; (2): nor I(eta) > 0 for any eta < %s" % (eta, eta))
    if eta == Fr(3, 7):
        # numerators and denominators have degree at most 24 in r, so 60 points decide the identity
        for k in range(1, 61):
            r = Fr(k, 7)
            J, p = family(r)
            gap = (Fr(25, 9) * r ** 2 + Fr(4, 27) * r ** 4 + Fr(7, 27) * r ** 6) / ((1 + r ** 2) * (1 + r ** 4 / 9))
            need(p > 0 and Fr(7, 3) - J / p == gap, "the strategy family")
        # 25/9 r^2 (1 + r^2)(1 + r^4/9) - numerator has only nonnegative coefficients
        need(Fr(25, 9) >= Fr(4, 27) and Fr(25, 81) >= Fr(7, 27), "the bound 25/9 r^2")
        print("PASS (3): J/P(A1) >= 7/3 - 25/9 r^2, so every eta > 3/7 is violated by qubits")
        e, r = Fr(43, 100), Fr(1, 40)
        J, p = family(r)
        need(J - p / e > 0, "example")
        print("          for example eta = 0.43, r = 1/40: I = %.3e > 0" % float(J - p / e))
    if d.get("qutrit"):
        v, dim = strategy(d["qutrit"], c, h, 0)
        need(dim == 3 and v > 0, "the qutrit strategy")
        print("PASS (4): a qutrit strategy gives %d I(%s) = %s = %.6f > 0" % (m, eta, v, float(v)))


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("i3322_efficiency.json"))
    except Invalid as e:
        sys.exit("FAILED: %s" % e)
