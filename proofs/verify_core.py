#!/usr/bin/env python3
"""Exact check of the I3322 row theorem. Standard library only.

    python proofs/verify_core.py [i3322_core.json]

Statement. Take the moment matrix of I3322 with the 7 rows of level 1 and any subset S of the 21 further rows
of level 2 (2^21 = 2,097,152 relaxations). Its value is within delta of the level-2 value if and only if S
contains the 16 words listed as "core", for every delta between the two numbers printed below.

Proof, from numbers this program checks with integers: (1) a dual matrix supported on level 1 and the core
bounds the value from above by U, and more rows cannot raise it; (2) a feasible level-2 matrix has value L,
so every superset lies in [L, U]; (3) for each core word w a feasible matrix without row w has value L_w, and
every subset that misses w has at least that value. The theorem holds for U - L <= delta < min L_w - U.
"""
import json
import sys
from fractions import Fraction
from itertools import permutations
from pathlib import Path

if not __debug__:
    raise SystemExit("run without -O: every check is an assertion")
A, B = ("A0", "A1", "A2"), ("B0", "B1", "B2")
LEVEL1 = [""] + list(A + B)
LEVEL2 = LEVEL1 + [a + b for a in A for b in B] + [x + y for s in (A, B) for x, y in permutations(s, 2)]
TERMS = LEVEL1 + [a + b for a in A for b in B]
I3322 = dict(zip(TERMS, [0, -1, 0, 0, -2, -1, 0, 1, 1, 1, 1, 1, -1, 1, -1, 0]))


def moment(v, w):
    """Name of <v^* w> after P^2 = P and [A, B] = 0; a word and its adjoint are the same moment."""
    v, w = ([u[k:k + 2] for k in range(0, len(u), 2)] for u in (v, w))
    word = []
    for party in "AB":
        for l in v[::-1] + w:
            if l[0] == party and not (word and word[-1] == l):
                word.append(l)
    back = [l for party in "AB" for l in reversed(word) if l[0] == party]
    return min("".join(word), "".join(back))


def positive_definite(X):
    """Leading principal minors by fraction-free elimination (Bareiss), all integers."""
    X, last = [list(r) for r in X], 1
    for k in range(len(X)):
        if X[k][k] <= 0:
            return False
        for i in range(k + 1, len(X)):
            for j in range(k + 1, len(X)):
                X[i][j], rest = divmod(X[i][j] * X[k][k] - X[i][k] * X[k][j], last)
                assert rest == 0
        last = X[k][k]
    return True


def main(path):
    d = json.loads(Path(path).read_text())
    rows, core, one = d["rows"], d["core"], 2 ** d["scale_bits"]
    assert len(rows) == 28 and set(rows) == set(LEVEL2) and set(d["base"]) == set(LEVEL1)
    assert len(set(core)) == len(core) and set(core) <= set(LEVEL2) - set(LEVEL1) and set(d["without"]) == set(core)
    *c, h = map(int, d["coefficients"])
    assert h == 1 and dict(zip(TERMS, c)) == I3322                      # the inequality itself, in projector form
    name = [[moment(v, w) for w in rows] for v in rows]
    integers = lambda X: len(X) == 28 and all(len(r) == 28 and all(type(x) is int for x in r) for r in X)

    def lower(X, scope):
        """Value of a feasible matrix on the rows of ``scope`` (entries over ``one``)."""
        assert integers(X)
        I, y = [i for i, r in enumerate(rows) if r in scope], {"": one}
        for i in I:
            for j in I:
                assert y.setdefault(name[i][j], X[i][j]) == X[i][j]     # equal moments, and <1> = 1
        assert positive_definite([[X[i][j] for j in I] for i in I])
        return Fraction(sum(x * y[t] for t, x in I3322.items() if x), one)

    def upper(F, scope):
        """Bound from the Gram matrix F F^T / one^2 on the rows of ``scope``; moments lie in [-1, 1]."""
        assert integers(F) and all(not any(f) for f, r in zip(F, rows) if r not in scope)
        s = {t: x * one * one for t, x in I3322.items()}
        for i, f in enumerate(F):
            for j, g in enumerate(F):
                s[name[i][j]] = s.get(name[i][j], 0) + sum(a * b for a, b in zip(f, g))
        return Fraction(s.pop("") + sum(map(abs, s.values())), one * one)

    U = upper(d["factor"], set(LEVEL1) | set(core))
    L = lower(d["full"], set(LEVEL2))
    without = {w: lower(X, set(LEVEL2) - {w}) for w, X in d["without"].items()}
    lo, hi = U - L, min(without.values()) - U
    assert 0 <= lo <= Fraction(1, 10 ** 7) < hi
    print(f"level-2 value in [{float(L):.12f}, {float(U):.12f}]")
    for w, x in sorted(without.items(), key=lambda t: t[1]):
        print(f"  without {w}: at least {float(x - U):.3e} above")
    print(f"PASS: for every delta from {float(lo):.3e} to {float(hi):.5e}, a subset reaches the level-2 value")
    print(f"within delta exactly when it contains all {len(core)} words: {' '.join(core)}")
    print(f"({2 ** (21 - len(core))} of the 2097152 subsets do)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("i3322_core.json"))
