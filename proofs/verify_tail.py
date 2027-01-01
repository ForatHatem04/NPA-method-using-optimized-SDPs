#!/usr/bin/env python3
"""Exact check of the 88 atlas instances that the first million-row runs left open.

    python proofs/verify_tail.py [atlas_tail.npz]

For every instance the file holds the Bell coefficients as integers over a common denominator, an explicit
quantum strategy and a factor of a dual matrix, all integers. This program needs NumPy only to read them;
every number that decides something is a Python integer or fraction. It proves, for each instance,

    strategy value <= quantum value <= dual bound,   dual bound - strategy value <= (local range) / 10^4.

Why the two ends are valid: see batchnpa/certify/exact.py. The words are re-derived here from the rules
P_x^2 = P_x and [A, B] = 0; nothing is imported from the package.
"""
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np

if not __debug__:
    raise SystemExit("run without -O: every check is an assertion")
B_, F_ = 2 ** 42, 2 ** 44
TERMS = [()] + [(l,) for l in ("A0", "A1", "A2", "B0", "B1", "B2")] + [("A%d" % x, "B%d" % y) for x in range(3) for y in range(3)]


def split(word):
    return tuple(word[k:k + 2] for k in range(0, len(word), 2))


def reduce(letters):
    """Alice's letters first, then Bob's, with equal neighbours merged."""
    out = []
    for party in "AB":
        last = None
        for l in letters:
            if l[0] == party:
                if l != last:
                    out.append(l)
                last = l
    return tuple(out)


def moment(v, w):
    """Name of <v^* w>: a word and its adjoint have the same real part."""
    a = reduce(v[::-1] + w)
    return min(a, reduce(a[::-1]))


def moments_of(rows):
    """The table of moments, after checking what the bound needs: distinct reduced rows that contain the
    identity and, with every word, the word without its first letter. Then 0 <= <w^* w> <= 1 for every
    row by induction (<v^* P v> <= <v^* v>), so every entry of a feasible matrix lies in [-1, 1]."""
    rows = [split(str(r)) for r in rows]
    have = set(rows)
    assert len(have) == len(rows) and () in have and set(TERMS) <= have
    assert all(reduce(r) == r and (not r or r[1:] in have) for r in rows)
    return [[moment(v, w) for w in rows] for v in rows]


def upper(names, F, c, h):
    n = len(names)
    assert F.dtype.kind == "i" and F.shape == (n, n)
    F = [[int(x) for x in r] for r in F]
    S = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            S[i][j] = S[j][i] = sum(a * b for a, b in zip(F[i], F[j]))
    total = {t: x * F_ * F_ for t, x in zip(TERMS, c)}
    for i in range(n):
        for j in range(n):
            total[names[i][j]] = total.get(names[i][j], 0) + h * S[i][j]
    return Fraction(total.pop(()) + sum(abs(x) for x in total.values()), h * F_ * F_)


def lower(p, M, c, h):
    d = len(p)
    assert p.dtype.kind == M.dtype.kind == "i" and M.shape == (6, d, d)
    p, M = [int(x) for x in p], [[[int(x) for x in r] for r in m] for m in M]
    for m in M:                                                  # a symmetric contraction
        assert all(m[i][j] == m[j][i] for i in range(d) for j in range(i))
        assert max(sum(abs(sum(a * b for a, b in zip(m[i], m[j]))) for j in range(d)) for i in range(d)) <= B_ * B_
        for i in range(d):
            m[i][i] += B_                                        # twice the effect, times B_
    s = sum(x * x for x in p)
    assert s > 0
    one = [Fraction(sum(p[i] * p[i] * m[i][i] for i in range(d)), 2 * B_ * s) for m in M]
    two = [Fraction(sum(p[i] * p[j] * a[i][j] * b[i][j] for i in range(d) for j in range(d)), 4 * B_ * B_ * s)
           for a in M[:3] for b in M[3:]]
    return sum((x * v for x, v in zip(c, [Fraction(1)] + one + two)), Fraction(0)) / h


def local_range(c, h):
    v = [c[0] + sum(x * a for x, a in zip(c[1:7], s)) + sum(c[7 + 3 * i + j] * s[i] * s[3 + j] for i in range(3) for j in range(3))
         for s in product((0, 1), repeat=6)]
    return Fraction(max(v) - min(v), h)


def main(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    names = [str(x) for x in d["names"]]
    assert len(set(names)) == len(names)
    tables, worst, dims, levels = {}, (Fraction(0), ""), [], []
    for i, name in enumerate(names):
        *c, h = (int(x) for x in d[f"c{i}"])
        assert len(c) == 16 and h > 0
        n = len(d[f"F{i}"])
        if n not in tables:
            tables[n] = moments_of(d[f"rows{n}"])
        U, L, R = upper(tables[n], d[f"F{i}"], c, h), lower(d[f"p{i}"], d[f"M{i}"], c, h), local_range(c, h)
        assert R > 0 and L <= U and 10000 * (U - L) <= R, name
        worst = max(worst, ((U - L) / R, name))
        dims.append(len(d[f"p{i}"])), levels.append(n)
    count = lambda a: {k: a.count(k) for k in sorted(set(a))}
    print(f"PASS: {len(names)} instances, rows {count(levels)}, local dimensions {count(dims)}")
    print(f"largest width / range: {float(worst[0]):.6e} ({worst[1]})")
    return names


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("atlas_tail.npz"))
