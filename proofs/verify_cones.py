#!/usr/bin/env python3
"""Exact check: no level up to 3 describes the inequalities without a quantum advantage. Standard library only.

    python proofs/verify_cones.py [cones.json]

Take objectives c with c = 0 at the deterministic point "all effects 0" in the scenario 3322. Let K(S) be the cone of those
that the NPA relaxation with the rows S proves to be <= 0 everywhere, and N those that no no-signalling box makes positive.
Each record separates two cones: a feasible moment matrix X of the weaker relaxation with c . X > 0, and a sum of squares
c + sum Z_ij w_i^* w_j = 0 with Z positive definite over the nonempty words of the stronger one. Result:

    N + K(level 1)  <  K(1+AB)  <  K(level 2)  <  K(level 3)        (all inclusions strict)

so "1+AB cannot prove it" never means "there is a quantum advantage", and the 6 x 6 test of level 1 together with the
closed form of no-signalling does not reach all of 1+AB. For the first record X also gives nonnegative
probabilities to all outcomes of every pair, so it belongs to both weak relaxations at once. Each separation is open: it survives
a change of every coefficient by less than the printed radius.
"""
import json
import sys
from fractions import Fraction as Fr
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_dimension import Invalid, PAIRS, need, projector_word, word_list  # noqa: E402

LEVEL1 = [()] + [(i,) for i in range(6)]
AB = LEVEL1 + PAIRS
LEVEL2 = AB + [p for s in ((0, 1, 2), (3, 4, 5)) for p in permutations(s, 2)]
WEAK = (("level 1 and no-signalling", LEVEL1), ("1+AB", AB), ("level 2", LEVEL2))
STRONG = ("1+AB", "level 2", "1+AB+AAB+ABB, inside level 3")
LARGEST = (AB, LEVEL2, AB + [(i, j, b) for i, j in permutations((0, 1, 2), 2) for b in (3, 4, 5)]
           + [(a, i, j) for a in (0, 1, 2) for i, j in permutations((3, 4, 5), 2)])


def positive_definite(A):
    A, last = [list(r) for r in A], 1
    need(all(len(r) == len(A) and all(type(x) is int for x in r) for r in A) and A == [list(r) for r in zip(*A)], "symmetric integers")
    for k in range(len(A)):
        if A[k][k] <= 0:
            return False
        for i in range(k + 1, len(A)):
            for j in range(k + 1, len(A)):
                A[i][j] = (A[i][j] * A[k][k] - A[i][k] * A[k][j]) // last
        last = A[k][k]
    return True


def main(path):
    records = json.loads(Path(path).read_text())
    need(len(records) == 3, "three records")
    for k, r in enumerate(records):
        c = dict(zip(AB, r["cg"]))
        need(len(r["cg"]) == 16 and all(type(x) is int for x in r["cg"]) and c[()] == 0, "objective")
        low, high = word_list(r["low"], range(6)), word_list(r["hi"], range(6))
        need(set(low) == set(WEAK[k][1]) and () not in high, "word lists")
        need(set(high) <= set(LARGEST[k]), "the stronger level has other words")
        X, y = r["X"], {}
        need(len(X) == len(low) and positive_definite(X), "X")
        for i, u in enumerate(low):
            for j, v in enumerate(low):
                need(y.setdefault(projector_word(u[::-1] + v), X[i][j]) == X[i][j], "equal moments")
        if k == 0:
            for a, b in PAIRS:
                p = y[(a, b)]
                need(min(p, y[(a,)] - p, y[(b,)] - p, y[()] - y[(a,)] - y[(b,)] + p) >= 0, "probabilities")
        gain = Fr(sum(v * y[t] for t, v in c.items()), y[()])
        need(gain > 0, "no gain in the weak relaxation")
        Z, q = r["Z"], r["den"]
        need(type(q) is int and q > 0 and len(Z) == len(high) and positive_definite(Z), "Z")
        total = {t: q * v for t, v in c.items()}
        for i, u in enumerate(high):
            for j, v in enumerate(high):
                w = projector_word(u[::-1] + v)
                total[w] = total.get(w, 0) + Z[i][j]
        need(not any(total.values()), "the sum of squares does not match")
        # Z / q >= mu: a change e of the coefficients is absorbed on the diagonal and the pairs, norm at most 5/2 |e|
        e = next(e for e in range(40) if positive_definite([[(Z[i][j] << e) - (i == j) for j in range(len(Z))] for i in range(len(Z))]))
        radius = min(gain / 15, Fr(2, 5 * q << e))
        print("PASS: %-27s reaches %s > 0, %-29s proves <= 0; open radius %s" % (WEAK[k][0], gain, STRONG[k], radius))


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("cones.json"))
    except Invalid as e:
        sys.exit("FAILED: %s" % e)
