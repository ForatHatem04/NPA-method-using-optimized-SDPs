#!/usr/bin/env python3
"""Exact lower bounds on 1/eta for tree inequalities and entangled states of local dimension d > 2. Standard library only.

    python proofs/verify_columns.py [columns.json]

docs/detector_limits.md: for columns w_i = (z_i, 1) in Q^d and a projection T_v at every inner node v, accepting the columns
on its left, there are states of Schmidt rank d and measurements whose ratio J/P(A) comes as close as one likes to

    N - sum_v [ sum_{i left of v} |(1 - T_v) w_i|^2 + sum_{i right of v} |T_v w_i|^2 ] .

Each record holds integer columns, a basis of each T_v, and the bound that this number must exceed.
"""
import json
import sys
from fractions import Fraction as Fr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from polynomials import Invalid, need  # noqa: E402
from verify_trees import nodes  # noqa: E402


def parse(s):
    def go(i):
        if s[i] == "x":
            return "x", i + 1
        need(s[i] == "(", "shape")
        a, i = go(i + 1)
        b, i = go(i)
        need(s[i] == ")", "shape")
        return (a, b), i + 1
    t, i = go(0)
    need(i == len(s), "shape")
    return t


def check(r):
    d, n, q = r["dimension"], r["settings"], r["denominator"]
    inner, k = nodes(parse(r["shape"]))
    W = r["columns"]
    need(k == n == len(W) and len(r["tests"]) == len(inner) and q > 0, "shape")
    need(all(len(w) == d and w[-1] == q and all(type(x) is int for x in w) for w in W), "columns")
    dot = lambda u, v: sum(x * y for x, y in zip(u, v))
    cost = Fr(0)
    for (left, right), basis in zip(inner, r["tests"]):
        axes = []                                                              # an exact orthogonal basis
        for v in basis:
            need(len(v) == d and all(type(x) is int for x in v), "a test")
            for u in axes:
                f = Fr(dot(v, u)) / dot(u, u)
                v = [x - f * y for x, y in zip(v, u)]
            need(any(v), "a dependent basis")
            axes.append(v)
        inside = lambda w: sum(Fr(dot(u, w)) ** 2 / dot(u, u) for u in axes)
        cost += sum(dot(W[i], W[i]) - inside(W[i]) for i in left) + sum(inside(W[i]) for i in right)
    value = n - cost / q ** 2
    need(value > Fr(r["above"]), "the value is %.9f, not above %s" % (value, r["above"]))
    return value


def main(path):
    for r in json.loads(Path(path).read_text()):
        v = check(r)
        print("PASS d = %d, N = %d, %s: 1/eta > %s, that is violated from eta = %.6f on" % (r["dimension"], r["settings"], r["shape"], r["above"], 1 / v))


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("columns.json"))
    except (Invalid, KeyError, ValueError, TypeError, IndexError) as e:
        sys.exit("FAILED: %r" % e)
