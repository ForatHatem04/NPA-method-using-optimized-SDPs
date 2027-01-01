#!/usr/bin/env python3
"""Exact check of three experiments: up to which detector efficiency are these measurements local? Standard library only.

    python proofs/verify_fixed_settings.py [fixed_settings.json]

State |00> + t|11>, t = 1/10, integer measurement rays in the file, perfect detector for Alice, efficiency eta for Bob. All
statistics count, with the no-click event as Bob's third outcome. For each record:
  (1) at the stated eta the statistics are an explicit mixture of deterministic points, so they are local there, and for every
      smaller eta (more erasure);
  (2) the Bell inequality in the file has the local bound 0 and the value -P(A1) + eta * gain with gain > 0, zero at the stated
      eta, so every larger eta violates it. Hence no other Bell inequality does better with these measurements;
  (3) it is a facet, also of the larger local polytope in which "no click" is a separate outcome.
The white-noise figure is the fraction of (identity/4) in the state that the violation at the given eta survives.
"""
import json
import sys
from fractions import Fraction as Fr
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from polynomials import Invalid, need  # noqa: E402


def quantum(t, A, B):
    """P(A_x), P(B_y), P(A_x B_y) without losses."""
    n = lambda v: v[0] * v[0] + v[1] * v[1]
    alone = lambda v: Fr(v[0] ** 2 + t * t * v[1] ** 2) / ((1 + t * t) * n(v))
    both = lambda a, b: Fr((a[0] * b[0] + t * a[1] * b[1]) ** 2) / ((1 + t * t) * n(a) * n(b))
    return [alone(a) for a in A], [alone(b) for b in B], [[both(a, b) for b in B] for a in A]


def rank(rows, prime=2147483629):
    pivots = {}
    for v in rows:
        v = list(v)
        for k in sorted(pivots):
            if v[k]:
                f = v[k]
                v = [(x - f * y) % prime for x, y in zip(v, pivots[k])]
        k = next((k for k, x in enumerate(v) if x), None)
        if k is not None:
            inv = pow(v[k], -1, prime)
            pivots[k] = [x * inv % prime for x in v]
    return len(pivots)


def check(r, t):
    c, A, B, eta = r["table"], r["A"], r["B"], Fr(r["eta"])
    m, n = len(A), len(B)
    need(all(type(x) is int for v in c + A + B for x in v) and all(any(v) for v in A + B), "integers")
    need(len(c) == m + 1 and all(len(v) == n + 1 for v in c) and c[0][0] == 0 and 0 < eta < 1, "shape")
    a, b, ab = quantum(t, A, B)
    gain = sum(c[0][y + 1] * b[y] for y in range(n)) + sum(c[x + 1][0] * a[x] for x in range(m))
    need(all(c[x][0] == 0 for x in range(1, m + 1)), "margins of Alice, apart from the anchor")
    gain += sum(c[x + 1][y + 1] * ab[x][y] for x in range(m) for y in range(n))
    need(gain > 0 and -a[0] + eta * gain == 0, "the stated efficiency")
    # (2) deterministic values: Bob's first outcome counts, his second and "no click" do not
    score = lambda s, f: -s[0] + sum(c[0][y + 1] + sum(c[x + 1][y + 1] for x in range(m) if s[x]) for y in range(n) if f[y])
    on_face, worst = [], -10 ** 9
    for s in product((0, 1), repeat=m):
        for f in product((0, 1), repeat=n):
            v = score(s, f)
            worst = max(worst, v)
            if v == 0:
                on_face.append((s, f))
    need(worst == 0, "local bound")
    flat = lambda s, v: [x * y for x in (1, *s) for y in (1, *v)]
    two = rank(flat(s, f) for s, f in on_face)
    three = rank(flat(s, [int(o == k) for o in d for k in (0, 1)]) for s, f in on_face
                 for d in product(*[(0,) if x else (1, 2) for x in f]))
    need(two == (m + 1) * (n + 1) - 1 and three == (m + 1) * (2 * n + 1) - 1, "not a facet")
    # (1) the local model
    total, weight = {}, Fr(0)
    for s, d, w in r["model"]:
        s, d, w = [int(x) for x in s], [int(x) for x in d], Fr(w)
        need(len(s) == m and len(d) == n and set(s) <= {0, 1} and set(d) <= {0, 1, 2} and w >= 0, "a deterministic point")
        weight += w
        for x, sx in enumerate([1] + s):
            if sx:
                total[x, None, None] = total.get((x, None, None), 0) + w
                for y, o in enumerate(d):
                    total[x, y, o] = total.get((x, y, o), 0) + w
    need(weight == 1, "weights")
    for x in range(m + 1):
        alone = a[x - 1] if x else Fr(1)
        need(total.get((x, None, None), 0) == alone, "Alice's margin")
        for y in range(n):
            first = ab[x - 1][y] if x else b[y]
            want = (eta * first, eta * (alone - first), (1 - eta) * alone)
            need(tuple(total.get((x, y, o), 0) for o in range(3)) == want, "the joint probabilities")
    # white noise: margins 1/2 and joint 1/4
    flat_noise = Fr(sum(c[0][1:]), 2) + Fr(sum(sum(v[1:]) for v in c[1:]), 4)
    noise = {}
    for e in (Fr(44, 100), Fr(45, 100), Fr(1, 2)):
        pure, white = -a[0] + e * gain, -Fr(1, 2) + e * flat_noise
        need(white < 0, "white noise")
        noise[str(e)] = pure / (pure - white) if pure > 0 else Fr(0)
    return eta, two, three, len(r["model"]), noise


def main(path):
    d = json.loads(Path(path).read_text())
    need(len(d["records"]) > 0, "no records")
    for r in d["records"]:
        eta, two, three, k, noise = check(r, Fr(d["t"]))
        print("PASS %s: local if and only if eta <= %.12f (%d points; facet ranks %d and %d); white noise survived at eta = 0.44, 0.45, 0.50: %s"
              % (r["name"], eta, k, two, three, ", ".join("%.5f %%" % (100 * float(x)) for x in noise.values())))


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("fixed_settings.json"))
    except (Invalid, KeyError, ValueError, TypeError) as e:
        sys.exit("FAILED: %r" % e)
