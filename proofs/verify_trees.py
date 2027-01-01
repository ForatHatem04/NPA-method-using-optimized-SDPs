#!/usr/bin/env python3
"""Exact check of a theorem on infinitely many Bell inequalities with an imperfect detector. Standard library only.

    python proofs/verify_trees.py [--leaves 7]

Every rooted binary tree with N >= 3 leaves gives an inequality with N settings on each side. Bob's settings are the leaves,
Alice's are one anchor A and one test A_v per inner node v, which answers "left" or "right". With G_i = P(., B_i) this is

    sum_i P(A B_i) - sum_v e_v  <=  P(A)/eta ,   e_v = sum_{i right of v} P(A_v B_i) + sum_{i left of v} P(not A_v, B_i) ,

for a perfect detector on Alice's side and efficiency eta on Bob's (no click counts as "not B"). The caterpillar is I_NN22,
with I3322 for N = 3.

THEOREM. For every such tree, states of Schmidt number at most two violate it if and only if eta > 3/7.

The argument is written out in docs/detector_limits.md. In short: a leaf with the ray w = (z, 1) is worth 1 - w* Q w, where Q is
the sum of the projections that the tests above charge to it. With Q = [[A, B], [B*, C]], D = |B|^2/A, c = C - D put

    leaf(Q) = 1 - c ,   pair(Q) = 1 + 1/(1+2A) - 2c - D/(1+A) ,   Psi = max(0, leaf, pair) .

Then Psi(Q + P) + Psi(Q + 1 - P) <= Psi(Q) for every projection P and Q >= 0 with tr Q >= 1, so by induction no subtree is
worth more than Psi(Q). At the root Q = 0 the two sides have Q = P and 1 - P, and Psi(P) + Psi(1 - P) <= 7/3.

Checked here, with fractions only: (1) the two-column bound; (2) pair(Q) is the best value of two leaves; (3) the change
of c and D when a projection is added; (4) leaf + pair <= pair and pair + pair <= pair when tr Q >= 1, by sign certificates
for 12 polynomials in two variables; (5) the root; (6) strategies above 3/7; (7) for every shape with few leaves: local maximum 0,
the caterpillar is I_NN22, and the inequality is a facet of the local polytope.
"""
import sys
from collections import Counter
from fractions import Fraction as Fr
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from polynomials import Invalid, Poly, need, nonnegative, variables  # noqa: E402


# ---- (1) to (3): identities -------------------------------------------------------------------------------------------

def two_columns():
    """w1 = (M+V, 1), w2 = (M-V, 1): e(w1 w1*, w2 w2*) >= 1 + m^2 + v^2 - 2 v sqrt(1+m^2), m = |M|, v = |V|."""
    Mx, My, Vx, Vy = variables("Mx", "My", "Vx", "Vy")
    m2, v2 = Mx * Mx + My * My, Vx * Vx + Vy * Vy
    s1, s2 = (Mx + Vx) ** 2 + (My + Vy) ** 2, (Mx - Vx) ** 2 + (My - Vy) ** 2
    need(s1 + s2 == 2 * (m2 + v2), "sum of the sizes")
    # the difference has trace s1-s2 and determinant -|z1-z2|^2 = -4 v^2, so its trace norm is sqrt((s1-s2)^2 + 16 v^2)
    need(16 * m2 * v2 - (s1 - s2) ** 2 == 16 * (Mx * Vy - My * Vx) ** 2, "(s1-s2)^2 <= 16 m^2 v^2")


def reduced(f, i, square):
    """f with x_i^2 replaced by a polynomial."""
    parts = f.collect(i)
    x = Poly({tuple(int(j == i) for j in range(f.n)): 1}, f.n)
    return sum((g * square ** (k // 2) * x ** (k % 2) for k, g in enumerate(parts)), Poly({}, f.n))


def best_pair():
    """The value of two leaves under the charge Q is pair(Q) minus two squares; B = b >= 0 is the worst phase."""
    A, b, C, m, v, w = variables("A", "b", "C", "m", "v", "w")                  # w = sqrt(1+m^2)
    value = 1 + 2 * v * w - m * m - v * v - 2 * (A * m * m - 2 * b * m + C) - 2 * A * v * v
    k, g = 1 + 2 * A, 2 * A * (1 + A)
    # everything times k g A:  c = C - b^2/A, D = b^2/A
    pair = k * g * A + g * A - 2 * k * g * (A * C - b * b) - 2 * A * k * b * b
    squares = g * A * (k * v - w) ** 2 + A * (g * m - b * k) ** 2 * 2
    need(reduced(value * k * g * A - pair + squares, 5, 1 + m * m) == 0, "the best pair")


def charge():
    """c and D of Q + yy*, y = (u, w): Q = [[A, A beta], [., A|beta|^2 + c]] with beta = x + iy."""
    A, c, x, y, u, w = variables("A", "c", "x", "y", "u", "w")
    C, size, cross = c + A * (x * x + y * y) + w * w, A + u * u, (A * x + u * w) ** 2 + (A * y) ** 2
    need(C * size - cross == c * size + A * ((u * x - w) ** 2 + (u * y) ** 2), "the change of c")


# ---- (4): the inequality for one step ---------------------------------------------------------------------------------

A, p = variables("A", "p")
s = 1 - p
FACTORS = {"A+p": A + p, "A+s": A + s, "1+A+p": 1 + A + p, "1+A+s": 1 + A + s, "1+2A+2p": 1 + 2 * A + 2 * p,
           "1+2A+2s": 1 + 2 * A + 2 * s, "1+A": 1 + A, "1+2A": 1 + 2 * A}                    # all positive for A > 0


def over(names):
    r = Poly({(0, 0): 1}, 2)
    for k in names:
        r = r * FACTORS[k]
    return r


def added(terms):
    """Sum of numerator / (product of factors) as (numerator, factors)."""
    names = sorted(set().union(*(t[1:] for t in terms)))
    return sum((t[0] * over(k for k in names if k not in t[1:]) for t in terms), Poly({}, 2)), names


def leaf_after(side):
    """leaf(Q + yy*) as {1, |beta|^2, x}: terms; x = Re beta stands with a factor sqrt(ps). `side` exchanges p and s."""
    P, S, a, sg = (p, s, "A+p", 1) if side == 0 else (s, p, "A+s", -1)
    return {"1": [(1 + 0 * A,), (-A * S, a)], "b": [(-A * P, a)], "x": [(2 * sg * A, a)]}


def pair_after(side):
    P, S, a, sg, e, h = (p, s, "A+p", 1, "1+A+p", "1+2A+2p") if side == 0 else (s, p, "A+s", -1, "1+A+s", "1+2A+2s")
    return {"1": [(1 + 0 * A,), (1 + 0 * A, h), (-2 * A * S, a), (-P * S, a, e)],
            "b": [(-2 * A * P, a), (-A * A, a, e)], "x": [(4 * sg * A, a), (-2 * sg * A, a, e)]}


def one_step(first, second, mu):
    """pair(Q) - first(Q+P) - second(Q+1-P) - mu (tr Q - 1) at c = 0 is b |beta|^2 + x sqrt(ps) Re beta + one; the multiple
    of c left over is (1 or 2) - mu >= 0. Returns the three polynomials that must be >= 0."""
    need(first is not leaf_after or second is not leaf_after, "two leaves are (2)")
    pair = {"1": [(1 + 0 * A,), (1 + 0 * A, "1+2A")], "b": [(-A, "1+A")], "x": []}
    l, r = first(0), second(1)
    part = {k: pair[k] + [(-t[0], *t[1:]) for t in l[k] + r[k]] for k in pair}
    part["1"] += [(-mu * (A - 1),)]
    part["b"] += [(-mu * A,)]
    (one, n1), (b, nb), (x, nx) = added(part["1"]), added(part["b"]), added(part["x"])
    # 4 b one - ps x^2 over positive denominators, without the factors that both sides share
    left, right = Counter(nx + nx), Counter(nb + n1)
    disc = 4 * b * one * over((left - right).elements()) - p * s * x * x * over((right - left).elements())
    need(all(k[0] >= 1 for k in b.c) and all(k[0] >= 1 for k in disc.c), "a factor A")
    drop = lambda f: Poly({(k[0] - 1, k[1]): v for k, v in f.c.items()}, 2)
    return drop(b), one, drop(disc)


def reversed_in_A(f):
    """x^n f(1/x, p), for A = 1/x in [1, infinity)."""
    n = f.degree(0)
    return Poly({(n - k[0], k[1]): v for k, v in f.c.items()}, 2)


def steps():
    boxes = 0
    for first, second in ((leaf_after, pair_after), (pair_after, pair_after)):
        for f in one_step(first, second, (1 - A) / 2):                       # 0 <= mu <= 1/2 for A <= 1
            boxes += nonnegative(f, [(0, 1), (0, 1)])
        for f in one_step(first, second, 0 * A):
            boxes += nonnegative(reversed_in_A(f), [(0, 1), (0, 1)])
    return boxes


def root():
    """Psi(xx*) = pair(xx*) = 1 + 2p^2/((1+p)(1+2p)) =: F(p) >= 1 for x = (sqrt p, .), and F(p) + F(1-p) <= 7/3."""
    U, W = (1 + p) * (1 + 2 * p), (1 + s) * (1 + 2 * s)
    need((1 + p) * (1 + 2 * p) + (1 + p) - s * (1 + 2 * p) == U + 2 * p * p, "pair(xx*)")
    need(Fr(1, 3) * U * W - 2 * p * p * W - 2 * s * s * U == Fr(5, 3) * p * s * (2 * p - 1) ** 2, "the root")


# ---- (6) and (7): the inequalities ------------------------------------------------------------------------------------

def shapes(n):
    """All rooted binary trees with n unlabelled leaves, as nested pairs."""
    if n == 1:
        return ["x"]
    return [(l, r) for k in range(1, n // 2 + 1) for i, l in enumerate(shapes(k)) for j, r in enumerate(shapes(n - k))
            if 2 * k < n or i <= j]


def nodes(t, first=0):
    """([(left leaves, right leaves), ...], number of leaves)."""
    if t == "x":
        return [], 1
    a, n = nodes(t[0], first)
    b, m = nodes(t[1], first + n)
    return a + b + [(tuple(range(first, first + n)), tuple(range(first + n, first + n + m)))], n + m


def table(t):
    """(N+1) x (N+1) coefficients without the term P(A)/eta; row and column 0 are the margins, row 1 the anchor."""
    inner, n = nodes(t)
    c = [[0] * (n + 1) for _ in range(n + 1)]
    for i in range(n):
        c[1][i + 1] = 1
    for v, (l, r) in enumerate(inner):
        for i in l:
            c[0][i + 1] -= 1
            c[v + 2][i + 1] += 1
        for i in r:
            c[v + 2][i + 1] -= 1
    return c


def facet(t, prime=2147483629):
    """Local maximum 0 of the inequality at eta = 1, and the deterministic points on it span a hyperplane."""
    c, (inner, n) = table(t), nodes(t)
    c[1][0] = -1
    pivots, size = {}, (n + 1) ** 2
    for b in product((0, 1), repeat=n):
        row = [r[0] + sum(r[j + 1] for j in range(n) if b[j]) for r in c]     # the value is row[0] + sum_x a_x row[x]
        need(row[0] + sum(max(0, x) for x in row[1:]) <= 0, "local maximum")
        if row[0] + sum(max(0, x) for x in row[1:]) < 0 or len(pivots) == size - 1:
            continue
        for a in product(*[(1,) if x > 0 else (0,) if x < 0 else (0, 1) for x in row[1:]]):
            v = [x * y for x in (1,) + a for y in (1,) + b]
            for k in sorted(pivots):                                          # elimination modulo a prime: a lower bound on the rank
                if v[k]:
                    f, q = v[k], pivots[k]
                    v = [(x - f * y) % prime for x, y in zip(v, q)]
            k = next((k for k, x in enumerate(v) if x), None)
            if k is not None:
                inv = pow(v[k], -1, prime)
                pivots[k] = [x * inv % prime for x in v]
    need(len(pivots) == size - 1, "not a facet")


def strategies():
    """Three leaves of any larger tree, the other B_i = 0, form I3322; its family of strategies is in verify_threshold.py."""
    from verify_threshold import expression, family
    for k in range(1, 61):                                                    # degree at most 24 in r: 60 points decide
        r = Fr(k, 7)
        J, q = family(r)
        gap = (Fr(25, 9) * r ** 2 + Fr(4, 27) * r ** 4 + Fr(7, 27) * r ** 6) / ((1 + r ** 2) * (1 + r ** 4 / 9))
        need(q > 0 and Fr(7, 3) - J / q == gap, "the strategies")
    c, mine = table(("x", ("x", "x"))), expression(1)                          # the same inequality, settings renamed
    c[1][0] = -1
    flat = {(): 0, **{(i,): c[i + 1][0] for i in range(3)}, **{(3 + j,): c[0][j + 1] for j in range(3)}}
    flat.update({(i, 3 + j): c[i + 1][j + 1] for i in range(3) for j in range(3)})

    def moved(a, b, flips):
        out = Counter()
        for k, v in flat.items():
            x = [q for q in k if q < 3]
            y = tuple(3 + b[q - 3] for q in k if q >= 3)
            if x and x[0] in flips:                                            # A -> 1 - A
                out[y] += v
                v = -v
            out[tuple(a[q] for q in x) + y] += v
        return {k: v for k, v in out.items() if v}
    from itertools import permutations
    target = {k: v for k, v in mine.items() if v}
    need(any(moved(a, b, f) == target for a in permutations(range(3)) for b in permutations(range(3))
             for f in ((), (1,), (2,), (1, 2))), "three leaves are I3322")


def main(leaves=7):
    two_columns(), best_pair(), charge()
    print("PASS (1)-(3): the two-column bound, the best pair, the change of a charge")
    print("PASS (4): one step, %d boxes for 12 polynomials" % steps())
    root()
    print("PASS (5): the root gives 7/3: no state of Schmidt number two violates any tree inequality at eta <= 3/7")
    strategies()
    print("PASS (6): J/P(A) >= 7/3 - 25/9 r^2 for 0 < r: every tree with N >= 3 leaves is violated for every eta > 3/7")
    for n in range(3, leaves + 1):
        todo = shapes(n)
        for t in todo:
            facet(t)
        print("PASS (7): N = %d: %d shapes, all with local maximum 0 and all facets" % (n, len(todo)))


if __name__ == "__main__":
    try:
        main(int(sys.argv[sys.argv.index("--leaves") + 1]) if "--leaves" in sys.argv else 6)
    except Invalid as e:
        sys.exit("FAILED: %s" % e)
