"""Polynomials with rational coefficients, and exact sign certificates on boxes. Standard library only.

A polynomial of degree n in x is sum_i b_i C(n,i) x^i (1-x)^(n-i) with b_i = sum_{j<=i} c_j C(i,j)/C(n,j). The basis is
nonnegative on [0,1] and sums to one, so the least b_i bounds the polynomial from below; in several variables one converts
each of them. A box that fails is halved. Nothing is rounded.
"""
from fractions import Fraction as Fr
from math import comb


class Invalid(Exception):
    """A check failed."""


def need(ok, what):                                         # not an assert, which python -O drops
    if not ok:
        raise Invalid(what)


class Poly:
    """{exponents: coefficient}; `variables("a", "b")` makes the generators."""
    __slots__ = ("c", "n")

    def __init__(self, c, n):
        self.c, self.n = {k: Fr(v) for k, v in c.items() if v}, n

    def _other(self, o):
        return o if isinstance(o, Poly) else Poly({(0,) * self.n: Fr(o)}, self.n)

    def __add__(self, o):
        o, c = self._other(o), dict(self.c)
        for k, v in o.c.items():
            c[k] = c.get(k, 0) + v
        return Poly(c, self.n)

    def __mul__(self, o):
        o, c = self._other(o), {}
        for k, v in self.c.items():
            for m, w in o.c.items():
                e = tuple(map(int.__add__, k, m))
                c[e] = c.get(e, 0) + v * w
        return Poly(c, self.n)

    def __pow__(self, k):
        r = Poly({(0,) * self.n: 1}, self.n)
        for _ in range(k):
            r = r * self
        return r
    __radd__, __rmul__ = __add__, __mul__
    __neg__ = lambda self: self * -1
    __sub__ = lambda self, o: self + self._other(o) * -1
    __rsub__ = lambda self, o: self * -1 + o
    __truediv__ = lambda self, o: self * (1 / Fr(o))
    __eq__ = lambda self, o: not (self - o).c
    __hash__ = None

    def degree(self, i):
        return max((k[i] for k in self.c), default=0)

    def at(self, *values):
        """Substitute a number or a polynomial for every variable."""
        powers, out = [[1] for _ in values], 0
        for k, v in sorted(self.c.items()):
            t = v
            for i, e in enumerate(k):
                while len(powers[i]) <= e:
                    powers[i].append(powers[i][-1] * values[i])
                t = powers[i][e] * t
            out = t + out
        return out

    def nonnegative_coefficients(self):
        return all(v >= 0 for v in self.c.values())

    def collect(self, i):
        """Coefficients of 1, x_i, x_i^2, ... as polynomials in the other variables."""
        out = [{} for _ in range(self.degree(i) + 1)]
        for k, v in self.c.items():
            out[k[i]][k[:i] + (0,) + k[i + 1:]] = v
        return [Poly(c, self.n) for c in out]


def variables(*names):
    return [Poly({tuple(int(i == j) for j in range(len(names))): 1}, len(names)) for i in range(len(names))]


def bernstein(f, box):
    """All Bernstein coefficients of f on a box [(lo, hi), ...], each variable at its own degree."""
    x = variables(*box)
    g = f.at(*[Fr(lo) + (Fr(hi) - Fr(lo)) * t for (lo, hi), t in zip(box, x)])
    g = g if isinstance(g, Poly) else Poly({(0,) * len(box): g}, len(box))
    shape = [g.degree(i) for i in range(len(box))]
    table = dict(g.c)
    for axis, n in enumerate(shape):
        new = {}
        for k, v in table.items():
            for i in range(k[axis], n + 1):
                e = k[:axis] + (i,) + k[axis + 1:]
                new[e] = new.get(e, 0) + v * Fr(comb(i, k[axis]), comb(n, k[axis]))
        table = new
    size = 1
    for n in shape:
        size *= n + 1
    return list(table.values()) + [Fr(0)] * (size - len(table))


def least(f, box):
    return min(bernstein(f, box))


def nonnegative(f, box, strict=False, limit=4000):
    """Number of boxes after which f >= 0 (> 0 if strict) is proven on the whole box; Invalid if it is not."""
    todo, done = [tuple((Fr(a), Fr(b)) for a, b in box)], 0
    while todo:
        b = todo.pop()
        m = least(f, b)
        if m > 0 or (m == 0 and not strict):
            done += 1
            continue
        corner = f.at(*[lo for lo, _ in b])
        need((corner if isinstance(corner, Fr) else Fr(0)) >= 0, "a polynomial is negative at %s" % [str(lo) for lo, _ in b])
        need(done + len(todo) < limit, "no sign certificate with %d boxes" % limit)
        i = max(range(len(b)), key=lambda j: (b[j][1] - b[j][0]) / (Fr(box[j][1]) - Fr(box[j][0])))
        mid = (b[i][0] + b[i][1]) / 2
        todo += [b[:i] + ((b[i][0], mid),) + b[i + 1:], b[:i] + ((mid, b[i][1]),) + b[i + 1:]]
    return done
