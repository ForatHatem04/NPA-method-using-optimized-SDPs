#!/usr/bin/env python3
"""Exact check of an inequality behind two statements about every Bell inequality at once. Standard library only.

    python proofs/verify_floor.py

Alice: any number of two-outcome projective measurements, perfect detector. Bob: efficiency eta. docs/detector_limits.md proves:

(W) Weak entanglement. State |00> + t|11>, any finite number of fixed projections A_x for Alice, any finite number of
    settings of Bob whose first outcome is the ray (t z_y, 1) with fixed z_y (the regime in which the tree inequalities
    reach 3/7). For eta < 2/5 all statistics, no-click events included, are local once t is small enough.
(S) Strong entanglement. If Alice's reduced Bloch vector has length r <= 1 - 1/sqrt(2), that is t >= 0.74 for |00> + t|11>,
    the statistics are local for eta <= 3/7, for any number of settings and any measurements of Bob.

(W) uses a hidden direction on the sphere with the density h(u)/(5/2), h(u) = (9 + 4u + 3u^2)/4, where u is the component
along the anchor state, and needs for every r = |z| >= 0, with s = 2r sqrt(1-u^2) cos(phi) + (1-r^2) u,

    average over the sphere of min( h(u), 4 max(s, 0) )  >=  1 .                                                       (*)

Put tau = 1/(1+r^2). The average of h over the hemisphere s > 0 is 1 + tau/2, and s = (1+r^2) v with v uniform on [-1,1], so
(*) is F(tau) = integral over y in [0,1] of E_psi max(0, h(u) - 4y) <= 1, u = (2 tau - 1) tau y + 2 sqrt(tau(1-tau)) sqrt(1-tau^2 y^2) cos psi.
Here h - 4y >= 0 up to y = 23/48, and after that max(0, X) <= (X + theta)^2/(4 theta) for any theta > 0. The averages over psi are
polynomials in tau and y, so F is bounded by polynomials in tau, one per interval. tau > 160/161 is done by hand there.
"""
import sys
from fractions import Fraction as Fr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from polynomials import Invalid, least, need, variables  # noqa: E402

T, y = variables("tau", "y")
m, q2 = (2 * T - 1) * T * y, 4 * T * (1 - T) * (1 - T * T * y * y)            # u = m + sqrt(q2) cos psi


def averages():
    """E X and E X^2 for X = h(u) - 4y = al + be cos + ga cos^2; E cos^2 = 1/2, E cos^4 = 3/8."""
    al, be2, ga = (9 + 4 * m + 3 * m * m) / 4 - 4 * y, q2 * (2 + 3 * m) ** 2 / 4, 3 * q2 / 4
    return al + ga / 2, al * al + be2 / 2 + al * ga + Fr(3, 8) * ga * ga


def integral(f):
    """The antiderivative in y, as a function of the limits."""
    parts = f.collect(1)
    return lambda lo, hi: sum((g * ((hi ** (k + 1) - lo ** (k + 1)) / (k + 1)) for k, g in enumerate(parts)), 0 * T)


def density():
    u, = variables("u")
    h = (9 + 4 * u + 3 * u * u) / 4
    need(h - Fr(23, 12) == Fr(3, 4) * (u + Fr(2, 3)) ** 2, "least h")
    need(h - 4 * u == Fr(3, 4) * (1 - u) * (3 - u), "h >= 4u on [-1,1]")        # z = 0, and h <= 4 since h(1) = 4
    mean = lambda lo, hi: sum(c * (Fr(hi) ** (k[0] + 1) - Fr(lo) ** (k[0] + 1)) / (k[0] + 1) for k, c in h.c.items()) / 2
    need(mean(-1, 1) == Fr(5, 2) and mean(-1, 0) == 1, "the two averages of h")
    # hemisphere around n with n_u = 2 tau - 1: even part (9/4 + 1/4)/2, odd part n_u/4
    need(Fr(5, 4) + (2 * T - 1) / 4 == 1 + T / 2, "the average over a hemisphere")


def bounded(steps=40):
    E1, E2 = averages()
    i0, i1, i2 = integral(1 + 0 * T), integral(E1), integral(E2)
    start, cells = Fr(23, 48), []
    cuts = [start + (1 - start) * (1 - Fr(steps - k, steps) ** 2) for k in range(steps + 1)]       # finer towards y = 1
    todo, done, slack = [(Fr(k, 8), min(Fr(k + 1, 8), Fr(160, 161))) for k in range(8)], 0, 1
    while todo:
        lo, hi = todo.pop()
        mid, total = (lo + hi) / 2, i1(Fr(0), start)
        for p, r in zip(cuts, cuts[1:]):
            size = float(E2.at(mid, (p + r) / 2)) ** 0.5                        # any positive rational is allowed
            theta = Fr(max(1, round(size * 4096)), 4096)
            total = total + i2(p, r) / (4 * theta) + i1(p, r) / 2 + i0(p, r) * theta / 4
        gap = least(1 - total, [(lo, hi), (0, 1)])
        if gap >= 0:
            done, slack = done + 1, min(slack, gap)
        else:
            need(hi - lo > Fr(1, 4096), "no certificate near tau = %s" % float(lo))
            todo += [(lo, mid), (mid, hi)]
    return done, slack


def near_one():
    """r^2 <= 1/160: the average is 1 + r^2 minus that of max(0, 4s - h), which is at most (8/3) r^2 e* with e* = 512 r^2/9."""
    r2 = Fr(1, 160)
    need(1 / (1 + r2) == Fr(160, 161), "the range")
    need(8 * Fr(1, 12) + 4 * r2 < Fr(9, 4) and r2 < Fr(1, 144), "nothing below the equator")
    need(Fr(8, 3) * Fr(512, 9) * r2 <= 1, "near the pole")


def strong():
    """I(r) <= 2 - 2r^2/3, so (1-r)/(I-r) >= 3/7 if 1 - 4r + 2r^2 >= 0, that is r <= 1 - 1/sqrt(2)."""
    r, = variables("r")
    need(7 * (1 - r) - 3 * (2 - Fr(2, 3) * r * r - r) == 1 - 4 * r + 2 * r * r, "the condition")
    need(1 + (1 - r * r) + r * r / 3 == 2 - Fr(2, 3) * r * r, "I(r)")           # atanh r <= r + r^3/(3(1-r^2))
    need(2 * (1 - r) ** 2 - 1 == 1 - 4 * r + 2 * r * r, "the root")


def main():
    density(), near_one()
    cells, slack = bounded()
    print("PASS (W): F(tau) <= 1 on %d intervals (least slack %.4f) and for r^2 <= 1/160: local for every eta < 2/5 in the weak limit" % (cells, slack))
    strong()
    print("PASS (S): local at eta = 3/7 for every state with r <= 1 - 1/sqrt(2)")


if __name__ == "__main__":
    try:
        main()
    except Invalid as e:
        sys.exit("FAILED: %s" % e)
