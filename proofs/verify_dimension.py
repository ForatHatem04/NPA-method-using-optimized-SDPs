#!/usr/bin/env python3
"""Exact check of statements "this Bell inequality needs more than qubits". Standard library only.

    python proofs/verify_dimension.py proofs/cg12.json.gz proofs/qubit_census.json.gz ...

Scenario: two parties, three inputs each, two outcomes. P_0, P_1, P_2 are Alice's effects of the first
outcome, P_3, P_4, P_5 Bob's. A record holds an objective c = (constant, 6 singles, 9 pairs) as integers over
a common denominator. Q is its quantum supremum, Q2 its maximum over qubit pairs, L and R the maximum and the
range over the 64 deterministic points. Everything below is decided with integers and fractions.

1. Upper bounds on Q2. A score is affine in every single effect, so projectors suffice, and on a qubit a
   projector is 0, 1 or of rank one. So Q2 is at most the largest of 13 bounds:
   (a) for each of the six inputs and each constant b in {0, 1}: P_x = b. The remaining objective on 2 + 3 inputs
       is bounded for all dimensions, with projector words (P^2 = P, parties commute).
   (b) all six of rank one. Then S_i = 2 P_i - 1 = a_i . sigma with a real unit vector a_i, so S_i^2 = 1 and
       S_i S_j + S_j S_i = 2 g_ij for two inputs of one party, with the number g_ij = a_i . a_j in [-1, 1].
   In both cases an integer matrix G gives D = sum_k |sum_i G_ik w_i|^2 / 4^bits >= 0 over words w_i, and
   c <= c + D. Expanded in monomials of norm at most 1, c + D is at most its constant plus the absolute values of all
   other coefficients. Any G gives a valid bound.
2. Lower bounds. Integer matrices M with M^2 <= 4^b (largest absolute row sum) are contractions M / 2^b, so
   (1 + M / 2^b) / 2 is an effect; the state is an integer matrix of amplitudes.
3. Decisions with delta = 1/10000:  YES if lower - Q2upper > delta R;  NO if upper - Q2lower <= delta R.
4. Ties, "Q2 = L exactly". Around a deterministic point b write P_i = b_i + (1 - 2 b_i) D_i and p_i = <D_i>. If
   c - L + rho sum D_i <= kappa sum p_i with kappa <= rho for every qubit strategy, then Q2 = L. The bound is again
   c + D, but every error is paid in units of p_i, which vanish at the point itself:
   - D_x = 1: not near the point; the plain bound must be <= 0.
   - D_x = 0: the constant must cancel exactly; a word from D_i to D_j has |<w>| <= sqrt(p_i p_j) <= (p_i + p_j)/2.
   - all of rank one: with U_i = 1 - 2 D_i = -S_i, a monomial of l letters is, up to the sign (-1)^|S letters|, an
     average of products V of l of the U_i, and 1 - Re<V> = |V psi - psi|^2 / 2 <= 2 l sum n_i p_i. The signed
     coefficients must add up to zero exactly; only negative ones cost something.
   Then c - L <= -(rho - kappa) sum p_i for all qubit strategies. Changing each of the 15 coefficients by at most r moves
   the left side, relative to the point, by at most r C sum p_i, with C = 4 (a product of bits changes with probability at
   most p_i + p_j) or 5/2 if b = 0 (at most sqrt(p_i p_j)). So the tie survives for r <= (rho - kappa) / C, and the gap of
   a fixed strategy above L + delta R for r < (value - L - delta R) / (15 (1 + delta)). The smaller one is reported.
"""
import gzip
import json
import sys
from collections import Counter
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import product

DELTA = Fr(1, 10000)
PAIRS = [(i, j) for i in range(3) for j in range(3, 6)]


class Invalid(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Invalid(why)


def is_int(x):
    return type(x) is int


def objective(v):
    """{(): constant, (i,): ..., (i, j): ...} and the denominator."""
    need(len(v) == 17 and all(map(is_int, v)) and v[16] > 0, "objective: 16 integers and a positive denominator")
    return dict(zip([()] + [(i,) for i in range(6)] + PAIRS, v)), v[16]


def deterministic(c):
    return {s: sum(x for t, x in c.items() if all(s[i] for i in t)) for s in product((0, 1), repeat=6)}


def square(G, size, what):
    need(isinstance(G, list) and len(G) == size and all(len(r) == size and all(map(is_int, r)) for r in G), what + ": integer matrix")


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def word_list(rows, letters):
    w = [tuple(int(x) for x in r) for r in rows]
    need(len(set(w)) == len(w) and all(i in letters for r in w for i in r), "rows: distinct words in the allowed letters")
    return w


# ---------------------------------------------------------------- projector words
@lru_cache(None)
def projector_word(w):
    """Normal form under P^2 = P and commuting parties; a word and its adjoint have the same real part."""
    a, b = [], []
    for i in w:
        p = a if i < 3 else b
        if not p or p[-1] != i:
            p.append(i)
    return min(tuple(a + b), tuple(a[::-1] + b[::-1]))


def add_square(total, words, G, scale, reduce):
    """total += scale * sum_k |sum_i G_ik w_i|^2, monomial by monomial."""
    for i, u in enumerate(words):
        for j in range(i, len(words)):
            s = scale * dot(G[i], G[j])
            if s:
                for w in ((u[::-1] + words[j],) if i == j else (u[::-1] + words[j], words[j][::-1] + u)):
                    reduce(total, w, s)


def _projectors(total, w, s):
    k = projector_word(w)
    total[k] = total.get(k, 0) + s


def expand_projectors(c, h, words, G, bits):
    square(G, len(words), "factor")
    total = {t: x << 2 * bits for t, x in c.items()}
    add_square(total, words, G, h, _projectors)
    return total


def absolute(total, den):
    return Fr(total.get((), 0) + sum(abs(x) for t, x in total.items() if t != ()), den)


def restrict(c, x, b):
    """c with P_x = b."""
    out = {}
    for t, v in c.items():
        if x in t:
            if not b:
                continue
            t = tuple(i for i in t if i != x)
        out[t] = out.get(t, 0) + v
    return out


def branch_names(x):
    """The five remaining inputs renamed: the party of x keeps two inputs and becomes 0, 1; the other 3, 4, 5."""
    mine = [i for i in range(6) if i // 3 == x // 3 and i != x]
    return dict(zip(mine + [i for i in range(6) if i // 3 != x // 3], (0, 1, 3, 4, 5)))


def renamed(c, x):
    r = branch_names(x)
    return {tuple(sorted(r[i] for i in t)): v for t, v in c.items()}


# ---------------------------------------------------------------- rank-one qubit reflections
@lru_cache(None)
def times(i, J):
    """S_i S_J for increasing J of one party, as {(pairs, letters): integer}: S_i is moved to its place."""
    if not J or i < J[0]:
        return {((), (i,) + J): 1}
    if i == J[0]:
        return {((), J[1:]): 1}
    out = {(((J[0], i),), J[1:]): 2}                        # S_i S_j = 2 g_ij - S_j S_i
    for (g, K), v in times(i, J[1:]).items():               # K starts after J[0], or is empty
        k = (g, (J[0],) + K)
        out[k] = out.get(k, 0) - v
    return out


@lru_cache(None)
def one_party(w):
    if not w:
        return {((), ()): 1}
    out = {}
    for (g, J), v in one_party(w[1:]).items():
        for (e, K), u in times(w[0], J).items():
            k = (tuple(sorted(g + e)), K)
            out[k] = out.get(k, 0) + u * v
    return {k: v for k, v in out.items() if v}


@lru_cache(None)
def reflection_word(w):
    """Product of reflections as {(pairs with g, letters): integer}, letters increasing within each party."""
    out = {}
    for (g, J), v in one_party(tuple(i for i in w if i < 3)).items():
        for (e, K), u in one_party(tuple(i for i in w if i > 2)).items():
            out[g + e, J + K] = out.get((g + e, J + K), 0) + u * v
    return tuple(out.items())


def _reflections(total, w, s):
    for k, v in reflection_word(w):
        total[k] = total.get(k, 0) + s * v


def expand_reflections(c, h, words, G, bits):
    """Coefficients of 4 (c + D) in the monomials g^alpha S_J, times h 4^bits."""
    square(G, len(words), "factor")
    total = {}
    for t, v in c.items():                                  # P_i = (1 + S_i) / 2
        v = (v << 2 * bits) * (4 >> len(t))
        for s in ((), t) if len(t) < 2 else ((), t[:1], t[1:], t):
            total[(), s] = total.get(((), s), 0) + v
        if not t:
            total[(), ()] -= v                              # the empty word was counted twice
    add_square(total, words, G, 4 * h, _reflections)
    return total


# ---------------------------------------------------------------- bounds on Q2, Q, and strategies
def rows_of(doc, kind, G, letters):
    key = kind + str(len(G))
    need(key in doc["rows"], "no row list " + key)
    return word_list(doc["rows"][key], letters)


def qubit_upper(doc, r, c, h, bits):
    need(len(r["fixed"]) == 12, "twelve constant branches")
    out = []
    for k, G in enumerate(r["fixed"]):
        w = rows_of(doc, "D", G, (0, 1, 3, 4, 5))
        t = expand_projectors(renamed(restrict(c, k // 2, k % 2), k // 2), h, w, G, bits)
        out.append(absolute(t, h << 2 * bits))
    w = rows_of(doc, "Q", r["q"], range(6))
    t = expand_reflections(c, h, w, r["q"], bits)
    one = ((), ())
    out.append(Fr(t.get(one, 0) + sum(abs(x) for k, x in t.items() if k != one), 4 * h << 2 * bits))
    return out


def complex_matrix(z, d, what):
    need(len(z) == 2, what + ": real and imaginary part")
    for m in z:
        square(m, d, what)
    return [[(a, b) for a, b in zip(x, y)] for x, y in zip(*z)]


def product_(X, Y):
    n = range(len(X))
    return [[(sum(X[i][k][0] * Y[k][j][0] - X[i][k][1] * Y[k][j][1] for k in n),
              sum(X[i][k][0] * Y[k][j][1] + X[i][k][1] * Y[k][j][0] for k in n)) for j in n] for i in n]


def real_inner(X, Y):
    return sum(a[0] * b[0] + a[1] * b[1] for x, y in zip(X, Y) for a, b in zip(x, y))


def score(c, h, single, pair, one):
    return Fr(c[()] * one + sum(c[(i,)] * single[i] for i in range(6)) + sum(c[t] * pair[t] for t in PAIRS), h * one)


def strategy(z, c, h, bits):
    """(value, dimension) of an integer strategy [state, M_0 .. M_5], or of a rational one with rank-one rays."""
    if isinstance(z, dict):                                  # state sum s_i |ii>, projectors on rays or complements
        s, rays, sign = z["state"], z["rays"], z["sign"]
        d = len(s)
        need(len(rays) == len(sign) == 6 and all(map(is_int, s)) and dot(s, s) > 0, "state and six rays")
        E = []
        for v, e in zip(rays, sign):
            need(len(v) == d and all(map(is_int, v)) and dot(v, v) > 0 and e in (1, -1), "ray")
            E.append([[Fr((i == j) * (1 + e), 2) - e * Fr(v[i] * v[j], dot(v, v)) for j in range(d)] for i in range(d)])
        n = range(d)
        single = [sum(s[i] ** 2 * e[i][i] for i in n) for e in E]
        pair = {(a, b): sum(s[i] * s[j] * E[a][i][j] * E[b][i][j] for i in n for j in n) for a, b in PAIRS}
        return score(c, h, single, pair, dot(s, s)), d
    need(len(z) == 7, "a state and six observables")
    d, B = len(z[0][0]), 1 << bits
    P, *M = [complex_matrix(m, d, "strategy") for m in z]
    norm = real_inner(P, P)
    need(norm > 0, "zero state")
    for m in M:
        need(all(m[i][j] == (m[j][i][0], -m[j][i][1]) for i in range(d) for j in range(i + 1)), "observable not Hermitian")
        need(all(sum(abs(a) + abs(b) for a, b in row) <= B * B for row in product_(m, m)), "observable above norm 1")
    act = [product_(m, P) for m in M[:3]] + [product_(P, [list(x) for x in zip(*m)]) for m in M[3:]]
    s = [real_inner(P, a) for a in act]                      # <S_i> norm B, <S_i S_j> norm B^2
    one = 4 * norm * B * B
    single = [2 * (norm * B * B + s[i] * B) for i in range(6)]
    pair = {(a, b): norm * B * B + (s[a] + s[b]) * B + real_inner(act[a], act[b]) for a, b in PAIRS}
    return score(c, h, single, pair, one), d


# ---------------------------------------------------------------- ties at a deterministic point
def tie(doc, z, c, h, bits):
    """(value at the point, rho, kappa) if the record proves Q2 = c(point); Invalid otherwise."""
    b, m = z["mask"], z["m"]
    need(len(b) == 6 and all(x in (0, 1) and is_int(x) for x in b) and is_int(m) and m > 0, "point and reserve")
    f = {}
    for t, v in c.items():                                    # P_i = b_i + (1 - 2 b_i) D_i
        parts = {(): v}
        for i in t:
            parts = {k + e: x * y for k, x in parts.items() for e, y in (((), b[i]), ((i,), 1 - 2 * b[i])) if y}
        for k, x in parts.items():
            f[k] = f.get(k, 0) + x
    value = f.pop((), 0)
    f = {t: m * f.get(t, 0) + (h if len(t) == 1 else 0) for t in [(i,) for i in range(6)] + PAIRS}
    f[()] = 0                                                  # m h (c - L) + h sum D_i over the denominator m h
    H, kappa = m * h, Fr(0)
    need(len(z["fixed"]) == 12, "twelve constant branches")
    for k, G in enumerate(z["fixed"]):
        w = rows_of(doc, "D", G, (0, 1, 3, 4, 5))
        t = expand_projectors(renamed(restrict(f, k // 2, k % 2), k // 2), H, w, G, bits)
        if k % 2:
            need(absolute(t, H << 2 * bits) <= 0, "constant branch above the point")
            continue
        need(t.get((), 0) == 0, "constant does not cancel")
        cost = [0] * 6
        for v, x in t.items():
            if v and not (len(v) == 1 and x <= 0):
                cost[v[0]] += abs(x)
                cost[v[-1]] += abs(x)
        kappa = max(kappa, Fr(max(cost), 2 * H << 2 * bits))
    t = expand_reflections(f, H, rows_of(doc, "Q", z["q"], range(6)), z["q"], bits)
    need(sum(x * (-1) ** len(J) for (g, J), x in t.items()) == 0, "signed coefficients do not cancel")
    cost = [0] * 6
    for (g, J), x in t.items():
        if x * (-1) ** len(J) < 0:
            letters = J + tuple(i for e in g for i in e)
            for i in letters:
                cost[i] += 2 * len(letters) * abs(x)
    kappa = max(kappa, Fr(max(cost), 4 * H << 2 * bits))
    need(kappa <= Fr(1, m), "the errors use up the reserve")
    return Fr(value, h), Fr(1, m), kappa


def check(doc, r):
    """One record. Raises Invalid unless every claim it makes is proven."""
    bits, sbits = r.get("bits", 44), r.get("strategy_bits", 42)
    c, h = objective(r["cg"])
    v = deterministic(c)
    L, R = Fr(max(v.values()), h), Fr(max(v.values()) - min(v.values()), h)
    need(R > 0, "constant objective")
    branches = qubit_upper(doc, r, c, h, bits)
    U2 = max(branches)
    L2, d = strategy(r["small"], c, h, sbits) if r.get("small") else (L, 1)
    need(d <= 2, "the small strategy is not a qubit strategy")
    L2 = max(L2, L)
    big, dim = strategy(r["large"], c, h, sbits) if r.get("large") else (L2, d)
    U = None
    if r.get("global"):
        w = rows_of(doc, "P", r["global"], range(6))
        U = absolute(expand_projectors(c, h, w, r["global"], bits), h << 2 * bits)
    need(L2 <= U2 and (U is None or max(big, L2) <= U), "a lower bound above an upper bound")
    yes, no = big - U2 > DELTA * R, U is not None and U - L2 <= DELTA * R
    claim = "YES" if yes else "NO" if no else "?"
    need(claim == r["claim"], "claimed %s, proven %s" % (r["claim"], claim))
    three = yes and dim == 3 and U is not None and U - big <= DELTA * R
    need(bool(r.get("exact_three")) <= three, "dimension 3 is not proven to suffice")
    white = Fr(4 * c[()] + 2 * sum(c[(i,)] for i in range(6)) + sum(c[t] for t in PAIRS), 4 * h)
    out = {"id": r["id"], "white": white, "claim": claim, "three": three, "dimension": dim, "L": L, "R": R, "Q2": (L2, U2), "Q": (big, U),
           "constant_branch": max(branches[:12]) > branches[12], "tie": None}
    if r.get("tie"):
        at, rho, kappa = tie(doc, r["tie"], c, h, r["tie"].get("bits", bits))
        need(at == L, "the point of the tie is not a best deterministic point")
        out["tie"] = (rho, kappa)
        out["radius"] = min((rho - kappa) / (4 if any(r["tie"]["mask"]) else Fr(5, 2)), (big - L - DELTA * R) / (15 * (1 + DELTA)))
    out["gap_over_tie"] = out["tie"] is not None and big - L > DELTA * R
    out["qubit_beats_local"] = L2 > L
    return out


def load(path):
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt") as f:
        return json.load(f)


def verify(path, show=False):
    doc = load(path)
    out, seen = [], set()
    for r in doc["proofs"]:
        need(r["id"] not in seen, "duplicate id " + r["id"])
        seen.add(r["id"])
        try:
            out.append(check(doc, r))
        except Invalid as e:
            raise Invalid(r["id"] + ": " + str(e)) from None
        if show:
            x = out[-1]
            print("  %s: L = %s, R = %s, Q2 in [%.10f, %.10f]%s, Q in [%.10f, %s], dimension %d" % (
                x["id"], x["L"], x["R"], *map(float, x["Q2"]), ", Q2 = L exactly" if x["tie"] else "", x["Q"][0],
                "%.10f" % x["Q"][1] if x["Q"][1] is not None else "?", x["dimension"]))
            white = x["white"]                               # the score of two independent fair coins
            if white < x["L"] < x["Q"][0]:
                print("     the strategy beats L with up to %.3g %% of its outputs replaced by fair coins" % (
                    100 * float((x["Q"][0] - x["L"]) / (x["Q"][0] - white))))
            if x["tie"]:
                print("     also true if every coefficient changes by up to %.3g" % float(x["radius"] * (1 - Fr(1, 10 ** 6))))
    return out


def main(paths):
    for p in paths:
        out = verify(p, show=len(load(p)["proofs"]) < 6)
        yes = [x for x in out if x["claim"] == "YES"]
        fam = Counter((x["id"].rsplit("_", 1)[0], x["claim"]) for x in out)
        print("PASS %s: %d objectives" % (p, len(out)))
        print("  more than qubits needed for 1e-4 R (YES) %d, not needed (NO) %d, open %d" % (
            len(yes), sum(x["claim"] == "NO" for x in out), sum(x["claim"] == "?" for x in out)))
        print("  by family:", ", ".join("%s %s %d" % (*k, v) for k, v in sorted(fam.items())))
        print("  YES where dimension 3 suffices for 1e-4 R: %d" % sum(x["three"] for x in yes))
        print("  YES where qubits give exactly the classical value: %d; where a qubit strategy beats it: %d; neither proven: %d" % (
            sum(x["gap_over_tie"] for x in yes), sum(x["qubit_beats_local"] for x in yes),
            sum(not x["gap_over_tie"] and not x["qubit_beats_local"] for x in yes)))


if __name__ == "__main__":
    try:
        main(sys.argv[1:] or sys.exit(__doc__))
    except Invalid as e:
        sys.exit("FAILED: %s" % e)
