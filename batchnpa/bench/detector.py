r"""Bell tests with a perfect detector for Alice and one of efficiency eta for Bob: searches, and the data of two proofs.

    python -m batchnpa.bench.detector trees --dim 2 --leaves 7 --out F.json     # best value of every tree inequality
    python -m batchnpa.bench.detector limit --alice 5 --bob 8 --out F.json       # every Bell inequality, weak entanglement
    python -m batchnpa.bench.detector finite --alice 4 --bob 4 --t 0.1 --out F.json    # every Bell inequality, |00> + t|11>
    python -m batchnpa.bench.detector fixed --proof proofs/fixed_settings.json
    python -m batchnpa.bench.detector columns --proof proofs/columns.json

A value is always 1/eta: the limit for two qubits is 7/3, that is eta = 3/7. Everything printed by the first three is
floating point and a lower bound; docs/detector_limits.md says what is proven and by which checker.

trees.  Bob's conditional states are t^2 w w* with w = (z, 1), z in C^(d-1); the value is N minus the discrimination errors at the
        inner nodes. L-BFGS with the exact gradient (the optimal tests stay fixed to first order).
limit.  For t -> 0 a Bell inequality becomes a choice of numbers lam_y, c_xy, d_xy >= 0 with
        sum_y max(0, lam_y - sum_x (c_xy s_x + d_xy (1 - s_x))) <= 1 for every answer string s of Alice, and the value is
        sum_y [lam_y - sum_x (c_xy <w_y|A_x|w_y> + d_xy <w_y|1-A_x|w_y>)]. Alternate the linear program with the best rays.
finite. All statistics including the no-click event at a given t. For a string s of Alice, Bob's settings are independent, so 2^m (1 + 2n)
        variables are enough instead of 2^m 3^n.
"""
from __future__ import annotations

import argparse
import json
import time
from fractions import Fraction as Fr
from itertools import product
from pathlib import Path

import numpy as np

LIMIT = 7 / 3


# ---- trees -------------------------------------------------------------------------------------------------------------

def shapes(n):
    if n == 1:
        return ["x"]
    return [(a, b) for k in range(1, n // 2 + 1) for i, a in enumerate(shapes(k)) for j, b in enumerate(shapes(n - k))
            if 2 * k < n or i <= j]


def nodes(t, first=0):
    if t == "x":
        return [], 1
    a, n = nodes(t[0], first)
    b, m = nodes(t[1], first + n)
    return a + b + [(list(range(first, first + n)), list(range(first + n, first + n + m)))], n + m


def name(t):
    return "x" if t == "x" else "(" + name(t[0]) + name(t[1]) + ")"


def tree_value(W, inner):
    """(value, gradient) of a tree at the columns W (N, d); last entries one."""
    H, cost, g = np.einsum("na,nb->nab", W, W.conj()), 0.0, np.zeros_like(W)
    for a, b in inner:
        L, R = H[a].sum(0), H[b].sum(0)
        w, v = np.linalg.eigh(L - R)
        T = (v * (w > 0)) @ v.conj().T                                       # accepts the left group
        F = np.eye(len(T)) - T
        cost += np.trace(F @ L + T @ R).real
        g[a] += 2 * W[a] @ F.T
        g[b] += 2 * W[b] @ T.T
    return len(W) - cost, -g


def best_tree(t, d, starts, rng, bound=200.0, cplx=False):
    from scipy.optimize import minimize
    inner, n = nodes(t)
    k = d - 1

    def f(x):
        z = x[:n * k].reshape(n, k) + (1j * x[n * k:].reshape(n, k) if cplx else 0)
        v, g = tree_value(np.concatenate([z, np.ones((n, 1))], 1), inner)
        g = g[:, :k]
        return -v, -np.concatenate([g.real.ravel(), g.imag.ravel()] if cplx else [g.ravel()])
    best, where = -np.inf, None
    for s in range(starts):
        size = 10 ** rng.uniform(-1.5, 1.7, (n, 1)) if s % 2 else rng.choice([0.3, 1, 3])
        x = np.concatenate([(rng.normal(size=(n, k)) * size).ravel() for _ in range(1 + cplx)])
        r = minimize(f, x, jac=True, method="L-BFGS-B", bounds=[(-bound, bound)] * x.size,
                     options=dict(maxiter=1100, maxcor=18, ftol=1e-15, gtol=1e-10))
        if -r.fun > best:
            best, where = -r.fun, r.x
    return best, where


def trees(d, n, starts, seed, cplx):
    rng, rows = np.random.default_rng(seed), []
    for t in shapes(n):
        v, _ = best_tree(t, d, starts, rng, cplx=cplx)
        rows.append({"shape": name(t), "value": float(v)})
    return {"dimension": d, "settings": n, "starts_per_shape": starts, "complex": cplx, "best": max(r["value"] for r in rows), "rows": rows}


# ---- every Bell inequality, t -> 0 --------------------------------------------------------------------------------------

def _limit_program(m, n):
    import scipy.sparse as sp
    S = np.array(list(product((0, 1), repeat=m)), float)
    K, nv = len(S), n * (1 + 2 * m)
    row = sp.csr_array(np.concatenate([np.ones((K, 1)), -S, S - 1], 1))
    G = sp.block_array([[sp.kron(sp.eye(n), row), -sp.eye(n * K)], [None, sp.kron(np.ones((1, n)), sp.eye(K))]]).tocsr()
    return G, np.r_[np.zeros(n * K), np.ones(K)], nv


def limit_inequality(program, hit, miss):
    """Best (value, lam, c, d) for hit[x,y] = <w_y|A_x|w_y> and miss[x,y] = <w_y|1-A_x|w_y>."""
    from scipy.optimize import linprog
    (G, b, nv), (m, n) = program, hit.shape
    cost = np.zeros(G.shape[1])
    cost[:nv] = -np.concatenate([np.ones((n, 1)), -hit.T, -miss.T], 1).ravel()
    r = linprog(cost, A_ub=G, b_ub=b, method="highs")
    if r.status:
        return None
    x = r.x[:nv].reshape(n, -1)
    return -r.fun, x[:, 0], x[:, 1:m + 1].T, x[:, m + 1:].T


def _limit_climb(program, m, n, rng, cplx, bound=300.0):
    """One start of the alternation: (value, columns z, tests A), value None if a linear program failed."""
    z = rng.normal(size=n) * 10 ** rng.uniform(-1, 1.3, n) + (1j * rng.normal(size=n) if cplx else 0)
    th, ph = np.pi * rng.random(m), 2 * np.pi * rng.random(m) * cplx
    v = np.stack([np.cos(th), np.sin(th) * np.exp(1j * ph)], 1)
    A, last, kept = np.einsum("xa,xb->xab", v, v.conj()), 0.0, None
    for _ in range(60):
        W = np.stack([z, np.ones(n)], 1)
        H = np.einsum("ya,yb->yab", W, W.conj())
        hit = np.maximum(np.einsum("xab,yba->xy", A, H).real, 0)
        r = limit_inequality(program, hit, np.maximum(np.trace(H, axis1=1, axis2=2).real - hit, 0))
        if r is None:
            return None, z, A
        if r[0] < last + 1e-9:
            break
        (last, _, c, d), kept = r, (z, A)
        for _ in range(8):                                                   # best columns, then best tests, for this inequality
            Q = np.einsum("xy,xab->yab", c, A) + np.einsum("xy,xab->yab", d, np.eye(2) - A)
            q = Q[:, 0, 0].real
            z = np.where(q > 1e-9, -Q[:, 0, 1] / np.maximum(q, 1e-9), z)
            z = z * np.minimum(1, bound / np.maximum(abs(z), 1e-300))
            W = np.stack([z, np.ones(n)], 1)
            w, u = np.linalg.eigh(np.einsum("xy,ya,yb->xab", d - c, W, W.conj()))
            A = np.einsum("xak,xk,xbk->xab", u, w > 1e-12, u.conj())
    return float(last), *(kept or (z, A))


def limit(m, n, starts, seed, cplx, seconds=50.0):
    rng, program, values, failed, t0 = np.random.default_rng(seed), _limit_program(m, n), [], 0, time.time()
    while len(values) < starts and time.time() - t0 < seconds:
        v = _limit_climb(program, m, n, rng, cplx)[0]
        failed += v is None
        values.append(v or 0.0)
    v = np.array(values)
    return {"alice": m + 1, "bob": n, "complex": cplx, "seed": seed, "starts": len(v), "failed_programs": failed, "best": float(v.max()),
            "best_minus_7_3": float(v.max() - LIMIT), "starts_within_1e-3": int((v > LIMIT - 1e-3).sum()), "starts_above": int((v > LIMIT + 1e-7).sum())}


# ---- every Bell inequality at a given t ---------------------------------------------------------------------------------

def _finite_program(m, n):
    import scipy.sparse as sp
    S = np.array(list(product((0, 1), repeat=m)), float)
    K = len(S)
    one = np.concatenate([np.ones((K, 1)), S], 1)                           # K x (m+1)
    sign = sp.csr_array(one)
    # variables: affine A(s) (m+1), B_yb(s) (2n(m+1)), then u_sy >= max(0, B_y0(s), B_y1(s))
    top = [sp.hstack([sp.csr_array((n * K, m + 1)), sp.kron(sp.eye(n), sp.kron(np.eye(2)[b:b + 1], sign)), -sp.eye(n * K)]) for b in (0, 1)]
    last = sp.hstack([-sign, sp.csr_array((K, 2 * n * (m + 1))), sp.kron(np.ones((1, n)), sp.eye(K))])
    return sp.vstack([*top, last]).tocsr(), m + 1, 2 * n * (m + 1), n * K


def finite_inequality(program, alone, joint):
    """Largest 1/eta over all inequalities: alone[x], joint[y, b, x], x = 0 for the constant."""
    from scipy.optimize import linprog
    G, k, j, u = program
    r = linprog(np.r_[np.zeros(k), -joint.ravel(), np.zeros(u)], A_ub=G, b_ub=np.zeros(G.shape[0]), A_eq=np.r_[alone, np.zeros(j + u)][None],
                b_eq=[1.0], bounds=[(None, None)] * (k + j) + [(0, None)] * u, method="highs")
    return None if r.status else (-r.fun, r.x[:k], r.x[k:k + j].reshape(joint.shape))


def finite(m, n, t, starts, seed, cplx, seconds=50.0):
    rng, program, values, failed, t0 = np.random.default_rng(seed), _finite_program(m, n), [], 0, time.time()
    psi = np.diag([1, t]) / (1 + t * t) ** 0.5
    rho, eye = psi @ psi, np.eye(2)

    small = _limit_program(m - 1, n)

    def ray(v):
        v = v / np.linalg.norm(v, axis=1)[:, None]
        return np.einsum("ka,kb->kab", v, v.conj())
    lift = lambda P: np.concatenate([eye[None], P])
    while len(values) < starts and time.time() - t0 < seconds:
        _, z, tests = _limit_climb(small, m - 1, n, rng, cplx, rng.choice([1.5, 4, 300]))     # start from a solution for t -> 0
        if len(values) % 2:
            z = z * 10 ** rng.normal(0, 0.3, n)
        A, B, last = np.concatenate([np.diag([0, 1])[None], tests]), ray(np.stack([t * np.conj(z), np.ones(n)], 1)), 0.0
        for _ in range(60):
            G = psi @ np.stack([B, eye - B], 1).transpose(0, 1, 3, 2) @ psi  # Alice's conditional states, B transposed
            joint, alone = np.einsum("xab,yoba->yox", lift(A), G).real, np.einsum("xab,ba->x", lift(A), rho).real
            r = finite_inequality(program, alone, joint)
            if r is None:
                failed += 1
                break
            if r[0] < last + 1e-9:
                break
            last, a, b = r
            for _ in range(6):                                              # best rays for J - value * (Alice's margin)
                def top(M):
                    w, v = np.linalg.eigh(M)
                    return np.einsum("kai,ki,kbi->kab", v, w > 0, v.conj())
                G = psi @ np.stack([B, eye - B], 1).transpose(0, 1, 3, 2) @ psi
                A = top(np.einsum("yox,yoab->xab", b[:, :, 1:], G) - last * a[1:, None, None] * rho)
                E = psi @ lift(A) @ psi
                B = top(np.einsum("yx,xab->yab", b[:, 0] - b[:, 1], E)).transpose(0, 2, 1)
        values.append(float(last))
    v = np.array(values)
    return {"alice": m, "bob": n, "t": t, "complex": cplx, "seed": seed, "starts": len(v), "failed_programs": failed, "best": float(v.max()),
            "best_minus_7_3": float(v.max() - LIMIT), "starts_above": int((v > LIMIT + 1e-7).sum())}


# ---- fixed settings: an exact local model and an exact inequality ---------------------------------------------------------

#: margins in row and column 0, no term P(A_1)/eta; integer rays, t = 1/10. I3322, I4322^2 and I4422^3.
FIXED = {
    "3x3": ([[0, -1, 0, -1], [0, 1, 1, 1], [0, 1, -1, 0], [0, -1, -1, 1]],
            [(8488, 1000000), (1000000, -767176), (1000000, 374044)], [(-63940, 1000000), (10805, 1000000), (254159, 1000000)]),
    "4x3": ([[0, 0, -1, -2], [0, 1, 1, 1], [0, -1, 1, 0], [0, 0, -1, 1], [0, -1, 0, 1]],
            [(0, 1), (10000, -5530), (1, 1), (10000, 5530)], [(0, 1), (-1243, 10000), (1243, 10000)]),
    "4x4": ([[0, -2, -1, 0, -1], [0, 1, 1, 1, 1], [0, 1, 1, -1, -1], [0, 0, 0, -1, 1], [0, 1, -1, 0, 0]],
            [(0, 1), (1, -1), (-5352, 10000), (5352, 10000)], [(-655, 100000), (-12524, 100000), (12524, 100000), (655, 100000)])}


def probabilities(t, A, B):
    """(P(A_x), P(B_y), P(A_x B_y)) as Fractions for the state |00> + t|11>."""
    n = lambda v: v[0] * v[0] + v[1] * v[1]
    alone = lambda v: Fr(v[0] ** 2 + t * t * v[1] ** 2) / ((1 + t * t) * n(v))
    return [alone(a) for a in A], [alone(b) for b in B], [[Fr((a[0] * b[0] + t * a[1] * b[1]) ** 2) / ((1 + t * t) * n(a) * n(b)) for b in B] for a in A]


def _exact_weights(D, target, support):
    """Nonnegative Fractions w with D w = target on the support of a vertex, or None."""
    M = [[Fr(int(D[i, j])) for j in support] + [target[i]] for i in range(len(D))]
    r, lead = 0, []
    for c in range(len(support)):
        i = next((i for i in range(r, len(M)) if M[i][c]), None)
        if i is None:
            return None
        M[r], M[i] = M[i], M[r]
        M[r] = [x / M[r][c] for x in M[r]]
        for k in range(len(M)):
            if k != r and M[k][c]:
                f = M[k][c]
                M[k] = [x - f * y for x, y in zip(M[k], M[r])]
        lead.append(c)
        r += 1
    w = [M[i][-1] for i in range(r)]
    return w if min(w) >= 0 and all(not row[-1] for row in M[r:]) else None


def fixed_point(c, A, B, t=Fr(1, 10)):
    """The efficiency up to which these measurements are local, with an exact local model at that point."""
    from scipy.optimize import linprog
    a, b, ab = probabilities(t, A, B)
    m, n = len(A), len(B)
    gain = sum(c[0][y + 1] * b[y] for y in range(n)) + sum(c[x + 1][y + 1] * ab[x][y] for x in range(m) for y in range(n))
    eta = a[0] / gain
    target = []
    for x in range(m + 1):
        alone = a[x - 1] if x else Fr(1)
        target.append(alone)
        for y in range(n):
            first = ab[x - 1][y] if x else b[y]
            target += [eta * first, eta * (alone - first)]
    points = [(s, r) for s in product((0, 1), repeat=m) for r in product((0, 1, 2), repeat=n)
              if -s[0] + sum(c[0][y + 1] + sum(c[x + 1][y + 1] for x in range(m) if s[x]) for y in range(n) if r[y] == 0) == 0]
    # eta * (score) = -P(A_1) + eta * gain: the local bound of -a_1 + sum is 0, and the model lives on that face
    D = np.array([np.outer((1,) + s, [1] + [int(r[y] == k) for y in range(n) for k in (0, 1)]).ravel() for s, r in points]).T
    goal = np.array([float(x) for x in target])
    for seed in range(30):
        cost = np.random.default_rng(seed).random(len(points))
        r = linprog(cost, A_eq=D, b_eq=goal, bounds=(0, None), method="highs-ds", options=dict(primal_feasibility_tolerance=1e-10))
        if r.status:
            continue
        support = [int(j) for j in np.flatnonzero(r.x > 1e-11)]
        w = _exact_weights(D, target, support)
        if w:
            return eta, [(points[j], x) for j, x in zip(support, w) if x]
    raise ArithmeticError("no exact local model found")


def fixed():
    out = {"t": "1/10", "records": []}
    for k, (c, A, B) in FIXED.items():
        eta, model = fixed_point(c, A, B)
        out["records"].append({"name": k, "table": c, "A": A, "B": B, "eta": str(eta),
                               "model": [["".join(map(str, s)), "".join(map(str, r)), str(w)] for (s, r), w in model]})
        print("%s: local up to eta = %.12f, %d deterministic points" % (k, float(eta), len(model)))
    return out


# ---- higher dimension: exact lower bounds on 1/eta ------------------------------------------------------------------------

#: (dimension, settings, shape)
CHAIN = lambda n: "x" if n == 1 else "(x" + CHAIN(n - 1) + ")"
COLUMNS = [(3, 5, CHAIN(5)), (3, 6, "((x(xx))(x(xx)))"), (4, 6, CHAIN(6)), (4, 7, CHAIN(7)), (5, 8, CHAIN(8))]


def parse(s):
    """The shape written by name()."""
    def go(i):
        if s[i] == "x":
            return "x", i + 1
        a, i = go(i + 1)
        b, i = go(i)
        return (a, b), i + 1
    return go(0)[0]


def columns(starts, seed=7):
    out = []
    for d, n, shape in COLUMNS:
        t, scale = parse(shape), 10 ** 7
        inner, _ = nodes(t)
        value, x = best_tree(t, d, starts, np.random.default_rng(seed + 100 * d + n), bound=2000.0)
        W = np.concatenate([x.reshape(n, d - 1), np.ones((n, 1))], 1)
        whole, tests = np.rint(W * scale).astype(object), []
        R = whole.astype(float) / scale
        for a, b in inner:
            w, v = np.linalg.eigh(R[a].T @ R[a] - R[b].T @ R[b])
            tests.append([[int(round(q * 10 ** 9)) for q in v[:, k]] for k in np.flatnonzero(w > 0)])
        out.append({"dimension": d, "settings": n, "shape": shape, "denominator": scale, "columns": [[int(q) for q in r] for r in whole],
                    "tests": tests, "above": "%.7f" % (np.floor((value - 1e-7) * 1e7) / 1e7)})
        print("d = %d, N = %d, %s: 1/eta > %s" % (d, n, shape, out[-1]["above"]), flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("trees", "limit", "finite", "fixed", "columns"))
    p.add_argument("--dim", type=int, default=2)
    p.add_argument("--leaves", type=int, default=6)
    p.add_argument("--alice", type=int, default=4, help="two-outcome tests of Alice; `limit` adds the anchor")
    p.add_argument("--bob", type=int, default=4)
    p.add_argument("--t", type=float, default=0.1)
    p.add_argument("--starts", type=int, default=60)
    p.add_argument("--seconds", type=float, default=50.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--complex", action="store_true")
    p.add_argument("--proof", type=Path)
    p.add_argument("--out", type=Path, help="add one line of JSON to this file")
    a = p.parse_args(argv)
    if a.what in ("fixed", "columns"):
        doc = fixed() if a.what == "fixed" else columns(a.starts)
        if a.proof:
            a.proof.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
        return doc
    r = {"trees": lambda: trees(a.dim, a.leaves, a.starts, a.seed, a.complex),
         "limit": lambda: limit(a.alice, a.bob, a.starts, a.seed, a.complex, a.seconds),
         "finite": lambda: finite(a.alice, a.bob, a.t, a.starts, a.seed, a.complex, a.seconds)}[a.what]()
    r = {"what": a.what, **r}
    print(json.dumps({k: v for k, v in r.items() if k != "rows"}), flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("a") as f:
            f.write(json.dumps(r) + "\n")
    return r


if __name__ == "__main__":
    main()
