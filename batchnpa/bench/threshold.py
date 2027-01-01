r"""Theorem: two qubits violate I3322(eta) <= 0 if and only if eta > 3/7.

    python -m batchnpa.bench.threshold --proof proofs/i3322_efficiency.json

I3322 with one perfect detector (Alice) and one of efficiency eta (Bob), no-click counted as "-1", divided by eta:

    I3322(eta) = -P(A1)/eta - P(B2) - P(B3) + P(A1 B1) + P(A1 B2) + P(A1 B3) + P(A2 B2) + P(A3 B3)
                 - P(A2 B1) - P(A3 B1) - P(A3 B2)   <= 0    for local models and eta <= 1

(Vertesi, Pironio, Brunner, PRL 104, 060401 (2010), eqs. 1 and 2). That 43 % suffice for qubits was found
numerically by Brunner, Gisin, Scarani and Simon (2007); that qubits cannot do it at 0.428 was numerical evidence.

Below 3/7. eta enters only through -P(A1)/eta, so a proof at 3/7 covers every smaller eta. At 3/7 the
inequality times 3 has the coefficients 3 and 7. Each of the 13 cases of proofs/verify_dimension.py (one constant
measurement, or six of rank one) gets an exact sum of squares: 3 I3322(3/7) + sum Z_ij w_i^* w_j = 0 or a negative constant, with
Z = T H T^T, T integer, H rational and positive definite. T comes from the kernel of the numerical dual matrix, whose
echelon form consists of multiples of 1/6 (certify.sos).

Above 3/7. Write J = I3322(eta) + P(A1)/eta, which does not depend on eta. A violation at eta means J / P(A1) > 1/eta. The state |00> + r^2 |11> with the rays
a1 = (0, 1), a2 = (-1, 1), a3 = (1, r), b1 = (r^2/3, 1), b2 = (-r^2/3, 1), b3 = (r, 1) gives

    7/3 - J / P(A1) = (25/9 r^2 + 4/27 r^4 + 7/27 r^6) / ((1 + r^2)(1 + r^4/9))  <=  25/9 r^2 ,

so every eta > 3/7 is violated for small r. The leading order is a small optimization: with B1, B2 outcomes of amplitude x t, y t
next to t = r^2, A3 near (1, 0) and A2 on (-sqrt(p), sqrt(q)), p + q = 1, three terms P(A1 B_y) give 3 t^2 and the terms with A2 and A3
cost at least t^2 min_p (q/(1+p) + p/(1+q)) = 2/3 t^2, at p = q = 1/2; hence 1/eta* = 3 - 2/3.

The checker is proofs/verify_threshold.py.
"""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from math import lcm
from pathlib import Path

import numpy as np


def efficiency_inequality(eta) -> list:
    """The 16 Collins-Gisin coefficients (Fractions) of I3322(eta)."""
    c = [Fraction(0)] * 16
    c[1], c[5], c[6] = -1 / Fraction(eta), Fraction(-1), Fraction(-1)
    at = lambda x, y: 7 + 3 * (x - 1) + (y - 1)
    for x, y in ((1, 1), (1, 2), (1, 3), (2, 2), (3, 3)):
        c[at(x, y)] += 1
    for x, y in ((2, 1), (3, 1), (3, 2)):
        c[at(x, y)] -= 1
    return c


def _pack(T, H):
    q = lcm(*(x.denominator for r in H for x in r))
    return {"T": np.asarray(T).tolist(), "denominator": str(q), "H": [[str(int(x * q)) for x in r[:i + 1]] for i, r in enumerate(H)]}


def _gaps(Z):
    """Candidate kernel dimensions, the clearest spectral gap first."""
    e = np.maximum(np.linalg.eigvalsh(Z), 1e-15)
    k = np.argsort(-(e[1:] / e[:-1]))[:4] + 1
    return [int(x) for x in k if e[x - 1] < 1e-4 * e[-1]]


def _prove(forms, target, Z, slack_ok):
    """(T, H) with <F_l, T H T^T> = target_l and H positive definite, trying the kernels of Z."""
    from ..certify.sos import complete, orthogonal, positive_definite, rational_kernel
    n = len(Z)
    for dim in ([0] if slack_ok else _gaps(Z)):
        try:
            T = np.eye(n, dtype=np.int64) if dim == 0 else orthogonal(rational_kernel(Z, dim)[0])
            P = np.linalg.pinv(T.astype(float))
            k = T.shape[1]
            i, j = np.triu_indices(k)
            G = np.einsum("ap,lab,bq->lpq", T.astype(float), forms.astype(float), T.astype(float), optimize=True)
            G = G + G.transpose(0, 2, 1)
            M = np.where(i == j, G[:, i, j] / 2, G[:, i, j])
            h = (P @ Z @ P.T)[i, j]
            h = h + np.linalg.lstsq(M, np.array([float(t) for t in target]) - M @ h, rcond=1e-11)[0]
            H0 = np.zeros((k, k))
            H0[i, j] = H0[j, i] = h
            H = complete(T, forms, target, H0)
        except (ValueError, ArithmeticError):
            continue
        if positive_definite(H):
            return T, H
    raise ArithmeticError("no exact sum of squares found")


def rank_one_branch(c, level="1+AB+AAB+ABB"):
    """Exact sum of squares for c <= 0 on six rank-one qubit measurements."""
    from ..builder import I3322_SCENARIO as sc
    from ..builder.pauli import QubitStructure
    from ..screen.geometry import cg_to_corr
    from ..solvers.qubit import solve
    S = QubitStructure(level)
    f = np.array([float(x) for x in c])
    Z, _ = solve(S, S.weights(cg_to_corr(sc, f[None])[1][0]), 1e-13, 80)
    forms = np.rint(S.A.toarray().T.reshape(-1, S.n, S.n)).astype(np.int64)
    target = [Fraction(0)] * len(forms)
    target[0] = -(c[0] + sum(c[1:7]) / 2 + sum(c[7:]) / 4)
    for i in range(6):
        target[1 + S.objective[i]] = -(c[1 + i] / 2 + sum(c[7 + 3 * a + b] for a in range(3) for b in range(3) if i in (a, 3 + b)) / 4)
    for k in range(9):
        target[1 + S.objective[6 + k]] = -c[7 + k] / 4
    return {"words": ["".join(map(str, w)) for w in S.words], **_pack(*_prove(forms, target, Z, False))}


def constant_branch(c, k, level="1+AB"):
    """Exact sum of squares for c <= 0 where input k // 2 always has P = k % 2."""
    from ..builder import build_moment_structure, objective_matrices
    from ..builder.objectives import cg_words
    from ..solvers.ipm_native import NativeIPM
    from ..solvers.qubit import SHORT, restricted
    x, bit = k // 2, k % 2
    ms = build_moment_structure(SHORT, level)
    o = restricted(np.array([[float(v) for v in c]]))[0, k]
    obj = [Fraction(0)] * 12                                            # the same restriction in Fractions
    mine = [i for i in range(6) if i // 3 == x // 3 and i != x]
    name = dict(zip(mine + [i for i in range(6) if i // 3 != x // 3], (0, 1, 3, 4, 5)))
    words = [tuple(3 * p + a for p, a, _ in w) for w in cg_words(SHORT)]
    terms = [()] + [(i,) for i in range(6)] + [(i, j) for i in range(3) for j in range(3, 6)]
    for t, v in zip(terms, c):
        if x not in t or bit:
            obj[words.index(tuple(sorted(name[i] for i in t if i != x)))] += v
    assert np.allclose([float(v) for v in obj], o)
    s = NativeIPM(ms, 1e-11)
    C, off = objective_matrices(ms, o[None])
    r = s.solve(C, off)
    Z, value = -0.5 * (r.Y[0] + r.Y[0].T), float(r.value[0])
    forms = np.stack([(ms.cls == g) for g in range(ms.G)]).astype(np.int64)
    target = [Fraction(0)] * ms.G
    for w, v in zip(cg_words(SHORT), obj):
        target[ms.group_of(w)] -= v
    slack = value < -1e-3
    if slack:                                                            # strictly negative: prove c <= value / 2
        half = Fraction(int(-value * 500), 1000)
        target[ms.group_of(())] -= half
        Z = Z + (-value - float(half)) / ms.n * np.linalg.inv(s.center[ms.cls])
    return {"words": ["".join(str(3 * p + a) for p, a, _ in w) for w in ms.words], **_pack(*_prove(forms, target, Z, slack))}


#: qutrit strategies above 0 for the integer inequality: Schmidt coefficients, one ray per input (the effect is its projector)
QUTRITS = {"3/7": ([3, 3, 1], [[0, 0, 4], [4, -2, 3], [0, 4, 3], [-1, -1, 4], [-1, 1, -4], [0, 1, 4]], [-1] * 6),
           "2/5": ([5, 5, 1], [[0, 0, 5], [-5, 3, -4], [0, 5, 4], [1, 1, -5], [-1, 1, -5], [0, 1, 5]], [-1] * 6)}


def attained(eta, dim, start=None, random_starts=20, iterations=3000, seed=0):
    """(value, (A, B)) of the best strategy found for I3322(eta) in local dimension dim: each step replaces the state, then
    Alice's, then Bob's projectors by the best ones for the rest. Values of explicit strategies, in floating point."""
    c = np.array([float(x) for x in efficiency_inequality(eta)])
    a0, b0, h = c[1:4], c[4:7], c[7:].reshape(3, 3)
    eye, rng = np.eye(dim), np.random.default_rng(seed)
    ray = lambda v: np.outer(v, v) / (v @ v)

    def positive(M):
        w, v = np.linalg.eigh((M + M.transpose(0, 2, 1)) / 2)
        return np.einsum("kab,kb,kcb->kac", v, w > 0, v)
    starts = [start] if start else []
    r = max(0.15 * (7 / 3 - 1 / float(eta)), 1e-4) ** 0.5
    plane = lambda *v: np.stack([ray(np.pad(np.array(x, float), (0, dim - 2))) for x in v])
    starts.append((plane((0, 1), (-1, 1), (1, r)), plane((r * r / 3, 1), (-r * r / 3, 1), (r, 1))))
    for _ in range(random_starts):
        starts.append(tuple(np.stack([ray(rng.normal(size=dim)) for _ in range(3)]) for _ in "AB"))
    best = (-np.inf, None)
    for A, B in starts:
        last = -np.inf
        for _ in range(iterations):
            M = np.kron(np.einsum("i,iab->ab", a0, A), eye) + np.kron(eye, np.einsum("j,jab->ab", b0, B))
            M = M + np.einsum("ij,iab,jcd->acbd", h, A, B).reshape(dim * dim, -1)
            w, v = np.linalg.eigh(M)
            if w[-1] - last < 1e-15:
                break
            last, psi = w[-1], v[:, -1].reshape(dim, dim)
            A = positive(a0[:, None, None] * (psi @ psi.T) + np.einsum("ij,jab->iab", h, psi @ B @ psi.T))
            B = positive(b0[:, None, None] * (psi.T @ psi) + np.einsum("ij,iab->jab", h, psi.T @ A @ psi))
        if last > best[0]:
            best = (float(last), (A, B))
    return best


def curve(etas):
    """Best values found for qubits and qutrits, each eta also started from the optimum at the previous one."""
    out, warm = [], {2: None, 3: None}
    for eta in sorted(set(etas), reverse=True):
        row = {"eta": float(eta)}
        for dim in warm:
            row[f"dimension_{dim}"], warm[dim] = attained(eta, dim, warm[dim])
        out.append(row)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eta", default="3/7")
    p.add_argument("--proof", type=Path, default=Path("proofs/i3322_efficiency.json"))
    p.add_argument("--curve", type=Path, help="only write the best values found in dimension 2 and 3 for a range of eta")
    args = p.parse_args(argv)
    if args.curve:
        rows = curve([Fraction(k, 200) for k in range(67, 131)] + [Fraction(43, 100), Fraction(3, 7)])
        args.curve.parent.mkdir(parents=True, exist_ok=True)
        args.curve.write_text(json.dumps({"what": "values of explicit strategies (floating point), lower bounds only", "rows": rows}, indent=1) + "\n")
        return rows
    c = efficiency_inequality(args.eta)
    h = lcm(*(x.denominator for x in c))
    doc = {"eta": args.eta, "inequality": [int(x * h) for x in c] + [1], "multiplied_by": h}
    c = [x * h for x in c]
    doc["constant"] = [constant_branch(c, k) for k in range(12)]
    doc["rank_one"] = rank_one_branch(c)
    if args.eta in QUTRITS:
        doc["qutrit"] = dict(zip(("state", "rays", "sign"), QUTRITS[args.eta]))
    args.proof.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print("inequality", doc["inequality"], "| wrote", args.proof, args.proof.stat().st_size // 1000, "kB")
    return doc


if __name__ == "__main__":
    main()
