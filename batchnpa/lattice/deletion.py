r"""Which rows a relaxation needs: a theorem with N + 2 semidefinite programs instead of 2^N.

    python -m batchnpa.lattice.deletion --out results/pasc27/round2/core_i3322.json --proof proofs/i3322_core.json

Let B be rows that are always kept, V the N candidate rows, v(S) the value of the relaxation on B and S,
and delta >= 0 a tolerance. A set S is *good* if v(S) <= v(V) + delta. Removing rows can only raise the
value (a principal submatrix of a feasible matrix is feasible), so supersets of good sets are good. Put

    K = { i in V : V without i is not good }.

Theorem. Every good set contains K. The good sets are exactly the supersets of one smallest set if and only
if K is good, and then that set is K.
Proof. A set without some i in K is contained in V \ {i}, which is not good. If K is good, so are all its
supersets, and there are no others. Conversely let the good sets be the supersets of a set M. Then M
contains K, and for i in M the set V \ {i} is not good, so i is in K: K = M, which is good.

With intervals. It is enough to have an upper bound U of v(K), a lower bound L of v(V) and lower bounds L_i of
v(V \ {i}) for i in K with

    U - L <= delta   and   L_i - U > delta for every i in K,

because U >= v(V). That is one dual matrix supported on B and K, and |K| + 1 feasible points. The result
holds for every delta between the two numbers. If K is not good, there is no single smallest set.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..builder import I3322_SCENARIO, build_moment_structure, i3322, level_mask, objective_matrices
from ..builder.moment import MomentStructure
from ..builder.objectives import cg_group_map
from ..certify import certify_batch, certify_lower


@dataclass
class Core:
    status: str                        # "core": K is the smallest good set; "none": there is none; "open"
    rows: np.ndarray                   # template rows of K (candidates whose removal is proven to matter)
    undecided: np.ndarray              # candidates whose removal is not decided by the intervals
    full: tuple                        # (lower, upper) of v(V)
    base: tuple                        # (lower, upper) of v(no candidate)
    core: tuple                        # (lower, upper) of v(K)
    deletion: np.ndarray = field(repr=False)      # (N, 2) intervals of v(V \ {i})
    margin: float = 0.0                # min_i L_i - U, the largest delta the statement holds for


class DeletionTest:
    """The test for many objectives on one template. base: level name of the rows that stay."""

    def __init__(self, ms: MomentStructure, base="1", tol: float = 1e-9, threads: int | None = None):
        from ..solvers.ipm_native import make_ipm
        self.ms, self.ipm, self.threads = ms, make_ipm(ms, tol, threads=threads), threads
        self.keep = level_mask(ms, base)
        self.cand = np.flatnonzero(~self.keep)

    def closed(self, masks: np.ndarray) -> np.ndarray:
        """The largest subset of each row set in which every word keeps a parent (what upper bounds need)."""
        from ..builder import suffix_closed
        masks = masks.copy()
        for b in np.flatnonzero(~suffix_closed(self.ms, masks)):
            for i, w in enumerate(self.ms.words):                             # parents come before children
                if masks[b, i] and w:
                    up = [w[:k] + w[k + 1:] for k in {next(j for j, o in enumerate(w) if o[0] == q) for q in {o[0] for o in w}}]
                    masks[b, i] = any(v in self.ms.words and masks[b, self.ms.words.index(v)] for v in up)
        return masks

    def solve(self, cg: np.ndarray, masks: np.ndarray):
        """(lower, upper, result) for pairs (objective, row mask). Where a word has lost its parent the
        upper bound is that of the largest closed subset: fewer rows, so it is still valid."""
        ms = self.ms
        C, off = objective_matrices(ms, cg)
        w = cg @ cg_group_map(ms)
        r = self.ipm.solve(C, off, mask=masks)
        lo = certify_lower(ms, w, off, r.y, self.ipm.G0, self.ipm.mu0, masks)
        small = self.closed(masks)
        i, up = (small == masks).all(1), np.empty(len(cg))
        if i.any():
            up[i] = certify_batch(ms, C[i], off[i], r.Y[i], workers=self.threads, chunk=256, mask=masks[i])["bound"]
        if not i.all():
            Y = self.ipm.solve(C[~i], off[~i], mask=small[~i]).Y
            up[~i] = certify_batch(ms, C[~i], off[~i], Y, workers=self.threads, chunk=256, mask=small[~i])["bound"]
        return lo, up, r

    def cores(self, cg: np.ndarray, delta) -> list:
        """One Core per objective; delta (B,) absolute tolerances."""
        cg = np.atleast_2d(cg)
        n, N, B = self.ms.n, len(self.cand), len(cg)
        delta = np.broadcast_to(np.asarray(delta, float), (B,))
        M = np.ones((N + 2, n), bool)
        M[np.arange(N), self.cand] = False
        M[N + 1] = self.keep
        lo, up, _ = self.solve(np.repeat(cg, N + 2, 0), np.tile(M, (B, 1)))
        lo, up = lo.reshape(B, N + 2), up.reshape(B, N + 2)
        full = np.stack([lo[:, N], up[:, N]], 1)
        need = lo[:, :N] - full[:, 1:] > delta[:, None]                       # removal proven to matter
        free = up[:, :N] - full[:, :1] <= delta[:, None]                      # proven not to matter
        K = np.tile(self.keep, (B, 1))
        K[:, self.cand] = need | ~(need | free)
        klo, kup, _ = self.solve(cg, K)
        out = []
        for b in range(B):
            rows, unsure = self.cand[need[b]], self.cand[~(need[b] | free[b])]
            good = kup[b] - full[b, 0] <= delta[b]
            margin = float((lo[b, :N][need[b]] - kup[b]).min()) if need[b].any() else np.inf
            if len(unsure) == 0 and good and margin > delta[b]:
                s = "core"
            elif len(unsure) == 0 and klo[b] - full[b, 1] > delta[b]:
                s = "none"
            else:
                s = "open"
            out.append(Core(s, rows, unsure, tuple(full[b]), (lo[b, N + 1], up[b, N + 1]), (klo[b], kup[b]),
                            np.stack([lo[b, :N], up[b, :N]], 1), margin))
        return out


BITS = 46


def _point(ms, y, g0, bits=BITS):
    """Integer moment matrix: y pulled slightly to the interior point g0, rounded to multiples of 2^-bits."""
    t = 2.0 ** -31
    return np.rint(((1 - t) * y + t * g0)[ms.cls] * 2.0 ** bits).astype(np.int64)


def witness(T: DeletionTest, cg: np.ndarray, core: Core) -> dict:
    """Integers for proofs/verify_core.py: one factor supported on the core, |K| + 1 feasible points."""
    from ..certify.exact import factor, rationals, row_names
    ms, k = T.ms, len(core.rows)
    M = np.ones((k + 2, ms.n), bool)
    M[np.arange(k), core.rows] = False
    M[k + 1] = T.keep
    M[k + 1, core.rows] = True
    q = np.tile(cg, (k + 2, 1))
    C, _ = objective_matrices(ms, q)
    r = T.solve(q, M)[2]
    names = row_names(ms).tolist()
    return {"rows": names, "scale_bits": BITS, "coefficients": rationals(cg).tolist(),
            "base": [names[i] for i in np.flatnonzero(T.keep)], "core": [names[i] for i in core.rows],
            "factor": factor(ms, C[k + 1], r.Y[k + 1], M[k + 1], BITS).tolist(), "full": _point(ms, r.y[k], T.ipm.g0).tolist(),
            "without": {names[i]: _point(ms, r.y[j], T.ipm.g0).tolist() for j, i in enumerate(core.rows)}}


def random_statistics(T: DeletionTest, count: int, lam: float, rel: float) -> dict:
    """How often a single smallest row set exists: seeds 0..count-1 of the atlas family, delta = rel x range."""
    from collections import Counter

    from ..builder import correlator_marginal_batch, deterministic_points
    from ..certify.decide import local_range
    cg = correlator_marginal_batch(I3322_SCENARIO, count, lam)
    c = T.cores(cg, local_range(cg, deterministic_points(I3322_SCENARIO), rel).eps_lo)
    easy = [x.status == "core" and len(x.rows) == 0 for x in c]                 # level 1 is already good
    rest = [x for x, e in zip(c, easy) if not e]
    return {"level_1_suffices": sum(easy), "others": len(rest), "status_of_others": dict(Counter(x.status for x in rest)),
            "size_of_the_smallest_set": dict(sorted(Counter(len(x.rows) for x in rest if x.status == "core").items())),
            "rows_that_matter_alone": float(np.mean([len(x.rows) for x in rest])) if rest else None}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", default="2")
    p.add_argument("--delta", type=float, default=1e-7)
    p.add_argument("--random", type=int, default=0, help="test this many random objectives instead of I3322")
    p.add_argument("--lam", type=float, default=0.25)
    p.add_argument("--out", type=Path)
    p.add_argument("--proof", type=Path)
    args = p.parse_args(argv)
    ms = build_moment_structure(I3322_SCENARIO, args.level)
    T = DeletionTest(ms)
    if args.random:
        out = {"level": args.level, "lam": args.lam, "objectives": args.random, "candidates": len(T.cand),
               "by_relative_delta": {f"{d:g}": random_statistics(T, args.random, args.lam, d) for d in (1e-3, 1e-4, 1e-5, 1e-6)}}
        print(json.dumps(out, indent=1))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(out, indent=1) + "\n")
        return out
    c = T.cores(i3322()[None], args.delta)[0]
    name = lambda i: "".join("AB"[p] + str(x) for p, x, _ in ms.words[i])
    out = {"inequality": "I3322", "level": args.level, "delta": args.delta, "status": c.status, "programs": len(T.cand) + 3,
           "candidates": len(T.cand), "core": [name(i) for i in c.rows], "undecided": [name(i) for i in c.undecided],
           "value_full": c.full, "value_core": c.core, "value_base": c.base,
           "holds_for_delta": [c.core[1] - c.full[0], c.margin] if c.status == "core" else None,
           "loss_without": {name(i): (float(d[0] - c.full[1]), float(d[1] - c.full[0])) for i, d in zip(T.cand, c.deletion)}}
    print(json.dumps({k: v for k, v in out.items() if k != "loss_without"}, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1) + "\n")
    if args.proof:
        if c.status != "core":
            raise SystemExit("no single smallest set was proven, so there is nothing to export")
        args.proof.write_text(json.dumps(witness(T, i3322(), c), separators=(",", ":")) + "\n")
        print("wrote", args.proof)
    return out


if __name__ == "__main__":
    main()
