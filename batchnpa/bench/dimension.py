r"""Census: which random (3,3,2,2) inequalities need more than qubits?

    python -m batchnpa.bench.dimension results/pasc27/round3/atlas/*_nowalls.npz --out results/pasc27/round3/dimension

Q is the quantum supremum of an objective, Q2 its maximum over qubit pairs (equivalently over states of
Schmidt number at most two), R its range over deterministic points, delta = 1e-4. Question: Q - Q2 > delta R?

The atlas already answers it for almost every instance. If its proven interval [l, u] is at most delta R wide and
l comes from a deterministic point or a qubit strategy, then Q - Q2 <= u - l <= delta R: NO. Only the
instances whose lower bound needed a larger dimension are left. That a larger strategy won the search does not
answer the question, so for each of them this program finds

  * a lower bound on Q2 (see-saw), and an upper bound on Q2 (thirteen relaxations, solvers.qubit);
  * a lower bound on Q (dimension 3, 4, then the chain strategies), and an upper bound on Q (NPA levels
    1+AB+AAB+ABB, 3, 3+AABB, and larger ones for what is still open);

and decides YES if lower(Q) - upper(Q2) > delta R, NO if upper(Q) - lower(Q2) <= delta R. For a YES whose qubit value
looks like the classical one it also proves Q2 = L exactly. Every decision is made by the integer checker
proofs/verify_dimension.py on rounded witnesses; the floating-point numbers here only choose what to try.
The witnesses go to a .json.gz file that the checker verifies without this package.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

DELTA = 1e-4
GLOBAL = ("1+AB+AAB+ABB", "3", "3+AABB")
RESCUE = ("3+AABB+AAAB", "3+AABB+AAAB+ABBB", "4")
RESERVES = (10 ** 4, 10 ** 5, 10 ** 6, 10 ** 3, 10 ** 7)
BIT_CHOICES = (24, 26, 28, 30, 32, 36, 40, 44)
RANDOM = ((2, 80, 260), (3, 100, 400), (4, 24, 200))
#: last chain searches: many more relabelled starts
WIDE = ((16, tuple(range(24)), 300, True), (20, tuple(range(60)), 300, True), (28, tuple(range(24)), 400, True),
        (36, tuple(range(8)), 500, True))


@lru_cache(maxsize=1)
def checker():
    f = Path(__file__).resolve().parents[2] / "proofs" / "verify_dimension.py"
    spec = importlib.util.spec_from_file_location("verify_dimension", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def digits(words):
    return ["".join(map(str, w)) for w in words]


def letters(ms):
    return digits([[3 * p + x for p, x, _ in w] for w in ms.words])


def generate(name: str) -> np.ndarray:
    from ..builder import I3322_SCENARIO as sc
    from ..builder import correlator_marginal_batch, random_batch
    family, seed = name.rsplit("_", 1)
    return (random_batch(sc, 1, int(seed)) if family == "full" else correlator_marginal_batch(sc, 1, float(family[5:]), int(seed)))[0]


def select(path: Path, audit: bool = True):
    """(names of the instances that the atlas does not answer, bookkeeping). With ``audit`` the objectives of the
    whole run are generated again and the stored local bounds, tolerances and widths are checked."""
    from ..builder import I3322_SCENARIO as sc
    from ..builder import correlator_marginal_batch, deterministic_points, random_batch
    from ..certify.decide import local_range
    family = re.match(r"(full|mixed[\d.]+)_n\d+", path.stem)[1]
    with np.load(path) as z:
        d = {k: z[k] for k in ("lower", "upper", "local", "eps", "stage", "strategy_dimension")}
        seed = int(z["seed"])
    n = len(d["lower"])
    small = (d["stage"] >= 0) & (d["strategy_dimension"] <= 2)
    ok = np.isfinite(d["lower"]).all() and np.isfinite(d["upper"]).all() and (d["lower"] <= d["upper"]).all()
    ok &= bool((np.nextafter(d["upper"] - d["lower"], np.inf)[small] <= d["eps"][small]).all())
    if audit:
        cg = (random_batch(sc, n, seed) if family == "full" else correlator_marginal_batch(sc, n, float(family[5:]), seed))
        R = local_range(cg, deterministic_points(sc), DELTA)
        ok &= bool((np.abs(R.lo - d["local"]) <= 4 * np.spacing(np.abs(R.lo))).all())
        ok &= bool((np.abs(R.eps_lo - d["eps"]) <= 1e-12 * d["eps"]).all())
    if not ok:
        raise AssertionError(f"{path.name}: the stored intervals are not consistent")
    left = np.flatnonzero(~small)
    return [f"{family}_{seed + int(i)}" for i in left], {"file": path.name, "family": family, "seed": seed, "instances": n,
                                                         "answered_by_the_atlas": int(small.sum()), "left": len(left)}


class Study:
    """Bounds and witnesses for a list of objectives; arrays are floats, witnesses are integers."""

    def __init__(self, names, cg, threads=None):
        from ..builder import deterministic_points, I3322_SCENARIO as sc
        self.names, self.cg, self.threads, self.sc = list(names), np.atleast_2d(cg), threads, sc
        D = deterministic_points(sc)
        v = self.cg @ D.T
        self.L, self.R, self.point = v.max(1), np.ptp(v, axis=1), D[v.argmax(1), 1:7].astype(int)
        N = len(self.cg)
        self.low = {2: np.full(N, -np.inf), 3: np.full(N, -np.inf)}            # best values in dimension 2 and 3
        self.big, self.dim = np.full(N, -np.inf), np.ones(N, int)
        self.wit = {2: [None] * N, 3: [None] * N, 0: [None] * N}
        self.U, self.Uf = np.full(N, np.inf), [None] * N
        self.t = {}
        self.ids = np.array([int(re.sub(r"\D", "", n.rsplit("_", 1)[-1]) or k) for k, n in enumerate(self.names)], np.uint64)

    def clock(self, key, t0):
        self.t[key] = self.t.get(key, 0.0) + time.perf_counter() - t0

    def keep(self, i, v, strat, dim):
        for j, k in enumerate(i):
            if dim in (2, 3) and v[j] > self.low[dim][k]:
                self.low[dim][k], self.wit[dim][k] = v[j], strat[j]
            if v[j] > self.big[k]:
                self.big[k], self.wit[0][k], self.dim[k] = v[j], strat[j], dim

    def random(self, plan=RANDOM, i=None, enough=None):
        from ..screen.geometry import cg_to_corr
        from ..screen.seesaw import proven_lower, seesaw_native
        t0 = time.perf_counter()
        i = np.arange(len(self.cg)) if i is None else i
        for dim, restarts, iters in plan:
            if len(i):
                d0, d, _ = cg_to_corr(self.sc, self.cg[i])
                P, A, B, _ = seesaw_native(self.sc, d, dim, restarts, iters, seed=7000 + dim, ids=self.ids[i], threads=self.threads,
                                           enough=None if enough is None else enough[i] - d0)
                self.keep(i, proven_lower(self.sc, self.cg[i], P, A, B)[0], list(zip(P, A, B)), dim)
        self.clock("random_starts", t0)

    def chains(self, plan):
        from ..screen.chain import chain_search
        t0 = time.perf_counter()
        for dim, ranks, sweeps, moving in plan:
            i = self.open()
            if not len(i):
                break
            # enough means: decides YES. A target derived from the upper bound on Q could lie below that.
            v, s = chain_search(self.cg[i], dim, ranks, sweeps, moving, self.U2[i] + 1.01 * DELTA * self.R[i], self.threads)
            self.keep(i, v, s, dim)
        self.clock("chains", t0)

    def qubit_upper(self, level="1+AB+AAB+ABB"):
        from ..builder.pauli import QubitStructure
        from ..solvers.qubit import constant_branches, rank_one
        t0 = time.perf_counter()
        self.S = QubitStructure(level)
        self.b, self.fixed = constant_branches(self.cg, np.maximum(self.low[2], self.L) + 1e-7 * self.R, threads=self.threads)
        self.clock("qubit_constant", t0)
        t0 = time.perf_counter()
        self.r, self.q = rank_one(self.S, self.cg, threads=self.threads)
        self.U2 = np.maximum(self.b.max(1), self.r)
        self.clock("qubit_rank_one", t0)

    def global_upper(self, level, i):
        from ..builder import build_moment_structure, objective_matrices
        from ..certify import certified_upper
        from ..certify.exact import factor
        from ..solvers.ipm_native import make_ipm
        if not len(i):
            return
        t0 = time.perf_counter()
        ms = build_moment_structure(self.sc, level)
        C, off = objective_matrices(ms, self.cg[i])
        Y = make_ipm(ms, 1e-9, threads=min(self.threads or 10, 10 if ms.n < 100 else 3)).solve(C, off).Y
        u = certified_upper(ms, C, off, Y, self.threads)
        for j, k in enumerate(i):
            if u[j] < self.U[k]:
                self.U[k], self.Uf[k] = u[j], (letters(ms), factor(ms, C[j], Y[j]))
        self.clock("global_" + str(ms.n), t0)

    # a little stricter than the exact decision, which has the last word
    def yes(self):
        return self.big - self.U2 > DELTA * self.R * (1 + 1e-5)

    def no(self):
        return self.U - np.maximum(self.low[2], self.L) <= DELTA * self.R * (1 - 1e-5)

    def three(self):
        return (self.low[3] - self.U2 > DELTA * self.R * (1 + 1e-5)) & (self.U - self.low[3] <= DELTA * self.R * (1 - 1e-5))

    def open(self):
        return np.flatnonzero(~self.yes() & ~self.no())

    def run(self):
        from ..screen.chain import FIRST, LONG, SCHEDULE
        self.random()
        self.qubit_upper()
        loose = np.flatnonzero(self.U2 - np.maximum(self.low[2], self.L) > 1e-6 * self.R)
        self.random(((2, 20000, 1000),), loose, self.U2 - 2e-7 * self.R)
        maybe3 = lambda: np.flatnonzero((self.low[3] - self.U2 > DELTA * self.R) & ~self.three())
        for level in GLOBAL:
            self.global_upper(level, np.union1d(self.open(), maybe3()))
            self.chains(FIRST + SCHEDULE)
        self.chains(LONG)
        for level in RESCUE:
            self.global_upper(level, self.open())
        self.chains(WIDE)

    def record(self, k):
        """The witnesses of one instance, still with 44-bit factors."""
        from ..certify.exact import complex_strategy, rationals
        c = [int(x) for x in rationals(self.cg[k])]
        S = lambda z: complex_strategy(*z, bits=36)
        three = bool(self.three()[k])
        big = self.wit[3][k] if three else self.wit[0][k]
        r = {"id": self.names[k], "cg": c, "bits": 44, "strategy_bits": 36, "q": self.q[k], "fixed": self.fixed[k],
             "small": S(self.wit[2][k]) if self.low[2][k] > self.L[k] else None, "large": S(big)}
        rows = {"Q" + str(self.S.n): digits(self.S.words)}
        if self.Uf[k] is not None and (three or not self.yes()[k]):
            rows["P" + str(len(self.Uf[k][0]))], r["global"] = self.Uf[k]
        return r, rows


def short_rows():
    from ..builder import build_moment_structure
    from ..solvers.qubit import SHORT, SHORT_LEVELS
    return {"D" + str(ms.n): letters(ms) for ms in (build_moment_structure(SHORT, l) for l in SHORT_LEVELS)}


def _round(G, bits):
    return np.rint(np.asarray(G) / 2.0 ** (44 - bits)).astype(np.int64).tolist()


def finish(job):
    """Decide one record exactly, with the fewest bits that leave its claims and its qubit bound intact."""
    r, rows, *choices = job
    V, doc = checker(), {"rows": rows}
    best = None
    for bits in (choices or BIT_CHOICES)[::-1]:
        s = {**r, "bits": bits, "q": _round(r["q"], bits), "fixed": [_round(g, bits) for g in r["fixed"]]}
        if r.get("global") is not None:
            s["global"] = _round(r["global"], bits)
        out = None
        for claim in ("YES", "NO", "?"):
            for three in ((True, False) if claim == "YES" else (False,)):
                try:
                    out = V.check(doc, {**s, "claim": claim, "exact_three": three})
                    s.update(claim=claim, exact_three=three)
                    break
                except V.Invalid:
                    pass
            if out:
                break
        if out is None:
            break
        if best is None:
            best = (s, out)
        elif (s["claim"], s["exact_three"]) == (best[0]["claim"], best[0]["exact_three"]) and out["Q2"][1] - first <= out["R"] / 10 ** 6:
            best = (s, out)
        else:
            break
        if bits == (choices or BIT_CHOICES)[-1]:
            first = out["Q2"][1]
    return best


def finish_tie(job):
    """The tie record with the fewest bits that still pass, or None."""
    c, z, rows, *choices = job
    V, best = checker(), None
    obj, h = V.objective(c)
    for bits in (choices or BIT_CHOICES)[::-1]:
        s = {"m": z["m"], "mask": z["mask"], "bits": bits, "fixed": [_round(g, bits) for g in z["fixed"]], "q": _round(z["q"], bits)}
        # rounding must not touch the exact cancellation: the first row is computed again from the others
        words = rows["Q" + str(len(s["q"]))]
        G = s["q"]
        G[0] = [-sum((-1) ** len(w) * G[i][k] for i, w in enumerate(words) if i) for k in range(len(G))]
        try:
            V.tie({"rows": rows}, s, obj, h, bits)
            best = s
        except V.Invalid:
            break
    return best


def ties(study, records, rows, workers, reserves=RESERVES, bits=()):
    """Prove Q2 = L where a YES has no qubit strategy above L. Adds the proofs to the records."""
    from ..solvers.qubit import TieProposer
    V = checker()
    todo = [k for k, (r, out) in enumerate(records) if out["claim"] == "YES" and not out["qubit_beats_local"]]
    if not todo:
        return []
    T = TieProposer(threads=study.threads)
    with ProcessPoolExecutor(workers) as ex:
        for m in reserves:
            if not todo:
                break
            shifted, masks = [], []
            for k in todo:
                c, h = V.objective(records[k][0]["cg"])
                b = [int(x) for x in study.point[k]]
                f = {t: Fraction(0) for t in c}
                for t, v in c.items():                                        # P_i = b_i + (1 - 2 b_i) D_i
                    parts = {(): v}
                    for i in t:
                        parts = {a + e: x * y for a, x in parts.items() for e, y in (((), b[i]), ((i,), 1 - 2 * b[i])) if y}
                    for a, x in parts.items():
                        f[a] += Fraction(x, h)
                f[()] = Fraction(0)
                shifted.append([float(f[t] + (Fraction(1, m) if len(t) == 1 else 0)) for t in c])
                masks.append(b)
            prop = T(np.array(shifted))
            jobs = [(records[k][0]["cg"], {"m": m, "mask": b, "q": G, "fixed": F}, rows, *bits) for k, b, (G, F) in zip(todo, masks, prop)]
            left = []
            for k, z in zip(todo, ex.map(finish_tie, jobs)):
                if z is None:
                    left.append(k)
                else:
                    records[k][0]["tie"] = z
            todo = left
    return todo


#: Integer inequalities with classical value 0, qubit value exactly 0 and a rational qutrit strategy above it:
#: coefficients (constant, P_0..P_5, P_i P_j), Schmidt coefficients, one ray per input, and +1 where the effect is
#: the projector on the complement of the ray, -1 where it is the projector on the ray.
EXAMPLES = {
    # the smallest coefficients found; the strategy is within delta R of the quantum supremum
    "B5": ([0, -5, -1, -3, -5, -1, -5, 5, 5, 1, 4, -3, 4, -4, 3, 4], [9, 6, 5],
           [[-30, -5, 1], [-10, -30, 2], [-5, 25, -30], [-2, -30, -11], [-30, -14, 1], [2, 30, -16]], [1, -1, -1, -1, 1, -1]),
    # a strategy with very small integers, and one within delta R of the supremum
    "B7": ([0, -7, -2, -4, -6, -1, -7, 6, 7, 2, 6, -6, 6, -6, 3, 6], [3, 2, 2],
           [[-6, 2, 0], [-2, 6, -2], [-1, -2, 6], [0, 6, 0], [-6, 5, -1], [0, -6, 6]], [1, -1, -1, -1, 1, -1]),
    "B7-accurate": ([0, -7, -2, -4, -6, -1, -7, 6, 7, 2, 6, -6, 6, -6, 3, 6], [9, 6, 5],
                    [[-31, 9, -2], [-11, 31, -11], [-3, -11, 31], [-1, 31, 1], [-31, 23, -5], [2, -30, 31]], [1, -1, -1, -1, 1, -1]),
    # larger gaps, hence more noise
    "CG12": ([0, -11, -4, -6, -10, -1, -12, 10, 11, 3, 10, -10, 10, -10, 4, 11], [14, 10, 9],
             [[12, -5, 4], [-3, 11, -13], [-1, 3, 18], [3, 17, -9], [17, -15, 13], [0, 2, -9]], [1, -1, -1, -1, 1, -1]),
    "CG200": ([0, -200, -110, -16, -62, -44, -105, 124, 142, 86, 116, -114, 108, -114, 16, 120], [11, 10, 8],
              [[-1, -7, 13], [-10, -2, -15], [5, -8, -18], [-1, 0, -12], [6, 15, -17], [-12, 15, 16]], [-1, -1, 1, -1, -1, 1])}


def examples(path: Path):
    """Write the witnesses of EXAMPLES. The qutrit strategies are rational, so they are stored as they are."""
    V, out, rows = checker(), [], short_rows()
    for name, (c, state, rays, sign) in EXAMPLES.items():
        S = Study([name], np.array(c, float)[None])
        S.random(((2, 400, 1000), (3, 400, 1000)))
        S.qubit_upper()
        for level in GLOBAL:
            S.global_upper(level, np.array([0]))
        r, more = S.record(0)
        rows.update(more)
        r.update(small=None, large={"state": state, "rays": rays, "sign": sign})
        if S.Uf[0] is not None:
            rows["P" + str(len(S.Uf[0][0]))], r["global"] = S.Uf[0]
        rec = [list(finish((r, rows, 44)))]
        if ties(S, rec, rows, 2, (64, 256, 1000) + RESERVES, (44,)):
            raise AssertionError(name + ": the tie was not proven")
        out.append(rec[0][0])
    with gzip.open(path, "wt", compresslevel=9) as f:
        json.dump({"rows": rows, "proofs": out}, f, separators=(",", ":"))
    V.main([path])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", type=Path, nargs="*", help="atlas .npz files")
    p.add_argument("--examples", type=Path, help="write the witnesses of the small integer examples and stop")
    p.add_argument("--out", type=Path, default=Path("results/pasc27/round3/dimension"))
    p.add_argument("--proof", type=Path, help="where to write the witnesses (default: <out>.json.gz)")
    p.add_argument("--no-audit", action="store_true", help="skip generating all objectives of the atlas again")
    p.add_argument("--workers", type=int, default=None)
    args = p.parse_args(argv)
    import os
    workers = args.workers or os.cpu_count() or 1
    if args.examples:
        return examples(args.examples)
    if not args.files:
        p.error("give at least one atlas file, or --examples")
    t0 = time.perf_counter()
    names, runs = [], []
    for f in args.files:
        n, info = select(f, not args.no_audit)
        names += n
        runs.append(info)
    clock = {"select_and_audit": time.perf_counter() - t0}
    cg = np.array([generate(n) for n in names])
    S = Study(names, cg, workers)
    S.run()
    clock.update(S.t)
    t0 = time.perf_counter()
    rows = short_rows()
    jobs = [S.record(k) for k in range(len(names))]
    for _, r in jobs:
        rows.update(r)
    with ProcessPoolExecutor(workers) as ex:
        records = [list(x) for x in ex.map(finish, [(r, rows) for r, _ in jobs])]
    clock["exact_decisions"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    unproven = ties(S, records, rows, workers)
    clock["ties"] = time.perf_counter() - t0
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    named = lambda ext: out.with_name(out.name + ext)                  # names such as mixed0.25 contain a dot
    proof = args.proof or named(".json.gz")
    with gzip.open(proof, "wt", compresslevel=9) as f:
        json.dump({"rows": rows, "proofs": [r for r, _ in records]}, f, separators=(",", ":"))
    t0 = time.perf_counter()
    final = checker().verify(proof)
    clock["independent_check"] = time.perf_counter() - t0
    fam = {}
    for x in final:
        q = fam.setdefault(x["id"].rsplit("_", 1)[0], {"yes": 0, "no": 0, "open": 0, "dimension_3_suffices": 0, "qubits_exactly_classical": 0,
                                                       "qubits_beat_classical": 0, "neither": 0, "largest_gap": 0.0})
        q[{"YES": "yes", "NO": "no", "?": "open"}[x["claim"]]] += 1
        if x["claim"] == "YES":
            q["dimension_3_suffices"] += x["three"]
            q["qubits_exactly_classical"] += x["gap_over_tie"]
            q["qubits_beat_classical"] += x["qubit_beats_local"]
            q["neither"] += not x["gap_over_tie"] and not x["qubit_beats_local"]
            q["largest_gap"] = max(q["largest_gap"], float((x["Q"][0] - x["Q2"][1]) / x["R"]))
    yes = [x for x in final if x["claim"] == "YES"]
    res = {"delta": DELTA, "runs": runs, "families": fam, "ties_not_proven": [names[k] for k in unproven],
           "yes_smallest_gap_over_R": min((float((x["Q"][0] - x["Q2"][1]) / x["R"]) for x in yes), default=None),
           "no_largest_gap_over_R": max((float((x["Q"][1] - x["Q2"][0]) / x["R"]) for x in final if x["claim"] == "NO"), default=None),
           "widest_qubit_interval_over_R": max(float((x["Q2"][1] - x["Q2"][0]) / x["R"]) for x in final),
           "largest_bound_is_a_constant_branch": sum(x["constant_branch"] for x in final), "seconds": clock, "proof_bytes": proof.stat().st_size}
    named(".json").write_text(json.dumps(res, indent=1) + "\n")
    with open(named(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "claim", "dimension_3_suffices", "witness_dimension", "qubits_exactly_classical", "local", "range", "qubit_lower",
                    "qubit_upper", "quantum_lower", "quantum_upper"])
        for x in final:
            w.writerow([x["id"], x["claim"], int(x["three"]), x["dimension"], int(x["gap_over_tie"]), *(repr(float(v)) for v in (
                x["L"], x["R"], *x["Q2"], x["Q"][0])), "" if x["Q"][1] is None else repr(float(x["Q"][1]))])
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
