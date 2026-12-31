"""Follow-up of an atlas run: every instance it left open, settled with explicit witnesses.

    python -m batchnpa.bench.open_cases results/pasc27/atlas/*_n1000000_nowalls.npz --proof proofs/atlas_tail.npz

The objectives are generated again from their seeds. They must equal the coefficients stored in the .json next
to the file exactly, and their local bounds the stored ones up to the last digits (a matrix product may round
differently in a batch of another size). For each open instance: certified bounds of every level on its own ("level2" is the level-2 bound, not
the best bound so far), proven values of random see-saw starts in dimension 2, 3 and 4, and the chain
strategies of screen.chain until the interval is within delta of the range. Level 3+AABB (n = 124) is only
solved for what level 3 leaves open. --proof also writes the strategies and dual matrices as integers for
proofs/verify_tail.py, which checks them without this package.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np


def load(path: Path):
    """(family name, lam, seeds, cg, lower, upper) of the open instances of one atlas run."""
    from ..builder import I3322_SCENARIO as sc
    from ..builder import correlator_marginal_batch, deterministic_points, random_batch
    from ..certify.decide import local_range
    from ..certify.verified import gamma
    m = re.match(r"(full|mixed([\d.]+))_n\d+", path.stem)
    if not m:
        raise ValueError(f"{path.name}: the family is read from the name, e.g. mixed0.25_n1000000_nowalls.npz")
    with np.load(path) as z:
        first = 0 if "stages" in z.files else 10            # early files start with ten known inequalities
        base = int(z["seed"]) if "seed" in z.files else 0
        i = np.flatnonzero(z["stage"][first:] < 0)
        lo, up, local = (z[k][first:][i] for k in ("lower", "upper", "local"))
    lam = None if m[1] == "full" else float(m[2])
    cg = [random_batch(sc, 1, base + int(k)) if lam is None else correlator_marginal_batch(sc, 1, lam, base + int(k)) for k in i]
    cg = np.concatenate(cg) if cg else np.zeros((0, 16))
    D = deterministic_points(sc)
    again = local_range(cg, D).lo if first == 0 else (cg @ D.T).max(1) - 4 * gamma(18) * np.abs(cg).sum(1)
    if (np.abs(again - local) > 4 * np.spacing(np.abs(local))).any():
        raise AssertionError(f"{path.name}: the generated objectives differ from those of the run")
    if path.with_suffix(".json").exists():
        stored = {r["name"]: r["cg"] for r in json.loads(path.with_suffix(".json").read_text())["open_ranked"]}
        if any(stored.get(f"random{base + k}", c.tolist()) != c.tolist() for k, c in zip(i, cg)):
            raise AssertionError(f"{path.name}: the generated coefficients differ from those of the run")
    return m[1], lam, base + i, cg, lo, up


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", type=Path, nargs="+", help="atlas .npz files")
    p.add_argument("--restarts", type=int, default=200)
    p.add_argument("--iters", type=int, default=600)
    p.add_argument("--delta", type=float, default=1e-4)
    p.add_argument("--out", type=Path, default=Path("results/pasc27/round2/open_cases.json"))
    p.add_argument("--proof", type=Path)
    args = p.parse_args(argv)
    from ..builder import I3322_SCENARIO as sc
    from ..builder import build_moment_structure, deterministic_points, objective_matrices
    from ..certify import certified_upper
    from ..certify import exact
    from ..certify.decide import local_range
    from ..screen.chain import FIRST, LONG, SCHEDULE, chain_search
    from ..screen.geometry import cg_to_corr
    from ..screen.seesaw import proven_lower, seesaw_native
    from ..solvers.ipm_native import make_ipm
    parts = [load(f) for f in args.files]
    names = [f"{fam}_{s}" for fam, _, seeds, *_ in parts for s in seeds]
    ids = np.concatenate([q[2] for q in parts]).astype(np.uint64)
    cg, lo0, up0 = (np.concatenate([q[k] for q in parts]) for k in (3, 4, 5))
    N = len(cg)
    R = local_range(cg, deterministic_points(sc), args.delta)
    span = R.eps_lo / args.delta
    t0 = time.perf_counter()

    dual, bound = {}, {}

    def level(name, i):
        ms = build_moment_structure(sc, name)
        C, off = objective_matrices(ms, cg[i])
        Y = make_ipm(ms, 1e-9).solve(C, off).Y
        bound[name] = np.full(N, np.inf)
        bound[name][i] = certified_upper(ms, C, off, Y)
        dual[name] = {int(k): (ms, C[j], Y[j]) for j, k in enumerate(i)}
    for name in ("2", "1+AB+AAB+ABB", "3"):
        level(name, np.arange(N))
    d0, d, _ = cg_to_corr(sc, cg)
    small = {}
    for dim in (2, 3, 4):
        Psi, A, B, _ = seesaw_native(sc, d, dim, args.restarts, args.iters, seed=900 + dim, ids=ids)
        small[dim] = proven_lower(sc, cg, Psi, A, B)[0]
    best, dims, found = np.full(N, -np.inf), np.zeros(N, int), [None] * N

    def search(plan, up):
        for dim, ranks, sweeps, moving in plan:
            i = np.flatnonzero(~R.settled(best, up))
            if not len(i):
                return
            v, s = chain_search(cg[i], dim, ranks, sweeps, moving, up[i] - 0.5 * R.eps_lo[i])
            for j, k in enumerate(i):
                if v[j] > best[k]:
                    best[k], dims[k], found[k] = v[j], dim, s[j]
    up = np.minimum.reduce(list(bound.values()))
    search(FIRST + SCHEDULE + LONG, up)
    left = np.flatnonzero(~R.settled(best, up))
    if len(left):
        level("3+AABB", left)
        up = np.minimum(up, bound["3+AABB"])
        search(SCHEDULE + LONG, up)
    wall = time.perf_counter() - t0
    if any((v > up).any() for v in (best, *small.values())):
        raise AssertionError("a strategy above a certified bound")
    ok, rows = R.settled(best, up), []
    winner = [min(bound, key=lambda q: bound[q][k]) for k in range(N)]
    for k in range(N):
        r3 = max(small[3][k], small[4][k])
        rows.append({"name": names[k], "seed": int(ids[k]), "cg": cg[k].tolist(), "local": float(R.lo[k]), "range": float(span[k]),
                     "first_run": [float(lo0[k]), float(up0[k])], "level2": float(bound["2"][k]),
                     "level_1AB_AAB_ABB": float(bound["1+AB+AAB+ABB"][k]), "level3": float(bound["3"][k]),
                     "level3_AABB": float(bound["3+AABB"][k]) if "3+AABB" in bound and np.isfinite(bound["3+AABB"][k]) else None,
                     "qubit": float(small[2][k]), "qutrit": float(small[3][k]), "ququart": float(small[4][k]),
                     "lower": float(best[k]), "dimension": int(dims[k]), "upper": float(up[k]), "upper_level": winner[k],
                     "relative_width": float((up[k] - best[k]) / span[k]),
                     "gain_over_dimension_4": float((best[k] - max(r3, small[2][k])) / span[k]), "settled": bool(ok[k])})
    out = {"files": [f.name for f in args.files], "delta": args.delta, "instances": N, "settled": int(ok.sum()), "seconds": wall,
           "random_starts": {"restarts": args.restarts, "iterations": args.iters},
           "by_dimension": {int(a): int(b) for a, b in zip(*np.unique(dims, return_counts=True))},
           "by_upper_level": {a: winner.count(a) for a in sorted(set(winner))}, "cases": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print({k: v for k, v in out.items() if k != "cases"})
    print("largest relative width", max(r["relative_width"] for r in rows), "smallest gain over dimension 4",
          min(r["gain_over_dimension_4"] for r in rows))
    if args.proof:
        blob = {"names": np.array([n for n, s in zip(names, ok) if s])}
        for j, k in enumerate(np.flatnonzero(ok)):
            ms, C, Y = dual[winner[k]][int(k)]
            if ms.n < 88:                                         # one format for all: level 3 is as good
                ms, C, Y = dual["3"][int(k)]
            blob[f"rows{ms.n}"] = exact.row_names(ms)
            blob[f"c{j}"], blob[f"F{j}"] = exact.rationals(cg[k]), exact.factor(ms, C, Y)
            blob[f"p{j}"], blob[f"M{j}"] = exact.strategy(*found[k])
        args.proof.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.proof, **blob)
        print("wrote", args.proof, args.proof.stat().st_size // 1000, "kB")
    return out


if __name__ == "__main__":
    main()
