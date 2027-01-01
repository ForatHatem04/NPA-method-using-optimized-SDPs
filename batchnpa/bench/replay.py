"""Offline replay of certificate reuse (screening) on a census.

    python -m batchnpa.bench.replay --scenario 3322 --level 1+AB --n 4096 --test 256 \\
        --sizes 16,64,256,1024,4096 --K 64,256,1024 --log --label replay-laptop

1. Dataset: n + test census instances (family "mixed" with --lam, or "full"), solved
   on CPU with MOSEK (one single-threaded solver per core) at --tol; each gets its
   FP64 certified bound (MOSEK's dual through our certificate) and its moment matrix.
   Cached in results/replay_<scenario>_<level>_<family>_<n+test>.npz.
2. Replay: shuffle the n library instances; for each library size N, build the cut and
   point library from the first N (with and without relabelling orbits) and screen the
   held-out test instances with each K (cuts in the transfer LP; a cascade over the
   listed K up to that value, stopping once rule 1 holds).
3. Report, per (N, orbits, K): fraction settled by rule 1 / rule 2, wrong labels
   (must be 0; checked against the MOSEK truth), contradictions (lower > certified
   truth or upper < MOSEK value; must be 0), median upper - lower gap, and screening
   time per instance next to MOSEK's solve time per instance.

Wrong label: rule 1 when the MOSEK value exceeds L + eps (beyond --truth-margin), or
rule 2 when the certified truth is <= L + eps.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

SCEN = {"3322": "I3322_SCENARIO", "chsh": "CHSH_SCENARIO"}


def make_dataset(args, cores):
    from .. import builder
    from ..builder import (build_moment_structure, correlator_marginal_batch, local_bound,
                           objective_matrices, random_batch)
    from ..certify.bounds import _certify_chunk
    from ..solvers.reference import _pool_solve, process_pool

    sc = getattr(builder, SCEN[args.scenario])
    total = args.n + args.test
    path = Path(args.cache or f"results/replay_{args.scenario}_{args.level}_{args.family}_{total}.npz")
    ms = build_moment_structure(sc, args.level)
    if path.exists():
        z = np.load(path)
        return sc, ms, {k: z[k] for k in z.files}, path
    cg = (correlator_marginal_batch(sc, total, args.lam, seed_base=args.seed) if args.family == "mixed"
          else random_batch(sc, total, seed_base=args.seed))
    C, off = objective_matrices(ms, cg)
    pool, _, _ = process_pool(ms, cores, "MOSEK", args.tol)
    tasks = [[(i, C[i], float(off[i])) for i in range(s, min(s + 8, total))] for s in range(0, total, 8)]
    t0 = time.perf_counter()
    rows = sorted((r for part in pool.map(_pool_solve, tasks) for r in part), key=lambda r: r[0])
    wall = time.perf_counter() - t0
    pool.shutdown()
    nan = np.full((ms.n, ms.n), np.nan)
    X = np.stack([r[5] if r[5] is not None else nan for r in rows])
    Y = np.stack([r[6] if r[6] is not None else nan for r in rows])
    data = {"cg": cg, "value": np.array([r[1] for r in rows]),
            "bound": _certify_chunk(ms, C, off, Y)["bound"], "X": X,
            "L": local_bound(sc, cg), "Lmin": -local_bound(sc, -cg),
            "solve_s_per_instance": np.array(wall * cores / total),
            "cores": np.array(cores)}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return sc, ms, data, path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", default="3322", choices=list(SCEN))
    p.add_argument("--level", default="1+AB")
    p.add_argument("--family", default="mixed", choices=["mixed", "full"])
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--n", type=int, default=4096, help="library pool size")
    p.add_argument("--test", type=int, default=256, help="held-out instances to screen")
    p.add_argument("--sizes", default="16,64,256,1024,4096")
    p.add_argument("--K", default="64,256,1024")
    p.add_argument("--pre", type=int, default=256, help="cuts expanded over their orbit")
    p.add_argument("--pre-points", type=int, default=64, help="points expanded over their orbit")
    p.add_argument("--orbits", default="0,1")
    p.add_argument("--delta-rel", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=0,
                   help="processes for the per-instance bounds/LPs (0 = in the main process)")
    p.add_argument("--tau", default="0.3", help="orbit-index margins, comma-separated; "
                   "'none' = rank by the full orbit scan")
    p.add_argument("--lp", default="dsimplex", help="transfer-LP methods, comma-separated: "
                   "dsimplex, highs-ds, highs-ipm, mosek-primal, mosek-dual, mosek-ipm")
    p.add_argument("--tol", type=float, default=1e-9, help="MOSEK tolerance (truth)")
    p.add_argument("--truth-margin", type=float, default=1e-7)
    p.add_argument("--cores", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shuffle-seed", type=int, default=0)
    p.add_argument("--cache", default=None)
    p.add_argument("--log", nargs="?", const="", default=None, metavar="PATH")
    p.add_argument("--label", default="")
    args = p.parse_args(argv)

    from .cpu_baseline import usable_cores
    from ..screen.geometry import interior_point
    from ..screen.library import Library, repair_points, screen

    cores = usable_cores() if args.cores == "auto" else int(args.cores)
    sc, ms, D, path = make_dataset(args, cores)
    print(f"# dataset {path}: {len(D['cg'])} instances, MOSEK {float(D['solve_s_per_instance'])*1e3:.1f} "
          f"ms/instance/core", flush=True)

    G0, mu = interior_point(ms)
    y, e, t = repair_points(ms, np.nan_to_num(D["X"], nan=0.0), G0, mu)
    lib_idx = np.random.default_rng(args.shuffle_seed).permutation(args.n)
    test = np.arange(args.n, args.n + args.test)
    L, Lmin = D["L"][test], D["Lmin"][test]
    eps = args.delta_rel * (L - Lmin)
    tv, tu = D["value"][test], D["bound"][test]
    viol_true = tv > L + eps + args.truth_margin * np.maximum(1, np.abs(tv))
    noviol_true = tu <= L + eps
    print(f"# test: truly <= L+eps {noviol_true.mean():.3f}, truly > L+eps {viol_true.mean():.3f}, "
          f"repair t median {np.median(t):.1e}", flush=True)

    pool = None
    if args.workers > 0:
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(args.workers)
    rows = []
    for orbits in [bool(int(o)) for o in args.orbits.split(",")]:
        for N, tau in [(int(s), t) for s in args.sizes.split(",") if int(s) <= args.n
                       for t in args.tau.split(",")]:
            tau = None if tau == "none" else float(tau)
            t_idx = time.perf_counter()
            lib = Library.empty(sc, orbits, tau=tau, level=args.level)
            sel = lib_idx[:N]
            lib.add_cuts(D["cg"][sel], D["bound"][sel])
            lib.add_points(y[sel], e[sel])
            t_idx = time.perf_counter() - t_idx
            stored = len(lib.cut_index) / max(1, N) if lib.cut_index is not None else lib.order
            Klist = [int(k) for k in args.K.split(",")]
            for lp, K in [(lp, K) for lp in args.lp.split(",") for K in Klist]:
                if not orbits and K != Klist[0]:
                    continue  # K barely matters without orbits (N cuts); one K is enough
                Ks = [k for k in Klist if k <= K]  # cascade up to K
                if True:  # compile the JAX ranking for this (N, K): untimed warm-up
                    w = 1 if pool is None else 4 * args.workers  # also starts and warms every worker
                    screen(lib, D["cg"][test[:w]], L[:w], Lmin[:w], args.delta_rel, Ks,
                           args.pre, args.pre_points, lp=lp, pool=pool)
                t0 = time.perf_counter()
                r = screen(lib, D["cg"][test], L, Lmin, args.delta_rel, Ks, args.pre, args.pre_points, lp=lp, pool=pool)
                dt = (time.perf_counter() - t0) / len(test)
                lab = r["label"]
                wrong = int(((lab == 1) & viol_true).sum() + ((lab == -1) & noviol_true).sum())
                contra = int(((r["lower"] > tu) | (r["upper"] < tv - args.truth_margin * np.maximum(1, np.abs(tv)))).sum())
                row = {"orbits": orbits, "N": N, "K": K, "lp": lp, "tau": tau, "images_per_cut": stored,
                       "library_build_s": t_idx,
                       "rule1": float((lab == 1).mean()), "rule2": float((lab == -1).mean()),
                       "settled": float((lab != 0).mean()),
                       "rule1_of_noviol": float((lab == 1)[noviol_true].mean()) if noviol_true.any() else None,
                       "rule2_of_viol": float((lab == -1)[viol_true].mean()) if viol_true.any() else None,
                       "wrong": wrong, "contradictions": contra,
                       "gap_median": float(np.median(r["upper"] - r["lower"])),
                       "screen_ms": dt * 1e3,
                       "rank_ms": r["rank_s"] / len(test) * 1e3,
                       "bounds_ms": r["bounds_s"] / len(test) * 1e3}
                rows.append(row)
                print(f"orbits={int(orbits)} N={N:5} tau={str(tau):4} {lp:8} K={K:5}: rule1 {row['rule1']:.3f} rule2 {row['rule2']:.3f} "
                      f"settled {row['settled']:.3f}  wrong {wrong} contra {contra}  "
                      f"gap {row['gap_median']:.3f}  {row['screen_ms']:.1f} ms "
                      f"(rank {row['rank_ms']:.1f} + bounds {row['bounds_ms']:.1f})", flush=True)
    if args.log is not None:
        from .runlog import append_run
        settings = {"args": vars(args), "cores": cores, "dataset": str(path), "mu": mu,
                    "mosek_ms_per_instance_core": float(D["solve_s_per_instance"]) * 1e3}
        rid = append_run("replay", settings, rows, label=args.label, path=args.log or None, argv=argv)
        print(f"# logged run {rid}")
    return rows


if __name__ == "__main__":
    main()
