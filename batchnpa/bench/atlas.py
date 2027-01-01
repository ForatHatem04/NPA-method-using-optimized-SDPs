r"""The (3,3,2,2) atlas: certified quantum values of random Bell expressions, and how many SDPs
certificate reuse saves.

    python -m batchnpa.bench.atlas --family mixed --lam 0.25 --n 4096

Every instance ends with a proven interval [lower, upper] for its *quantum* value:

  lower  the local bound, or an explicit qubit strategy (screen.seesaw), or a strategy found
         for an earlier instance (moved by the relabelling group);
  upper  walls: no-signalling and Tsirelson rows plus the certified bounds of earlier
         instances (screen.library), then the certified SDP bound at 1+AB, then at level 2.

An instance is settled when upper - lower <= eps = delta (L - L_min). Stages:

  walls     walls and stored strategies only (no SDP);
  sdp_1AB   certified 1+AB bound: settles every instance without an advantage;
  seesaw    a few qubit restarts for the instances that may have one;
  sdp_2     certified level-2 bound;
  seesaw+   many restarts in local dimension 2, 3, 4 for what is still open (one pass at the end);
  sdp_3     certified bounds at 1+AB+AAB+ABB (n = 52), then level 3 (n = 88), for the rest;
  seesaw++  a last, long search.

Every stage stops an instance as soon as its proof suffices: an SDP when its certified bound
falls below lower + eps, a see-saw when its value reaches upper - eps / 2. Instances open after all
stages have a gap between dimension 4 and level 3, as I3322 does; they are ranked by that gap.

--truth also solves every instance at both levels (not counted in the times) to check the
labels and to measure how often 1+AB is already exact. --no-walls is the baseline: the same
pipeline without the library.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

class Bounds:
    """Certified level bounds for batches of CG vectors (native kernel in threads, or NumPy)."""

    def __init__(self, sc, tol, threads):
        self.sc, self.tol, self.threads, self.ms, self.ipm = sc, tol, threads, {}, {}

    def __call__(self, lvl, cg, target=None, lower=False, chunk=8192):
        """Upper bounds, stopping at ``target`` where that is proven; or (lower, upper)."""
        from ..builder import objective_matrices
        from ..builder.objectives import cg_group_map
        from ..certify import certify_batch, certify_interval
        if lvl not in self.ms:
            from ..builder import build_moment_structure
            from ..solvers.ipm_native import make_ipm
            self.ms[lvl] = build_moment_structure(self.sc, lvl)
            self.ipm[lvl] = make_ipm(self.ms[lvl], self.tol, threads=self.threads)
        ms, ipm = self.ms[lvl], self.ipm[lvl]
        lo, up = np.empty(len(cg)), np.empty(len(cg))
        for s in range(0, len(cg), chunk):
            q = slice(s, s + chunk)
            C, off = objective_matrices(ms, cg[q])
            if hasattr(ipm, "solve_groups"):
                r = ipm.solve(C, off, target=None if target is None else target[q])
            else:
                r = ipm.solve(C, off)
            if lower:
                lo[q], up[q] = certify_interval(ms, C, cg[q] @ cg_group_map(ms), off, r.y, r.Y, ipm.G0, ipm.mu0,
                                                workers=self.threads)
            else:
                up[q] = certify_batch(ms, C, off, r.Y, workers=self.threads, chunk=256)["bound"]
        return (lo, up) if lower else up


def seeds(sc):
    """Known inequalities put at the front: I3322 and five relabelled copies, CHSH lifted to
    three blocks of settings, and a positivity facet. Returns (cg, names)."""
    from ..builder import i3322
    from ..screen.geometry import cg_to_corr, relabelling_group, static_walls
    from ..screen.library import corr_to_cg
    d0, d, _ = cg_to_corr(sc, i3322()[None])
    P = relabelling_group(sc)[[0, 700, 1500, 2300, 3100, 4500]]
    N, _ = static_walls(sc)
    D = np.concatenate([P @ d[0], N[[36, 60, 107]], N[:1]])
    off = np.concatenate([np.full(6, d0[0]), np.zeros(4)])
    return corr_to_cg(sc, off, D), ["i3322"] * 6 + ["chsh"] * 3 + ["positivity"]


def clopper_pearson(k, n, a=0.05):
    from scipy.stats import beta
    return [float(beta.ppf(a / 2, k, n - k + 1)) if k else 0.0,
            float(beta.ppf(1 - a / 2, k + 1, n - k)) if k < n else 1.0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", default="mixed", choices=["mixed", "full"])
    p.add_argument("--lam", type=float, default=0.25)
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--delta", type=float, default=1e-4)
    p.add_argument("--restarts", type=int, default=6)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--workers", type=int, default=None, help="threads (default: all cores)")
    p.add_argument("--K", default="64,256,1024")
    p.add_argument("--no-walls", action="store_true")
    p.add_argument("--truth", action="store_true")
    p.add_argument("--tol", type=float, default=1e-8)
    p.add_argument("--out", type=Path, default=Path("results/pasc27/atlas"))
    p.add_argument("--label", default="")
    args = p.parse_args(argv)
    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
    from ..solvers.reference import THREAD_ENV
    os.environ.update({k: "1" for k in THREAD_ENV})
    import jax
    jax.config.update("jax_enable_x64", True)
    from ..builder import I3322_SCENARIO as sc
    from ..builder import correlator_marginal_batch, deterministic_points, random_batch
    from ..certify.verified import gamma
    from ..screen.geometry import cg_to_corr
    from ..screen.library import Library, safe_sum_down, settle
    from ..screen.seesaw import seesaw_native, strategy_points

    s_cg, s_names = seeds(sc)
    cg = (correlator_marginal_batch(sc, args.n, args.lam, seed_base=args.seed) if args.family == "mixed"
          else random_batch(sc, args.n, seed_base=args.seed))
    cg = np.concatenate([s_cg, cg])
    N = len(cg)
    D = deterministic_points(sc)
    vals = cg @ D.T
    L = vals.max(1) - 4 * gamma(cg.shape[1] + 2) * np.abs(cg).sum(1)       # proven
    eps = args.delta * (vals.max(1) - vals.min(1))
    Ks = tuple(int(k) for k in args.K.split(","))
    args.workers = args.workers or os.cpu_count() or 1
    lib = Library.empty(sc, level="1+AB")
    bounds = Bounds(sc, args.tol, args.workers)
    for lvl in ("1+AB", "2", "1+AB+AAB+ABB", "3"):                           # start-up, not timed
        bounds(lvl, cg[:1])
    pool = None
    if not args.no_walls:                                                   # the wall LPs are Python
        pool = ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"))
        list(pool.map(abs, range(4 * args.workers)))
    d0, d, err = cg_to_corr(sc, cg)
    plans = {"seesaw": [(2, args.restarts, args.iters)], "seesaw+": [(2, 48, 200), (3, 48, 200), (4, 24, 200)],
             "seesaw++": [(2, 200, 1000), (3, 200, 1000), (4, 40, 600)]}
    seesaw_native(sc, d[:2])

    lo, up = L.copy(), np.full(N, np.inf)
    names_st = ["walls", "sdp_1AB", "seesaw", "sdp_2", "seesaw+", "sdp_3", "seesaw++"]
    stage = np.full(N, -1)                                                  # index into names_st
    t = {k: 0.0 for k in names_st + ["library"]}
    n_sdp = {"1+AB": 0, "2": 0, "1+AB+AAB+ABB": 0, "3": 0}
    curve = []

    def mark(ids, st):
        ok = (stage[ids] < 0) & (up[ids] - lo[ids] <= eps[ids])
        stage[ids[ok]] = names_st.index(st)
        return ids[stage[ids] < 0]

    def timed(key, f):
        t0 = time.perf_counter()
        r = f()
        t[key] += time.perf_counter() - t0
        return r

    def strategies(key, rest, found, seed):
        for dim, r, it in plans[key]:
            if len(rest) == 0:
                break

            def run():
                # good enough: within half of eps of the certified upper bound
                enough = up[rest] - 0.5 * eps[rest] - d0[rest]
                Psi, A, B, _ = seesaw_native(sc, d[rest], dim, r, it, seed=seed + dim, enough=enough,
                                             threads=args.workers)
                parts = [slice(q, q + 256) for q in range(0, len(rest), 256)]
                with ThreadPoolExecutor(args.workers) as ex:
                    y, e = zip(*ex.map(lambda q: strategy_points(Psi[q], A[q], B[q]), parts))
                return np.concatenate(y), np.concatenate(e)
            y, e = timed(key, run)
            v = (d[rest] * y).sum(1)
            m = np.abs(d[rest]).sum(1) * e + 4 * gamma(17) * (np.abs(d[rest]) * np.abs(y)).sum(1)
            q = safe_sum_down(d0[rest], v, -m, -err[rest])
            good = q > lo[rest] + eps[rest]
            lo[rest] = np.maximum(lo[rest], q)
            found.append((y[good], e[good]))
            rest = mark(rest, key)
        return rest

    def bound(lvl, key, rest):
        u = timed(key, lambda: bounds(lvl, cg[rest], lo[rest] + eps[rest]))
        up[rest] = np.minimum(up[rest], u)
        n_sdp[lvl] += len(rest)
        return mark(rest, key)

    start = time.perf_counter()
    for s in range(0, N, args.chunk):
        ids = np.arange(s, min(N, s + args.chunk))
        size = len(lib.b)
        if not args.no_walls:
            r = timed("walls", lambda: settle(lib, cg[ids], L[ids], eps[ids], Ks, pool=pool))
            lo[ids], up[ids] = np.maximum(lo[ids], r["lower"]), r["upper"]
        rest = mark(ids, "walls")
        walls = len(ids) - len(rest)
        found = []

        solved = rest
        if len(rest):
            rest = bound("1+AB", "sdp_1AB", rest)
        rest = strategies("seesaw", rest, found, s)
        if len(rest):
            rest = bound("2", "sdp_2", rest)
        if not args.no_walls and len(solved):
            def grow():
                lib.add_cuts(cg[solved], up[solved])
                for y, e in found:
                    if len(e):
                        lib.add_points(y, e)
            timed("library", grow)
        curve.append({"start": int(s), "library": size, "n": len(ids), "walls": walls,
                      "open": int(len(rest))})
    rest = strategies("seesaw+", np.flatnonzero(stage < 0), [], N)           # one pass at the end
    after_level2 = len(rest)
    for lvl in ("1+AB+AAB+ABB", "3"):
        if len(rest):
            rest = bound(lvl, "sdp_3", rest)
    strategies("seesaw++", rest, [], N + 1)
    wall = time.perf_counter() - start

    rnd = np.arange(N) >= len(s_names)
    n = int(rnd.sum())
    frac = lambda m: {"value": float(m[rnd].mean()), "ci95": clopper_pearson(int(m[rnd].sum()), n)}
    out = {"family": args.family, "lam": args.lam if args.family == "mixed" else None, "n": n,
           "delta": args.delta, "walls": not args.no_walls, "wall_s": wall,
           "seconds_per_certified_value": wall / N, "stage_s": t, "sdps": n_sdp,
           "sdps_avoided_vs_solving_1AB_for_all": 1 - n_sdp["1+AB"] / N,
           "fraction_quantum_advantage": frac(lo > L + eps),
           "fraction_advantage_excluded": frac(up <= L + eps),
           "fraction_settled": {k: frac(stage == j) for j, k in enumerate(names_st)},
           "fraction_quantum_value_certified": frac(stage >= 0), "fraction_open": frac(stage < 0),
           "open_after_level2_including_seeds": after_level2,
           "curve": curve}
    if args.truth:
        l1, u1 = bounds("1+AB", cg, lower=True)
        l2, u2 = bounds("2", cg, lower=True)
        out["truth"] = {
            # an explicit strategy above a certified bound, or levels out of order: impossible
            "contradictions": int((lo > u2).sum() + (lo > up).sum() + (l2 > u1).sum() + (up < L).sum()),
            # "no advantage" from a bound up to level 2 needs the level-2 value to agree
            "wrong_no_advantage_labels": int(((up <= L + eps) & (l2 > L + eps)
                                              & (stage < names_st.index("sdp_3")) & (stage >= 0)).sum()),
            # not an error: level 2 exceeds the local bound, level 3 proves that no quantum value does
            "level2_suggests_advantage_level3_excludes_it": int(((up <= L + eps) & (l2 > L + eps)).sum()),
            "level2_interval_max": float(((u2 - l2) / eps * args.delta).max()),
            "fraction_1AB_exact": frac(l1 - u2 <= eps), "fraction_1AB_not_exact": frac(l1 - u2 > eps)}
    if pool is not None:
        pool.shutdown()
    rel = (up - lo) / (vals.max(1) - vals.min(1))
    order = [i for i in np.argsort(-np.where(stage < 0, rel, 0)) if stage[i] < 0]
    names = s_names + [f"random{i}" for i in range(n)]
    out["open_ranked"] = [{"name": names[i], "gap": float(up[i] - lo[i]), "relative_gap": float(rel[i]),
                           "lower": float(lo[i]), "upper": float(up[i]), "cg": cg[i].tolist()}
                          for i in order[:25]]
    out["seeds"] = [{"name": names[i], "stage": names_st[stage[i]] if stage[i] >= 0 else "open", "lower": float(lo[i]),
                     "upper": float(up[i])} for i in range(len(s_names))]
    label = args.label or (f"{args.family}{args.lam if args.family == 'mixed' else ''}_n{args.n}"
                           + ("_nowalls" if args.no_walls else ""))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{label}.json").write_text(json.dumps(out, indent=1) + "\n")
    np.savez_compressed(args.out / f"{label}.npz", lower=lo, upper=up, local=L, eps=eps, stage=stage)
    print(json.dumps({k: v for k, v in out.items() if k not in ("open_ranked", "curve", "seeds")}, indent=1))
    print("curve:", [(c["library"], round(c["walls"] / c["n"], 3)) for c in curve])
    print("seeds:", [(x["name"], x["stage"], round(x["upper"] - x["lower"], 6)) for x in out["seeds"]])
    print("open:", [(x["name"], f"{x['relative_gap']:.1e}") for x in out["open_ranked"][:12]])
    return out


if __name__ == "__main__":
    main()
