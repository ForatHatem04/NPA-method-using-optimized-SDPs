r"""The (3,3,2,2) atlas: certified quantum values of random Bell expressions.

    python -m batchnpa.bench.atlas --family mixed --lam 0.25 --n 65536 --chunk 16384 --no-walls

Every instance ends with a proven interval [lower, upper] for its *quantum* value. Lower ends come from the
best deterministic point or an explicit strategy (screen.seesaw, screen.chain), upper ends from a closed
form (screen.flow), the certified SDP bounds of growing NPA levels, or walls. An instance is settled when
upper - lower <= delta (L - L_min), compared with outward rounding (certify.decide). Stages:

  walls       no-signalling and Tsirelson rows and stored results, no SDP (off with --no-walls);
  closed_form the dual certificate that exists when no no-signalling box beats the local bound;
  predicted   the dual matrix of level 1+AB guessed by regression and then certified (screen.dual_predict):
              settles most of the instances for which 1+AB would only prove the local value;
  sdp_1AB     certified 1+AB bound (n = 16): settles every other instance without an advantage;
  seesaw      a few qubit restarts for the instances that may have one;
  sdp_2       certified level-2 bound (n = 28);
  seesaw+     many qubit restarts for what is still open (one pass at the end, like all stages below);
  sdp_52      certified bound at 1+AB+AAB+ABB (n = 52);
  search      a few random qutrit starts, then strategies of local dimension 8 and 12 grown from the I3322
              chain, and after sdp_3 more of both, up to dimension 40;
  sdp_3       certified level-3 bound (n = 88);
  sdp_124     certified bound at 3+AABB (n = 124);
  search+     the same searches against that bound, with many more starts, and random starts in
              dimension 3 and 4.

``--schedule round2`` is the same without the predicted stage. ``--schedule round1`` is the pipeline of the first million-row runs (no closed form, random starts in
dimension 3 and 4 before n = 52, no chains), ``--no-closed-form`` only removes that stage.

Every stage stops an instance as soon as its proof suffices: an SDP when its certified bound falls below
lower + eps, a strategy search when its value reaches upper - eps / 2. That internal test only requests a
certificate; the decision uses the certified numbers. Random starts depend on the seed of the instance, the
stage and the restart, so results do not depend on chunks, order or threads. The known inequalities in
``seeds`` run as a batch of their own and are reported and timed separately.

--truth also solves every instance at levels 1+AB and 2 (not counted in the times) to check the labels and
to measure how often 1+AB already agrees with level 2.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

STAGES = ["walls", "closed_form", "predicted", "sdp_1AB", "seesaw", "sdp_2", "seesaw+", "sdp_52", "search", "sdp_3",
          "search+", "sdp_124", "seesaw++"]
LEVELS = {"sdp_1AB": "1+AB", "sdp_2": "2", "sdp_52": "1+AB+AAB+ABB", "sdp_3": "3", "sdp_124": "3+AABB"}
#: random-start searches: (local dimension, restarts, iterations)
QUBITS, QUTRITS, MIXED = [(2, 48, 200)], [(3, 16, 100)], [(3, 48, 200), (4, 24, 200)]
LAST = [(2, 200, 1000), (3, 200, 1000), (4, 40, 600)]


class Bounds:
    """Certified level bounds for batches of CG vectors (native kernel in threads, or NumPy)."""

    def __init__(self, sc, tol, threads):
        self.sc, self.tol, self.threads, self.ms, self.ipm = sc, tol, threads, {}, {}

    def __call__(self, lvl, cg, target=None, lower=False, chunk=8192):
        """Upper bounds, stopping at ``target`` where that is proven; or (lower, upper)."""
        from ..builder import objective_matrices
        from ..builder.objectives import cg_group_map
        from ..certify import certified_upper, certify_interval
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
                up[q] = certified_upper(ms, C, off, r.Y, workers=self.threads)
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


class Pipeline:
    """One batch of objectives with its bounds; the stages are methods that take and return open ids."""

    def __init__(self, sc, cg, ids, bounds, args, lib=None, pool=None):
        from ..builder import deterministic_points
        from ..certify.decide import local_range
        from ..screen.geometry import cg_to_corr
        self.sc, self.cg, self.ids, self.bounds, self.args = sc, cg, np.asarray(ids, np.uint64), bounds, args
        self.lib, self.pool, self.threads = lib, pool, args.workers
        self.rng = local_range(cg, deterministic_points(sc), args.delta)
        self.d0, self.d, _ = cg_to_corr(sc, cg)
        N = len(cg)
        self.lo, self.up = self.rng.lo.copy(), np.full(N, np.inf)
        self.stage = np.full(N, -1, np.int8)              # index into STAGES of the stage that settled it
        self.up_from = np.full(N, -1, np.int8)            # stage of the best upper bound
        self.lo_dim = np.ones(N, np.int16)                # local dimension of the best strategy, 1: local
        self.t = {k: 0.0 for k in STAGES + ["library"]}
        self.calls = {k: 0 for k in STAGES}
        self.found = []

    def timed(self, key, f):
        t0 = time.perf_counter()
        r = f()
        self.t[key] += time.perf_counter() - t0
        return r

    def mark(self, i, key):
        ok = (self.stage[i] < 0) & self.rng[i].settled(self.lo[i], self.up[i])
        self.stage[i[ok]] = STAGES.index(key)
        return i[self.stage[i] < 0]

    def better_upper(self, i, u, key):
        j = u < self.up[i]
        self.up[i[j]], self.up_from[i[j]] = u[j], STAGES.index(key)

    def better_lower(self, i, v, dim):
        j = v > self.lo[i]
        self.lo[i[j]], self.lo_dim[i[j]] = v[j], dim

    def closed_form(self, i):
        from ..screen import flow
        if len(i):
            self.better_upper(i, self.timed("closed_form", lambda: flow.upper(self.cg[i], self.threads)), "closed_form")
            self.calls["closed_form"] += len(i)
        return self.mark(i, "closed_form")

    def predicted(self, i):
        from ..screen import dual_predict
        if len(i):
            self.better_upper(i, self.timed("predicted", lambda: dual_predict.upper(self.cg[i], self.threads)), "predicted")
            self.calls["predicted"] += len(i)
        return self.mark(i, "predicted")

    def sdp(self, i, key):
        if len(i):
            u = self.timed(key, lambda: self.bounds(LEVELS[key], self.cg[i], self.lo[i] + self.rng.eps_lo[i]))
            self.better_upper(i, u, key)
            self.calls[key] += len(i)
        return self.mark(i, key)

    def enough(self, i):
        """Good enough for a strategy: within half the tolerance of the proven upper bound."""
        return self.up[i] - 0.5 * self.rng.eps_lo[i]

    def random_starts(self, i, key, plan, phase):
        from concurrent.futures import ThreadPoolExecutor
        from ..screen.seesaw import proven_lower, seesaw_native
        for dim, restarts, iters in plan:
            if len(i) == 0:
                break

            def run():
                Psi, A, B, _ = seesaw_native(self.sc, self.d[i], dim, restarts, iters, seed=101 * phase + dim,
                                             enough=self.enough(i) - self.d0[i], threads=self.threads, ids=self.ids[i])
                parts = [slice(q, q + 256) for q in range(0, len(i), 256)]
                with ThreadPoolExecutor(self.threads) as ex:
                    r = list(ex.map(lambda q: proven_lower(self.sc, self.cg[i[q]], Psi[q], A[q], B[q]), parts))
                return tuple(np.concatenate(x) for x in zip(*r))
            v, y, e = self.timed(key, run)
            good = v > self.lo[i] + self.rng.eps_hi[i]
            if self.lib is not None:
                self.found.append((y[good], e[good]))
            self.better_lower(i, v, dim)
            self.calls[key] += len(i)
            i = self.mark(i, key)
        return i

    def chains(self, i, key, plan):
        from ..screen.chain import chain_search
        for dim, ranks, sweeps, moving in plan:
            if len(i) == 0:
                break
            v = self.timed(key, lambda: chain_search(self.cg[i], dim, ranks, sweeps, moving, self.enough(i),
                                                     self.threads)[0])
            self.better_lower(i, v, dim)
            self.calls[key] += len(i)
            i = self.mark(i, key)
        return i

    def run(self, chunk):
        from ..screen.chain import FIRST, LONG, SCHEDULE
        from ..screen.library import settle
        a, new = self.args, self.args.schedule != "round1"
        curve, start = [], time.perf_counter()
        for s in range(0, len(self.cg), chunk):
            i = np.arange(s, min(len(self.cg), s + chunk))
            n, size = len(i), 0 if self.lib is None else len(self.lib.b)
            if self.lib is not None:
                r = self.timed("walls", lambda: settle(self.lib, self.cg[i], self.rng.lo[i], self.rng.eps_lo[i],
                                                       tuple(int(k) for k in a.K.split(",")), pool=self.pool))
                self.better_lower(i, r["lower"], 0)
                self.better_upper(i, r["upper"], "walls")
                i = self.mark(i, "walls")
            walls = n - len(i)
            if new and not a.no_closed_form:
                i = self.closed_form(i)
            if a.schedule == "round3":
                i = self.predicted(i)
            solved, self.found = i, []
            i = self.sdp(i, "sdp_1AB")
            i = self.random_starts(i, "seesaw", [(2, a.restarts, a.iters)], 0)
            i = self.sdp(i, "sdp_2")
            if self.lib is not None and len(solved):
                def grow():
                    self.lib.add_cuts(self.cg[solved], self.up[solved])
                    for y, e in self.found:
                        if len(e):
                            self.lib.add_points(y, e)
                self.timed("library", grow)
            curve.append({"start": int(s), "library": size, "n": n, "walls": walls, "open": int(len(i))})
        i = self.random_starts(np.flatnonzero(self.stage < 0), "seesaw+", QUBITS if new else QUBITS + MIXED, 1)
        after2 = len(i)
        i = self.sdp(i, "sdp_52")
        if new:
            i = self.random_starts(i, "search", QUTRITS, 2)
            i = self.chains(i, "search", FIRST)
            i = self.sdp(i, "sdp_3")
            i = self.chains(i, "search", SCHEDULE[:1])
            i = self.random_starts(i, "search", QUTRITS, 3)
            i = self.chains(i, "search", SCHEDULE[1:])
            i = self.sdp(i, "sdp_124")                       # the bound costs less than a long search
            i = self.chains(i, "search+", SCHEDULE + LONG)
            i = self.random_starts(i, "search+", MIXED, 4)
        else:
            i = self.sdp(i, "sdp_3")
        i = self.random_starts(i, "seesaw++", LAST, 3)
        return {"wall_s": time.perf_counter() - start, "open_after_level2": after2, "curve": curve}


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
    p.add_argument("--schedule", default="round3", choices=["round3", "round2", "round1"])
    p.add_argument("--no-closed-form", action="store_true")
    p.add_argument("--K", default="64,256,1024", help="wall LP sizes")
    p.add_argument("--no-walls", action="store_true")
    p.add_argument("--truth", action="store_true")
    p.add_argument("--tol", type=float, default=1e-8)
    p.add_argument("--repeats", type=int, default=1, help="run the pipeline this often; the times are the median run")
    p.add_argument("--against", choices=["round2", "round1"], help="also run this schedule on the same objectives, alternating "
                   "the order, once per repeat; adds both times and the comparison of all intervals to the output")
    p.add_argument("--out", type=Path, default=Path("results/pasc27/atlas"))
    p.add_argument("--label", default="")
    args = p.parse_args(argv)
    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor
    from ..solvers.reference import THREAD_ENV
    os.environ.update({k: "1" for k in THREAD_ENV})
    from ..builder import I3322_SCENARIO as sc
    from ..builder import correlator_marginal_batch, random_batch
    from ..certify.decide import compare
    from ..screen.geometry import cg_to_corr
    from ..screen.library import Library
    from ..screen.seesaw import seesaw_native
    if not args.no_walls:                                                   # the wall ranking runs in JAX
        import jax
        jax.config.update("jax_enable_x64", True)

    clock = [time.perf_counter()]
    s_cg, s_names = seeds(sc)
    cg = (correlator_marginal_batch(sc, args.n, args.lam, seed_base=args.seed) if args.family == "mixed"
          else random_batch(sc, args.n, seed_base=args.seed))
    clock.append(time.perf_counter())
    args.workers = args.workers or os.cpu_count() or 1
    bounds = Bounds(sc, args.tol, args.workers)
    for lvl in LEVELS.values():                                             # start-up, reported on its own
        if lvl != "3+AABB":
            bounds(lvl, cg[:1])
    seesaw_native(sc, cg_to_corr(sc, cg[:2])[1])
    if args.schedule == "round3":
        from ..screen import dual_predict
        dual_predict.upper(cg[:64], args.workers)
    pool = None
    if not args.no_walls:                                                   # the wall LPs are Python
        pool = ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"))
        list(pool.map(abs, range(4 * args.workers)))
    clock.append(time.perf_counter())
    runs, other = [], []

    def once(a):
        t0 = time.perf_counter()
        P = Pipeline(sc, cg, args.seed + np.arange(args.n), bounds, a, None if args.no_walls else Library.empty(sc, level="1+AB"), pool)
        r = P.run(args.chunk)
        r["with_set_up_s"] = time.perf_counter() - t0
        return P, r
    for k in range(max(1, args.repeats)):
        plan = [(runs, args)] + ([(other, argparse.Namespace(**{**vars(args), "schedule": args.against}))] if args.against else [])
        for where, a in plan if k % 2 == 0 else plan[::-1]:
            where.append(once(a))
    walls = [r["wall_s"] for _, r in runs]
    P, res = runs[int(np.argsort(walls)[(len(walls) - 1) // 2])]
    K = Pipeline(sc, s_cg, 2 ** 48 + np.arange(len(s_cg)), bounds, args)    # the known inequalities
    known = K.run(len(s_cg))
    if pool is not None:
        pool.shutdown()

    n = args.n
    frac = lambda m: {"value": float(m.mean()), "count": int(m.sum()), "ci95": clopper_pearson(int(m.sum()), n)}
    label = P.rng.advantage(P.lo, P.up)
    rel = (P.up - P.lo) / (P.rng.eps_lo / args.delta)
    out = {"family": args.family, "lam": args.lam if args.family == "mixed" else None, "n": n, "seed": args.seed,
           "delta": args.delta, "tol": args.tol, "chunk": args.chunk, "threads": args.workers, "walls": not args.no_walls,
           "schedule": args.schedule, "closed_form": args.schedule != "round1" and not args.no_closed_form,
           "wall_s": res["wall_s"], "wall_s_all_runs": walls, "seconds_per_certified_value": res["wall_s"] / n,
           "not_in_wall_s": {"generate_objectives": clock[1] - clock[0], "start_up": clock[2] - clock[1],
                             "known_inequalities": known["wall_s"]},
           "stage_s": P.t, "instances_per_stage": P.calls,
           "sdps": {LEVELS[k]: P.calls[k] for k in LEVELS},
           "fraction_quantum_advantage": frac(label == 1), "fraction_advantage_excluded": frac(label == -1),
           "fraction_advantage_undecided": frac(label == 0),
           "fraction_settled": {k: frac(P.stage == j) for j, k in enumerate(STAGES)},
           "fraction_quantum_value_certified": frac(P.stage >= 0), "fraction_open": frac(P.stage < 0),
           "contradictions": int((P.lo > P.up).sum()), "largest_relative_width_settled": float(rel[P.stage >= 0].max()),
           "best_upper_from": {k: int((P.up_from == j).sum()) for j, k in enumerate(STAGES)},
           "strategy_dimension": {int(k): int(v) for k, v in zip(*np.unique(P.lo_dim, return_counts=True))},
           "open_after_level2": res["open_after_level2"], "curve": res["curve"]}
    if args.against:
        Q = other[0][0]
        out["paired"] = {"schedule": args.against, "wall_s": [r["wall_s"] for _, r in other],
                         "ratios": [b["wall_s"] / a["wall_s"] for (_, a), (_, b) in zip(runs, other)],
                         "ratios_with_set_up": [b["with_set_up_s"] / a["with_set_up_s"] for (_, a), (_, b) in zip(runs, other)],
                         "stage_s": Q.t, "open": int((Q.stage < 0).sum()),
                         "disjoint_intervals": int(((P.lo > Q.up) | (Q.lo > P.up)).sum()),
                         "different_advantage_labels": int((P.rng.advantage(P.lo, P.up) != Q.rng.advantage(Q.lo, Q.up)).sum()),
                         "different_strategy_dimensions": int((P.lo_dim != Q.lo_dim).sum())}
    if args.truth:
        l1, u1 = bounds("1+AB", cg, lower=True)
        l2, u2 = bounds("2", cg, lower=True)
        same = compare(l1, u1, l2, u2, P.rng)
        beyond = np.isin(P.up_from, [STAGES.index(k) for k in ("sdp_52", "sdp_3", "sdp_124")])
        out["truth"] = {
            # an explicit strategy above a certified bound, or levels out of order: impossible
            "contradictions": int((P.lo > u2).sum() + (P.lo > P.up).sum() + (l2 > u1).sum() + (P.up < P.rng.lo).sum()),
            # "no advantage" from a bound up to level 2 needs the level-2 value to agree
            "wrong_no_advantage_labels": int(((label == -1) & (l2 > P.rng.hi + P.rng.eps_hi) & ~beyond).sum()),
            # not an error: level 2 exceeds the local bound, a higher level proves that no quantum value does
            "level2_suggests_advantage_higher_level_excludes_it":
                int(((label == -1) & (l2 > P.rng.hi + P.rng.eps_hi)).sum()),
            "level2_interval_max": float(((u2 - l2) / P.rng.eps_lo * args.delta).max()),
            "1AB_equals_level2_within_delta": frac(same == -1), "1AB_above_level2_by_delta": frac(same == 1),
            "1AB_against_level2_undecided": frac(same == 0)}
    order = [i for i in np.argsort(-np.where(P.stage < 0, rel, 0)) if P.stage[i] < 0]
    out["open_ranked"] = [{"name": f"random{args.seed + i}", "gap": float(P.up[i] - P.lo[i]), "relative_gap": float(rel[i]),
                           "lower": float(P.lo[i]), "upper": float(P.up[i]), "upper_from": STAGES[P.up_from[i]],
                           "cg": cg[i].tolist()} for i in order]
    out["seeds"] = [{"name": s_names[i], "stage": STAGES[K.stage[i]] if K.stage[i] >= 0 else "open", "lower": float(K.lo[i]),
                     "upper": float(K.up[i]), "upper_from": STAGES[K.up_from[i]], "strategy_dimension": int(K.lo_dim[i])}
                    for i in range(len(s_names))]
    name = args.label or (f"{args.family}{args.lam if args.family == 'mixed' else ''}_n{args.n}"
                          + ("_nowalls" if args.no_walls else ""))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n")
    np.savez_compressed(args.out / f"{name}.npz", lower=P.lo, upper=P.up, local=P.rng.lo, eps=P.rng.eps_lo, stage=P.stage,
                        upper_from=P.up_from, strategy_dimension=P.lo_dim, stages=np.array(STAGES), seed=args.seed)
    print(json.dumps({k: v for k, v in out.items() if k not in ("open_ranked", "curve", "seeds")}, indent=1))
    if not args.no_walls:
        print("curve:", [(c["library"], round(c["walls"] / c["n"], 3)) for c in res["curve"]])
    print("seeds:", [(x["name"], x["stage"], round(x["upper"] - x["lower"], 6)) for x in out["seeds"]])
    print("open:", len(order), [(x["name"], f"{x['relative_gap']:.1e}") for x in out["open_ranked"][:12]])
    return out


if __name__ == "__main__":
    main()
