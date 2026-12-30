"""NPA hierarchy census: certified bounds for many random Bell inequalities.

    python -m batchnpa.bench.census --scenario 3322 --n 100000 --chunk 4096 --log --label t4-census

Pipeline per chunk of random inequalities (instance i uses seed base + i):

  local bound L (exact, by enumerating deterministic strategies)
  stage "screen": level 1, FP16 polynomial projection, fixed 300 iterations
  stage "L1"    : level 1,    FP32, to tolerance
  stage "L1+AB" : level 1+AB, FP32, to tolerance
  stage "L2"    : level 2,    FP32, to tolerance
  stage "L1+AB+AAB+ABB": the next level (n = 52 for 3322, 89 for CGLMP3), FP32
  stage "polish": last level, tight tolerance, still-undecided borderline instances only:
                  an interior-point solver on CPU processes (--polish-solver, default
                  MOSEK; its dual is certified like an ADMM dual) or FP64 ADMM (admm)

Each stage runs only on instances still *undecided*. An instance is settled
when its certified upper bound b satisfies b <= L + delta, which certifies that
any quantum violation is below delta. Here delta = delta_rel * (L - L_min), with
L_min the minimum over deterministic strategies, so delta is relative to the
inequality's own local range. Higher NPA levels only lower the bound, so a
settled instance needs no further stages. Instances still undecided after the
last stage are candidate violations; for them we keep the certified bound at
every level (hierarchy gaps). The FP64 polish stage settles instances whose
quantum value equals the local bound but whose FP32 bound sat just above it.

Walls (--walls, binary outcomes only): every certified bound of an earlier chunk
is a valid inequality ("wall") for the deepest level, because the NPA sets are
nested. Before its stages run, each chunk is screened against the walls of the
chunks already finished (batchnpa.screen.library: orbit-index ranking in JAX, then
the transfer LPs on --wall-workers processes). Screening runs in the background
thread that prepares the chunk, so it overlaps the device solve of the previous
chunk; an instance it settles (bound <= L + delta) skips every stage. Chunk j is
screened against the walls of chunks <= j - 2 (j - 1 is still being solved), at most
--walls-max walls.

In-place escalation (--escalate inplace, PASC27 Phase 5): the 1+AB stage runs as a
masked solve on the level-2 template (rows of 1+AB only), and the instances it leaves
undecided go on to level 2 in the same template by flipping their mask bits, warm
started from their 1+AB iterate (new entries from the equality groups or Gamma0 = I,
new dual entries 0; --escalate-rho reset or keep). The default is the staged pipeline.

Families: "full" (Gaussian coefficients on the full probability table) or
"mixed" (correlators + lam x marginals, binary outcomes; lam = 0 is XOR games).
Every stage uses compaction with --slots device slots.

Early stop (--cert-every, default 500): within a stage, active instances are
certified every N iterations on CPU threads, and an instance stops as soon as its
certified bound is <= L + delta (it is settled; no need to reach the residual
tolerance). The bound recorded is recomputed from the final state; in the rare
case it is no longer <= L + delta, the instance simply goes on to the next stage.

Results: per-instance arrays in results/census_<label>.npz (git-ignored), and a
summary (fractions settled per stage, time per stage, gap statistics) in the
run log.

Overlap and robustness: each stage certifies finished instances on CPU threads
while the device keeps solving (BatchedADMM.solve_certify); the next chunk of
inequalities is generated in a background thread while the current one is
solved; after every chunk a checkpoint is written, and --resume continues from
it (e.g. after a Kaggle/Slurm time limit).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import numpy as np

SCEN = {"3322": (3, 3, 2, 2), "cglmp3": (2, 2, 3, 3), "chsh": (2, 2, 2, 2)}


def _bucket(B: int, minimum: int = 16) -> int:
    """Next power of two >= B: a few compiled batch sizes instead of one per size."""
    return max(minimum, 1 << (B - 1).bit_length())


class StageRunner:
    def __init__(self, sc, dtype, devices=None):
        self.sc, self.dtype, self.devices = sc, dtype, devices
        self._ms, self._solvers, self._pools = {}, {}, {}

    def run_ipm(self, name, level, cg, solver, tol, workers):
        """Solve every instance with an interior-point solver on `workers` single-threaded
        processes (one parameterized CVXPY model each) and certify its dual in FP64,
        exactly like an ADMM dual: the bound is valid whatever the solver returns. An
        instance whose solve fails gets bound +inf (it stays undecided)."""
        from ..builder import objective_matrices
        from ..certify.bounds import certify_batch
        from ..solvers.reference import _pool_solve, process_pool

        ms = self.ms(level)
        C, off = objective_matrices(ms, cg)
        B = len(cg)
        compile_s = 0.0
        key = (level, solver, tol)
        if key not in self._pools:
            self._pools[key], compile_s, _ = process_pool(ms, workers, solver, tol)
        pool = self._pools[key]
        t0 = time.perf_counter()
        futs = [pool.submit(_pool_solve, [(i, C[i], float(off[i]))]) for i in range(B)]
        rows = [r for f in futs for r in f.result()]
        solve_s = time.perf_counter() - t0
        Y = np.full((B, ms.n, ms.n), np.nan)
        for r in rows:
            if r[6] is not None and np.isfinite(r[6]).all():
                Y[r[0]] = r[6]
        good = np.isfinite(Y).all((1, 2))
        bound = np.full(B, np.inf)
        t1 = time.perf_counter()
        if good.any():
            bound[good] = certify_batch(ms, C[good], off[good], Y[good])["bound"]
        return {"bound": bound, "iters": np.zeros(B, np.int32), "converged": good,
                "cert_stopped": 0, "failed": int((~good).sum()),
                "solve_s": solve_s, "compile_s": compile_s,
                "certify_s": time.perf_counter() - t1, "padded_to": 0}

    def close(self):
        for p in self._pools.values():
            p.shutdown()
        self._pools.clear()

    def ms(self, level):
        from ..builder import build_moment_structure
        if level not in self._ms:
            self._ms[level] = build_moment_structure(self.sc, level)
        return self._ms[level]

    def run(self, name, level, st, cg, workers=None, dtype=None, target=None,
            template=None, mask=None, init=None):
        """One ADMM stage. With `template` (a level containing `level`), the stage runs as a
        masked solve on the template's moment structure with row sets `mask` (B, n), warm
        started from `init` if given, and the result carries the final solver state
        ("state") for in-place escalation."""
        import jax.numpy as jnp
        from ..builder import objective_matrices
        from ..solvers.admm_jax import BatchedADMM

        masked = template is not None
        ms = self.ms(template if masked else level)
        C, off = objective_matrices(ms, cg)
        B = len(cg)
        P = _bucket(B)
        if P > B:  # pad with copies of instance 0; discarded afterwards
            pad = lambda a: np.concatenate([a, np.repeat(a[:1], P - B, 0)])
            C, off = pad(C), pad(off)
            if target is not None:
                target = pad(target)
            if mask is not None:
                mask = pad(mask)
            if init is not None:
                init = {k: pad(v) for k, v in init.items()}
        dtype = dtype or self.dtype
        key = (name, template if masked else level, dtype, masked)
        if key not in self._solvers:
            self._solvers[key] = BatchedADMM(ms, st, dtype=getattr(jnp, dtype),
                                             devices=self.devices, masked=masked)
        res, cert, timing = self._solvers[key].solve_certify(C, off, workers=workers, target=target,
                                                             mask=mask, init=init)
        r = {"bound": cert["bound"][:B], "iters": res.iters[:B], "converged": res.converged[:B],
             "cert_stopped": int(res.stopped_early[:B].sum()),
             "solve_s": res.solve_time, "compile_s": res.compile_time,
             "certify_s": timing["tail_s"],  # certification time NOT hidden behind the solve
             "padded_to": P}
        if masked:
            r["state"] = {"X": res.X[:B], "Z": res.Z[:B], "U": res.U[:B], "rho": res.rho[:B]}
            r["rho0"] = self._solvers[key].settings.rho0
        return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", default="3322", choices=sorted(SCEN))
    p.add_argument("--n", type=int, default=4096, help="number of random inequalities")
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--levels", default="1,1+AB,2,1+AB+AAB+ABB",
                   help="stages in order; the last (higher) level runs only on still-undecided instances")
    p.add_argument("--no-screen", action="store_true", help="skip the FP16 screening stage")
    p.add_argument("--screen-iters", type=int, default=300)
    p.add_argument("--projection", default="poly-single", choices=["eigh", "poly-single"])
    p.add_argument("--family", default="full", choices=["full", "mixed"])
    p.add_argument("--lam", type=float, default=0.5, help="marginal strength for --family mixed")
    p.add_argument("--slots", type=int, default=1024, help="device slots per stage (compaction)")
    p.add_argument("--no-polish", action="store_true", help="skip the final FP64 stage")
    p.add_argument("--polish-tol", type=float, default=1e-9)
    p.add_argument("--polish-margin", type=float, default=1e-2,
                   help="polish only undecided instances with bound - L <= margin * local range")
    p.add_argument("--polish-solver", default="MOSEK", choices=["admm", "MOSEK", "CLARABEL", "SCS"],
                   help="polish stage: FP64 ADMM on the devices, or an interior-point solver on "
                        "--polish-workers CPU processes (its dual goes through the same certificate)")
    p.add_argument("--polish-workers", type=int, default=None,
                   help="processes for an interior-point polish (default: usable cores)")
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--delta-rel", type=float, default=1e-4,
                   help="settle if bound <= L + delta_rel * local range")
    p.add_argument("--cert-every", type=int, default=500,
                   help="stop an instance as soon as its certified bound settles it (bound <= "
                        "L + delta), checked every N iterations; 0 = off (run to tolerance)")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--out", default=None, help="npz path (default results/census_<label>.npz)")
    p.add_argument("--devices", default="1",
                   help="split each batch over devices: 1, all, or a count (GPUs, or CPU devices)")
    p.add_argument("--cpu-devices", default=None,
                   help="expose the CPU as N JAX devices ('auto' = usable cores); use with --devices all")
    p.add_argument("--walls", action="store_true",
                   help="screen each chunk against the certified bounds of earlier chunks first")
    p.add_argument("--walls-max", type=int, default=16384, help="largest wall library")
    p.add_argument("--wall-workers", type=int, default=4, help="processes for the wall LPs")
    p.add_argument("--wall-K", default="64,256,1024", help="cut counts of the LP cascade")
    p.add_argument("--escalate", default="staged", choices=["staged", "inplace"],
                   help="inplace: run the 1+AB stage as a mask on the level-2 template and move "
                        "its undecided instances to level 2 by flipping mask bits, keeping their "
                        "iterate (needs consecutive levels 1+AB,2)")
    p.add_argument("--escalate-rho", default="reset", choices=["reset", "keep"],
                   help="inplace escalation: reset rho (dual kept) or keep each instance's rho")
    p.add_argument("--resume", action="store_true",
                   help="continue from the checkpoint of an interrupted run with the same settings")
    p.add_argument("--log", nargs="?", const="", default=None, metavar="PATH")
    p.add_argument("--label", default="")
    args = p.parse_args(argv)

    if args.cpu_devices:
        from ..parallel.devices import configure_cpu_devices
        configure_cpu_devices(args.cpu_devices)
    import jax
    jax.config.update("jax_enable_x64", True)  # FP64 polish stage; FP32 stages stay FP32
    from ..builder import Scenario, correlator_marginal_batch, deterministic_points, random_batch
    from ..solvers import ADMMSettings
    from .runlog import append_run

    sc = Scenario(*SCEN[args.scenario])
    levels = args.levels.split(",")
    inplace = args.escalate == "inplace"
    if inplace:
        if "1+AB" not in levels or levels[levels.index("1+AB") + 1:levels.index("1+AB") + 2] != ["2"]:
            raise SystemExit("--escalate inplace needs consecutive levels 1+AB,2")
        if args.resume:
            raise SystemExit("--escalate inplace does not support --resume")
    cev = args.cert_every or None
    screen_st = ADMMSettings(tol=args.tol, max_iter=args.screen_iters, slots=args.slots, cert_every=cev,
                             psd_projection="poly-half", poly_dtype="float16")
    refine_st = ADMMSettings(tol=args.tol, max_iter=args.max_iter, psd_projection=args.projection,
                             slots=args.slots, cert_every=cev,
                             matmul_precision="highest" if args.projection != "eigh" else None)
    stages = ([] if args.no_screen else [("screen", levels[0], screen_st)])
    stages += [(f"L{lvl}", lvl, refine_st) for lvl in levels]
    polish_st = ADMMSettings(tol=args.polish_tol, max_iter=100000, slots=args.slots, cert_every=cev)
    if not args.no_polish:
        stages.append(("polish", levels[-1], polish_st))
    stage_dtype = {"polish": "float64"}
    polish_workers = args.polish_workers or (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
    names = (["walls"] if args.walls else []) + [s[0] for s in stages]
    lib = pool = None
    if args.walls:
        if args.scenario == "cglmp3":
            raise SystemExit("--walls needs binary outcomes (3322, chsh)")
        from concurrent.futures import ProcessPoolExecutor
        from ..screen.library import Library, screen
        lib = Library.empty(Scenario(*SCEN[args.scenario]))
        pool = ProcessPoolExecutor(args.wall_workers) if args.wall_workers > 0 else None
        wall_Ks = tuple(int(k) for k in args.wall_K.split(","))

    from ..parallel.devices import batch_devices
    runner = StageRunner(sc, "float32", devices=batch_devices(args.devices))
    D = deterministic_points(sc)
    N = args.n
    out = {k: np.full(N, np.nan) for k in ["local", "local_min"] + [f"bound_{n}" for n in names]}
    iters = {n: np.zeros(N, np.int32) for n in names}
    settled_at = np.full(N, -1, np.int16)   # index into names; -1 = undecided after last stage
    stats = {n: {"instances": 0, "settled": 0, "solve_s": 0.0, "certify_s": 0.0, "compile_s": 0.0,
                 "padded_instances": 0} for n in names}

    label = args.label or f"census-{args.scenario}-{N}"
    path = Path(args.out) if args.out else Path("results") / f"census_{label}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = path.with_name(path.stem + ".ckpt.npz")
    # settings that must match to resume (results depend on all of them)
    fingerprint = json.dumps({k: v for k, v in sorted(vars(args).items())
                              if k not in ("resume", "log", "label", "workers", "devices",
                                           "cpu_devices", "out")}, sort_keys=True)
    first_start, wall_before = 0, 0.0
    if args.resume and ckpt.exists():
        with np.load(ckpt, allow_pickle=False) as z:  # closed: Windows cannot replace an open file
            if str(z["fingerprint"]) != fingerprint:
                raise SystemExit(f"checkpoint {ckpt} was written with different settings")
            for k in out:
                out[k] = z[k]
            for nm in names:
                iters[nm] = z[f"iters_{nm}"]
            settled_at = z["settled_at"]
            stats = json.loads(str(z["stats"]))
            first_start, wall_before = int(z["next_start"]), float(z["wall_s"])
        print(f"# resumed from {ckpt}: {first_start}/{N} done", flush=True)

    def gen_cg(start):
        m = min(args.chunk, N - start)
        return (correlator_marginal_batch(sc, m, args.lam, seed_base=args.seed, start=start)
                if args.family == "mixed" else random_batch(sc, m, seed_base=args.seed, start=start))

    def make_chunk(start, snap=None):
        cg = gen_cg(start)
        vals = cg @ D.T
        L, Lmin = vals.max(1), vals.min(1)
        walls = None
        if snap is not None and len(snap.b):   # in this background thread: overlaps the solve
            t0 = time.perf_counter()
            walls = screen(snap, cg, L, Lmin, args.delta_rel, wall_Ks, pool=pool)
            walls["time_s"], walls["library"] = time.perf_counter() - t0, len(snap.b)
        return cg, L, Lmin, walls

    finished = []   # starts of finished chunks whose walls are not in the library yet

    def sync_walls(start_next):
        """Before screening the chunk at start_next: add the walls of every finished
        chunk at least two chunks earlier. The chunk just before is still being solved
        when the next one is prepared, so this is what an uninterrupted run can use, and
        making it explicit keeps a resumed run identical."""
        while lib is not None and finished and finished[0] <= start_next - 2 * args.chunk:
            s0 = finished.pop(0)
            add_walls(s0, gen_cg(s0))

    def add_walls(start, cg):
        """Best certified bound of each instance of a finished chunk -> walls."""
        if len(lib.b) >= args.walls_max:
            return
        sl = slice(start, start + len(cg))
        b = np.fmin.reduce([out[f"bound_{nm}"][sl] for nm in names if nm != "walls"])
        ok = np.flatnonzero(np.isfinite(b))[: args.walls_max - len(lib.b)]
        if ok.size:
            lib.add_cuts(cg[ok], b[ok])

    def save_checkpoint(next_start, wall):
        tmp = ckpt.with_name(ckpt.stem + ".tmp.npz")
        np.savez(tmp, **out, settled_at=settled_at, **{f"iters_{nm}": v for nm, v in iters.items()},
                 stats=json.dumps(stats), next_start=next_start, wall_s=wall, fingerprint=fingerprint)
        tmp.replace(ckpt)  # atomic: a crash never leaves a half-written checkpoint

    from concurrent.futures import ThreadPoolExecutor
    gen = ThreadPoolExecutor(max_workers=1)   # prepares the next chunk during the current solve
    starts = list(range(first_start, N, args.chunk))
    finished.extend(range(0, first_start, args.chunk))  # resumed: rebuilt by sync_walls

    def snap(start_next):
        if lib is None:
            return None
        sync_walls(start_next)
        return lib.snapshot()
    pending = gen.submit(make_chunk, starts[0], snap(starts[0])) if starts else None

    print(f"# devices: {[f'{d} {d.device_kind}' for d in jax.devices()]}", flush=True)
    t_start = time.perf_counter() - wall_before
    for ci, start in enumerate(starts):
        cg, L, Lmin, walls = pending.result()
        if ci + 1 < len(starts):   # screened against walls of chunks <= ci - 1 (see sync_walls)
            pending = gen.submit(make_chunk, starts[ci + 1], snap(starts[ci + 1]))
        m = len(cg)
        sl = slice(start, start + m)
        out["local"][sl], out["local_min"][sl] = L, Lmin
        delta = args.delta_rel * (L - Lmin)
        active = np.ones(m, bool)
        esc = None   # in-place escalation: L1+AB state of this chunk
        if args.walls:
            s = stats["walls"]
            s["instances"] += m
            if walls is not None:
                out["bound_walls"][sl] = walls["upper"]
                ok = walls["label"] == 1
                settled_at[start + np.flatnonzero(ok)] = names.index("walls")
                active[ok] = False
                s["settled"] += int(ok.sum())
                s["screen_s"] = s.get("screen_s", 0.0) + walls["time_s"]
                s["rank_s"] = s.get("rank_s", 0.0) + walls["rank_s"]
                s["library_last"] = walls["library"]
        for si, (name, level, st) in enumerate(stages):
            idx = np.flatnonzero(active)
            if name == "polish" and idx.size:  # only borderline instances can be settled
                prev = out[f"bound_{names[names.index(name) - 1]}"][start + idx]
                idx = idx[prev - L[idx] <= args.polish_margin * (L[idx] - Lmin[idx])]
            if idx.size == 0:
                continue
            if name == "polish" and args.polish_solver != "admm":
                r = runner.run_ipm(name, level, cg[idx], args.polish_solver, args.polish_tol,
                                   polish_workers)
                stats[name]["failed"] = stats[name].get("failed", 0) + r["failed"]
            elif inplace and name in ("L1+AB", "L2"):
                from ..builder.masks import escalate_state, level_mask
                ms2 = runner.ms("2")
                m_ab = np.broadcast_to(level_mask(ms2, "1+AB"), (idx.size, ms2.n)).copy()
                m_2 = np.ones((idx.size, ms2.n), bool)
                if name == "L1+AB":
                    r = runner.run(name, level, st, cg[idx], workers=args.workers,
                                   target=L[idx] + delta[idx], template="2", mask=m_ab)
                    esc = {"idx": idx, "state": r["state"], "rho0": r["rho0"]}
                else:
                    init = None
                    if esc is not None:   # instances undecided after L1+AB keep their iterate
                        pos = {int(i): j for j, i in enumerate(esc["idx"])}
                        sel = np.array([pos.get(int(i), -1) for i in idx])
                        if (sel >= 0).all():
                            init = escalate_state(ms2, {k: v[sel] for k, v in esc["state"].items()},
                                                  m_ab, m_2, args.escalate_rho, esc["rho0"])
                    r = runner.run(name, level, st, cg[idx], workers=args.workers,
                                   target=L[idx] + delta[idx], template="2", mask=m_2, init=init)
                    stats[name]["warm_started"] = stats[name].get("warm_started", 0) + (
                        int(idx.size) if init is not None else 0)
            else:
                r = runner.run(name, level, st, cg[idx], workers=args.workers,
                               dtype=stage_dtype.get(name), target=L[idx] + delta[idx])
            out[f"bound_{name}"][start + idx] = r["bound"]
            iters[name][start + idx] = r["iters"]
            ok = r["bound"] <= L[idx] + delta[idx]
            settled_at[start + idx[ok]] = names.index(name)
            active[idx[ok]] = False
            s = stats[name]
            s["instances"] += int(idx.size); s["settled"] += int(ok.sum())
            s["cert_stopped"] = s.get("cert_stopped", 0) + r["cert_stopped"]
            s["padded_instances"] += int(r["padded_to"])
            for k in ("solve_s", "certify_s", "compile_s"):
                s[k] += r[k]
        finished.append(start)
        done = start + m
        save_checkpoint(done, time.perf_counter() - t_start)
        if os.environ.get("BATCHNPA_CENSUS_STOP_AFTER") == str(ci + 1):  # test hook
            raise SystemExit(f"stopped after chunk {ci + 1} (test hook)")
        print(f"[{done:>8d}/{N}] undecided after all stages: {int((settled_at[:done] < 0).sum())}  "
              f"elapsed {time.perf_counter() - t_start:7.1f}s", flush=True)
    gen.shutdown()
    runner.close()
    if pool is not None:
        pool.shutdown()
    wall = time.perf_counter() - t_start

    # ---------------- summary ----------------
    rng_ = out["local"] - out["local_min"]
    cand = settled_at < 0
    summary = {
        "scenario": args.scenario, "family": args.family, "lam": args.lam if args.family == "mixed" else None, "n": N, "n_devices": len(runner.devices) if runner.devices else 1, "levels": levels, "stages": names,
        "delta_rel": args.delta_rel, "projection": args.projection, "tol": args.tol,
        "wall_s": wall,
        "compile_s_total": sum(s["compile_s"] for s in stats.values()),
        "instances_per_s_excl_compile": N / max(1e-9, wall - sum(s["compile_s"] for s in stats.values())),
        "stages_detail": stats,
        "settled_fraction_by_stage": {n: float(np.mean(settled_at == i)) for i, n in enumerate(names)},
        "candidate_violation_fraction": float(cand.mean()),
    }
    # best (lowest) certified bound of each instance over all stages it ran
    best = np.fmin.reduce([out[f"bound_{nm}"] for nm in names])
    out["bound_best"] = best
    if cand.any():
        viol = (best[cand] - out["local"][cand]) / rng_[cand]
        summary["candidate_violation_rel"] = {q: float(np.percentile(viol, p))
                                              for q, p in [("p50", 50), ("p90", 90), ("max", 100)]}
    for a, b in zip(levels[:-1], levels[1:]):  # hierarchy gaps where both levels ran
        ba, bb = out[f"bound_L{a}"], out[f"bound_L{b}"]
        both = np.isfinite(ba) & np.isfinite(bb)
        if both.any():
            gap = (ba[both] - bb[both]) / rng_[both]
            summary[f"gap_rel_L{a}_minus_L{b}"] = {
                "count": int(both.sum()), "p50": float(np.median(gap)),
                "p90": float(np.percentile(gap, 90)), "max": float(gap.max()),
                "frac_below_1e-4": float(np.mean(gap < 1e-4)),
            }
    print(json.dumps(summary, indent=2))

    np.savez_compressed(path, **out, settled_at=settled_at, stage_names=np.array(names),
                        **{f"iters_{n}": v for n, v in iters.items()},
                        seed=args.seed, scenario=args.scenario)
    ckpt.unlink(missing_ok=True)
    print(f"# per-instance results: {path}")
    if args.log is not None:
        rid = append_run("census", {"args": vars(args), "screen": dataclasses.asdict(screen_st),
                                    "refine": dataclasses.asdict(refine_st)},
                         {**summary, "npz": str(path)}, label=label,
                         path=args.log or None, argv=argv)
        print(f"# logged run {rid}")
    return summary


if __name__ == "__main__":
    main()
