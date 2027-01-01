"""Certified value of every moment subset between two NPA levels (default: I3322, 1 -> 2).

    python -m batchnpa.lattice.run --k 10 --limit 2000        # time estimate on a slice
    python -m batchnpa.lattice.run --workers 8                # the whole lattice

One SDP per symmetry orbit, solved by lattice.small_sdp (--solver native: our interior-point
kernel in threads; ipm: its NumPy version in processes; clarabel: independent reference); every
result is a proven interval [lower, upper]. Finished chunks are written to <out>/chunks, so an
interrupted run continues where it stopped. The merged table is <out>/lattice.npz with one
row per orbit: bits (canonical bitmask over builder.masks.candidate_rows), k, orbit size,
lower, upper, iters, status.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from ..solvers.reference import THREAD_ENV

_W: dict = {}


def _init(solver, tol):
    from ..builder import I3322_SCENARIO, build_moment_structure, i3322
    from .small_sdp import IPMSubsets, SubsetSolver
    ms = build_moment_structure(I3322_SCENARIO, "2")
    if solver == "ipm":                                     # the NumPy version, for comparison
        os.environ["BATCHNPA_NO_NATIVE"] = "1"
    _W.update(ms=ms, solver={"ipm": IPMSubsets, "clarabel": SubsetSolver}[solver](ms, i3322(), tol))


def _chunk(job):
    from ..builder import masks_from_bits
    name, bits = job
    t0 = time.perf_counter()
    r = _W["solver"].solve(masks_from_bits(_W["ms"], bits))
    return name, bits, r["lower"], r["upper"], r["iters"], r["status"], time.perf_counter() - t0


def solve_bits(bits: np.ndarray, out: Path, workers: int, solver: str, tol: float,
               chunk: int = 256, log=print) -> dict:
    """Intervals for the given subsets, checkpointed under out/chunks. Returns arrays in the
    order of ``bits`` plus the wall time of this call and the total worker time."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    cdir = out / "chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    jobs, parts = [], {}
    for s in range(0, len(bits), chunk):
        b = bits[s:s + chunk]
        name = f"{int(b[0]):07d}_{int(b[-1]):07d}_{len(b)}_{solver}_{tol:g}.npz"
        f = cdir / name
        if f.exists():
            with np.load(f) as z:
                if np.array_equal(z["bits"], b):
                    parts[s] = {k: z[k] for k in z.files}
                    continue
        jobs.append((s, name, b))
    if parts:
        log(f"# resumed: {len(parts)} of {len(parts) + len(jobs)} chunks already done")
    t0, done = time.perf_counter(), 0
    if jobs and solver == "native":                       # threads inside this process
        from ..builder import I3322_SCENARIO, build_moment_structure, i3322, masks_from_bits
        from .small_sdp import IPMSubsets
        ms = build_moment_structure(I3322_SCENARIO, "2")
        sub = IPMSubsets(ms, i3322(), tol, threads=workers)
        t0 = last = time.perf_counter()
        for s, name, b in jobs:
            t1 = time.perf_counter()
            r = sub.solve(masks_from_bits(ms, b))
            p = dict(bits=b, lower=r["lower"], upper=r["upper"], iters=r["iters"], status=r["status"],
                     seconds=np.array(workers * (time.perf_counter() - t1)))
            tmp = cdir / ("tmp_" + name)
            np.savez(tmp, **p)
            tmp.replace(cdir / name)
            parts[s] = p
            done += len(b)
            if time.perf_counter() - last > 10:
                last = time.perf_counter()
                log(f"[{done}] {done / (last - t0):.0f} SDP/s", flush=True)
    elif jobs:
        os.environ.update({k: "1" for k in THREAD_ENV})    # inherited by the workers
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init,
                                 initargs=(solver, tol)) as ex:
            fut = {ex.submit(_chunk, (name, b)): s for s, name, b in jobs}
            last = t0
            for f in as_completed(fut):
                name, b, lo, up, it, st, sec = f.result()
                p = dict(bits=b, lower=lo, upper=up, iters=it, status=st, seconds=np.array(sec))
                tmp = cdir / ("tmp_" + name)
                np.savez(tmp, **p)
                tmp.replace(cdir / name)
                parts[fut[f]] = p
                done += len(b)
                if time.perf_counter() - last > 20:
                    last = time.perf_counter()
                    rate = done / (last - t0)
                    left = (sum(len(j[2]) for j in jobs) - done) / rate
                    log(f"[{done}] {rate:.0f} SDP/s, {left:.0f} s left", flush=True)
    wall = time.perf_counter() - t0
    cat = {k: np.concatenate([parts[s][k] for s in sorted(parts)])
           for k in ("bits", "lower", "upper", "iters", "status")}
    return {**cat, "wall_s": wall, "solved": done,
            "worker_s": float(sum(float(p["seconds"]) for p in parts.values()))}


def main(argv=None):
    from ..builder import I3322_SCENARIO, build_moment_structure, i3322
    from .symmetry import orbit_table, popcount, row_action, stabilizer
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--k", type=int, default=None, help="only subsets of this size")
    p.add_argument("--limit", type=int, default=None, help="random slice of this many orbits")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--solver", default="native", choices=["native", "ipm", "clarabel"],
                   help="native: C kernel with --workers threads; ipm: NumPy, --workers processes")
    p.add_argument("--tol", type=float, default=1e-10)
    p.add_argument("--refine", type=float, default=1e-7,
                   help="re-solve orbits whose interval is wider than this at other tolerances")
    p.add_argument("--out", type=Path, default=Path("results/pasc27/lattice"))
    args = p.parse_args(argv)

    ms = build_moment_structure(I3322_SCENARIO, "2")
    H = stabilizer(ms, i3322())
    T = orbit_table(row_action(ms, H), 21)
    reps = T["reps"]
    k = popcount(reps)
    if args.k is not None:
        reps, k = reps[k == args.k], k[k == args.k]
    if args.limit and args.limit < len(reps):
        sel = np.sort(np.random.default_rng(0).choice(len(reps), args.limit, replace=False))
        reps, k = reps[sel], k[sel]
    order = np.lexsort((reps, k))
    reps, k = reps[order], k[order]
    r = solve_bits(reps, args.out, args.workers, args.solver, args.tol,
                   chunk=4096 if args.solver == "native" else 256)
    lo, up = r["lower"], r["upper"]
    refined = 0
    for solver, tol in ((args.solver, 1e-9), (args.solver, 1e-8), ("clarabel", 1e-9), ("clarabel", 1e-10)):
        wide = np.flatnonzero(up - lo > args.refine)
        if wide.size == 0:
            break
        q = solve_bits(reps[wide], args.out, args.workers, solver, tol, chunk=32)
        lo[wide], up[wide] = np.maximum(lo[wide], q["lower"]), np.minimum(up[wide], q["upper"])
        r["wall_s"] += q["wall_s"]
        r["worker_s"] += q["worker_s"]
        refined += wide.size
    w = up - lo
    summary = {"orbits": len(reps), "subsets": int(np.bincount(T["canonical"])[reps].sum()),
               "stabilizer_order": len(H), "solver": args.solver, "workers": args.workers, "tol": args.tol,
               "wall_s_this_run": r["wall_s"], "worker_s_total": r["worker_s"],
               "sdp_per_worker_s": (len(reps) + refined) / r["worker_s"], "re_solved": refined,
               "crossed_intervals": int((w < 0).sum()),
               "width": {q: float(np.percentile(w, v)) for q, v in
                         (("median", 50), ("p99", 99), ("max", 100))}}
    print(json.dumps(summary, indent=1))
    if args.k is None and args.limit is None:
        np.savez_compressed(args.out / "lattice.npz", bits=reps, k=k.astype(np.int8),
                            orbit=np.bincount(T["canonical"])[reps].astype(np.int8), lower=lo,
                            upper=up, iters=r["iters"], status=r["status"])
        (args.out / "run.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


if __name__ == "__main__":
    main()
