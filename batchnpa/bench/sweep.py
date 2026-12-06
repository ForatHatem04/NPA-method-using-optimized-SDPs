"""Benchmark sweep: cases x batch sizes x precisions x projections x batch modes.

One log record is appended *per configuration as soon as it finishes* (all
records of one sweep share settings.sweep_id), so an interrupted run keeps
everything completed so far.

    python -m batchnpa.bench.sweep --preset quick --log --label t4-colab
    python -m batchnpa.bench.sweep --cases i3322:1+AB,cglmp3:2 --batches 256,1024,4096 \\
        --dtypes float32,float64 --repeats 5 --log --label a100-cluster

Each configuration solves the same random instances (seed base + i) ``repeats``
times after an untimed compile, then certifies them once on the CPU. Reported:
median solve time, certification time, certified bounds/s, GPU energy per bound
(NVML), peak device memory, iterations, and convergence. A batch that runs out of
memory is recorded as such and larger batches for that case are skipped.

Batch modes: "mask" runs all B instances in B slots (finished ones frozen);
"compact" runs them through B/compact_div slots, refilling freed slots, with tail
re-packing; "compact-norepack" is compaction without re-packing (to isolate it);
"auto" picks mask or compact from B and n (solvers.common.auto_slots).

Early stop on the certified bound (--cert-every N): with --cert-target-rel D an
instance stops once its certified bound is <= L + D * (L - L_min), the census
settle rule (rigorous; L = local bound); with --cert-gap G, once the bound is
within G of the primal estimate (heuristic, see ADMMSettings.cert_gap).

Restartable: with --out FILE --resume, every finished configuration is appended
to FILE immediately and configurations already in FILE are skipped, so rerunning
the same command continues from the first unfinished one. Each configuration is
warmed up first (every compiled kernel run once on dummy data, same batch size).
Roofline inputs (XLA FLOPs/bytes per iteration, executed chunks) and CPU energy
(RAPL, if readable) are recorded; --profile DIR writes a JAX profiler trace of
the first timed repeat (view with TensorBoard or Perfetto).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
import uuid

import numpy as np

PRESETS = {
    # ~minutes on a T4: enough to see the batch-size curve and FP32 vs FP64.
    "quick": dict(cases="chsh:1,i3322:1+AB,cglmp3:1+AB,i3322:2",
                  batches="64,256,1024,4096", dtypes="float32,float64", repeats=3,
                  projections="eigh,poly-single,poly-single-tf32,warm16,screen16",
                  modes="mask,compact"),
    # GPU study: batch modes, projection crossover up to n = 41, FP32 vs FP64.
    "gpu": dict(cases="chsh:1,i3322:1+AB,cglmp3:1+AB,i3322:2,cglmp3:2",
                batches="256,1024,4096,16384", dtypes="float32,float64", repeats=3,
                projections="eigh,poly-single,poly-single-tf32,screen16", modes="mask,compact"),
    # GPU stress test: per-iteration cost of eigh vs the polynomial projection as n grows
    # (n = 28, 41, 52, 88, 89, 137). Fixed iteration count, so convergence plays no part.
    "stress": dict(cases="i3322:2,cglmp3:2,i3322:1+AB+AAB+ABB,i3322:3,cglmp3:1+AB+AAB+ABB,cglmp3:3",
                   batches="64,256,1024", dtypes="float32", repeats=3,
                   projections="eigh,poly-single,poly-single-tf32,screen16,poly-fused,screen16-fused",
                   modes="mask", fixed_iters=200),
    # The slow tail: what tail re-packing, the auto mode and the certified-bound early
    # stop (run once more with --cert-every 500 --cert-target-rel 1e-4) buy end to end.
    "tail": dict(cases="i3322:1+AB,cglmp3:1+AB,i3322:2",
                 batches="1024,4096", dtypes="float32", repeats=3,
                 projections="eigh,poly-single", modes="mask,compact-norepack,compact,auto"),
    # full grid for the paper/poster
    "full": dict(cases="chsh:1,chsh:2,i3322:1,i3322:1+AB,i3322:2,cglmp3:1,cglmp3:1+AB,cglmp3:2",
                 batches="16,64,256,1024,4096,16384", dtypes="float32,float64", repeats=5,
                 projections="eigh,poly-single,poly-single-tf32,warm16,screen16",
                 modes="mask,compact"),
}
# PSD projection variants (FP32 solver state). Poly variants are skipped for float64.
PROJECTIONS = {
    "eigh": {},
    "poly-single": dict(psd_projection="poly-single", matmul_precision="highest"),
    "poly-single-tf32": dict(psd_projection="poly-single", matmul_precision="default"),
    "warm16": dict(psd_projection="poly-single", matmul_precision="highest",
                   warm_projection="poly-half", warm_poly_dtype="float16", warm_iters=100),
    # coarse certified bounds for screening: FP16 polynomial, fixed 300 iterations
    "screen16": dict(psd_projection="poly-half", poly_dtype="float16", max_iter=300),
    # fused Pallas kernels (padded n <= 64; otherwise identical to the unfused path)
    "poly-fused": dict(psd_projection="poly-single-fused", matmul_precision="highest"),
    "screen16-fused": dict(psd_projection="poly-half-fused", poly_dtype="float16", max_iter=300),
}
SCENARIOS = {"chsh": (2, 2, 2, 2), "i3322": (3, 3, 2, 2), "cglmp3": (2, 2, 3, 3)}


def _canon(level: str) -> str:
    from ..builder.operators import normalize_level
    return normalize_level(level)


def _peak_mem(dev):
    try:
        st = dev.memory_stats()
        return None if not st else st.get("peak_bytes_in_use")
    except Exception:
        return None


def _fmed(a):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else None


def config_key(row) -> tuple:
    return (row["case"], row["level"], int(row["batch"]), row["dtype"], row["projection"], row["mode"])


def tol_for(args, dtype: str) -> float:
    for item in (args.tol_by_dtype or "").split(","):
        if "=" in item:
            k, v = item.split("=")
            if k.strip() == dtype:
                return float(v)
    return args.tol


def run_config(name, level, B, dtype, proj, mode, args, ms_cache, solver_cache):
    import jax
    import jax.numpy as jnp
    from ..builder import Scenario, build_moment_structure, objective_matrices, random_batch
    from ..certify import certify_batch
    from ..solvers import ADMMSettings
    from ..solvers.admm_jax import BatchedADMM
    from .energy import CPUEnergy, GPUEnergy

    sc = Scenario(*SCENARIOS[name])
    key = (name, level)
    if key not in ms_cache:
        ms_cache[key] = build_moment_structure(sc, level)
    ms = ms_cache[key]
    cg = random_batch(sc, B, seed_base=args.seed)
    C, off = objective_matrices(ms, cg)
    target = None
    if args.cert_every and args.cert_target_rel is not None:
        from ..builder import deterministic_points
        vals = cg @ deterministic_points(sc).T
        L, Lmin = vals.max(1), vals.min(1)
        target = L + args.cert_target_rel * (L - Lmin)
    kw = {"max_iter": args.max_iter, **PROJECTIONS[proj]}
    # eviction is the same for every projection (eigh included), so eigh and poly rows
    # are comparable; --fallback-after 0 disables it for all
    if args.fallback_after is not None:
        kw["fallback_after"] = args.fallback_after or None
    kw["rescue"] = args.rescue
    if args.fixed_iters:  # per-iteration timing: never converge, no fallback, same count for all
        kw.update(max_iter=args.fixed_iters, fallback_after=None)
    if mode.startswith("compact"):
        kw["slots"] = max(1, B // args.compact_div)
    elif mode == "auto":
        kw["slots"] = "auto"
    # "mask" = pure masking; "compact" = compaction + tail re-packing; "compact-norepack"
    # isolates the re-packing effect
    kw["repack"] = mode in ("compact", "auto")
    if args.cert_every and not args.fixed_iters:
        kw.update(cert_every=args.cert_every, cert_gap=args.cert_gap)
        if args.cert_target_rel is not None:
            kw["cert_gap"] = None  # the rigorous rule alone
    st = ADMMSettings(tol=0.0 if args.fixed_iters else tol_for(args, dtype),
                      check_every=args.check_every, **kw)
    skey = (name, level, dtype, proj, mode, B)
    if skey not in solver_cache:
        from ..parallel.devices import batch_devices
        solver_cache[skey] = BatchedADMM(ms, st, dtype=getattr(jnp, dtype),
                                         devices=batch_devices(args.devices))
    solver = solver_cache[skey]

    compile_s = solver.compile(B)
    warmup_s = solver.warmup(B)
    times, energy = [], []
    with GPUEnergy() as e_all, CPUEnergy() as e_cpu:
        for rep_i in range(args.repeats):
            if args.profile and rep_i == 0:
                import os
                tdir = os.path.join(args.profile, f"{name}_{level}_{dtype}_{proj}_{mode}_B{B}")
                with jax.profiler.trace(tdir):
                    res = solver.solve(C, off, target=target)
            else:
                res = solver.solve(C, off, target=target)
            times.append(res.solve_time)
    if e_all.joules is not None:
        energy = e_all.joules / args.repeats
    compile_s += res.compile_time  # e.g. the eigh fallback solver, compiled on first use
    t0 = time.perf_counter()
    cert = certify_batch(ms, C, off, res.dual_matrix, workers=args.workers)
    cert_s = time.perf_counter() - t0
    _, _, pipe = solver.solve_certify(C, off, workers=args.workers, target=target)  # overlapped end to end
    cost = solver.cost(B) or {}

    solve_med = float(np.median(times))
    return {
        "case": name, "level": ms.level, "n": ms.n, "groups": ms.G, "batch": B, "dtype": dtype,
        "projection": proj, "mode": mode, "slots": res.meta.get("slots"),
        "refills": res.meta.get("refills"), "evicted": res.meta.get("evicted"),
        "repacks": res.meta.get("repacks"), "cert_stopped": res.meta.get("cert_stopped"),
        "nonfinite": res.meta.get("nonfinite"), "cert_failed": int((~cert["ok"]).sum()),
        "settled_fraction": (float(np.mean(cert["bound"] <= target)) if target is not None else None),
        "fused_active": res.meta.get("fused_active"),
        "rescue_s": res.meta.get("rescue_s"), "admm": dataclasses.asdict(st),
        "device": str(jax.devices()[0].device_kind),
        "n_devices": solver.ndev,
        "compile_s": compile_s, "warmup_s": warmup_s,
        "chunks": res.meta.get("chunks"),
        "fixed_iters": args.fixed_iters,
        # executed iterations include frozen slots (they still compute) and the in-flight chunk
        "ms_per_batch_iter": 1e3 * solve_med / (res.meta["chunks"] * st.check_every),
        "slot_iters_per_s": res.meta["slots"] * res.meta["chunks"] * st.check_every / solve_med,
        "xla_flops_per_iter": cost.get("flops"), "xla_bytes_per_iter": cost.get("bytes"),
        "pipelined_total_s": pipe["total_s"], "pipelined_cert_tail_s": pipe["tail_s"],
        "pipelined_bounds_per_s": B / pipe["total_s"],
        "cpu_joules_per_solve": (e_cpu.joules / args.repeats) if e_cpu.joules is not None else None,
        "cpu_energy_method": e_cpu.method,
        "solve_s_median": solve_med,
        "solve_s_min": float(np.min(times)), "solve_s_max": float(np.max(times)),
        "certify_s": cert_s,
        "solve_bounds_per_s": B / solve_med,
        "certified_bounds_per_s": B / (solve_med + cert_s),
        "gpu_joules_per_solve": energy if energy != [] else None,
        "gpu_joules_per_bound": (energy / B) if energy != [] else None,
        "energy_method": e_all.method,
        "peak_device_bytes": _peak_mem(jax.devices()[0]),
        "converged_fraction": float(res.converged.mean()),
        "iters_median": float(np.median(res.iters)),
        "iters_p90": float(np.percentile(res.iters, 90)),
        "iters_max": int(res.iters.max()),
        # medians over certified instances (a non-finite dual gives bound = +inf, ok = False)
        "certified_excess_median": _fmed(cert["bound"] - res.primal_value),
        "bound_median": _fmed(cert["bound"]),
    }


def main(argv=None, on_row=None):
    """on_row(row), if given, is called after each configuration is written (e.g. to
    commit a Modal Volume)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(PRESETS), default=None,
                   help="defaults for --cases/--batches/--dtypes/--repeats (explicit flags win)")
    p.add_argument("--cases", default=None, help="comma list of family:level, e.g. i3322:1+AB")
    p.add_argument("--batches", default=None, help="comma list of batch sizes")
    p.add_argument("--dtypes", default=None, help="float32,float64")
    p.add_argument("--repeats", type=int, default=None)
    p.add_argument("--projections", default=None,
                   help=f"comma list from {sorted(PROJECTIONS)} (default from preset)")
    p.add_argument("--modes", default=None,
                   help="mask,compact,compact-norepack,auto (default from preset)")
    p.add_argument("--cert-every", type=int, default=None,
                   help="certified-bound early stop: check every N iterations (default off)")
    p.add_argument("--cert-target-rel", type=float, default=None,
                   help="with --cert-every: stop when bound <= L + this * (L - L_min) (census rule)")
    p.add_argument("--cert-gap", type=float, default=1e-3,
                   help="with --cert-every: heuristic stop when certified bound - primal <= this "
                        "(see ADMMSettings.cert_gap; bounds stay valid, tightness is not guaranteed)")
    p.add_argument("--compact-div", type=int, default=4, help="compact mode: slots = B / this")
    p.add_argument("--out", default=None, help="append each finished configuration to this JSONL file")
    p.add_argument("--resume", action="store_true", help="skip configurations already in --out")
    p.add_argument("--tol-by-dtype", default=None,
                   help="per-precision tolerance, e.g. float32=1e-5,float64=1e-7 (default: --tol for all)")
    p.add_argument("--profile", default=None, metavar="DIR", help="JAX profiler trace per config")
    p.add_argument("--fixed-iters", type=int, default=None,
                   help="run exactly this many iterations (tol 0, no fallback): per-iteration timing")
    p.add_argument("--fallback-after", type=int, default=None,
                   help="evict instances not converged after N iterations (or stalled), for "
                        "every projection; 0 = never; default: ADMMSettings (10000)")
    p.add_argument("--rescue", default="eigh", choices=["eigh", "MOSEK", "CLARABEL", "SCS"],
                   help="how evicted instances are finished (interior-point options: CPU runs)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--check-every", type=int, default=50)
    p.add_argument("--workers", type=int, default=None, help="certification threads")
    p.add_argument("--devices", default="1",
                   help="split each batch over devices: 1, all, or a count (GPUs, or CPU devices)")
    p.add_argument("--cpu-devices", default=None,
                   help="expose the CPU as N JAX devices ('auto' = usable cores); use with --devices all")
    p.add_argument("--log", nargs="?", const="", default=None, metavar="PATH")
    p.add_argument("--label", default="")
    args = p.parse_args(argv)
    preset = PRESETS[args.preset or "quick"]
    for k in ("cases", "batches", "dtypes", "repeats", "projections", "modes", "fixed_iters"):
        if getattr(args, k) is None:
            setattr(args, k, preset.get(k))

    if args.cpu_devices:
        from ..parallel.devices import configure_cpu_devices
        configure_cpu_devices(args.cpu_devices)
    dtypes = args.dtypes.split(",")
    import jax
    if "float64" in dtypes:
        jax.config.update("jax_enable_x64", True)
    from ..solvers import ADMMSettings
    from .runlog import append_run

    cases = [c.split(":") for c in args.cases.split(",")]
    batches = sorted(int(b) for b in args.batches.split(","))
    print(f"# devices: {[f'{d} {d.device_kind}' for d in jax.devices()]}", flush=True)
    ms_cache, solver_cache, rows = {}, {}, []
    projections = args.projections.split(",")
    modes = args.modes.split(",")
    combos = [(d, pj, md) for d in dtypes for pj in projections for md in modes
              if d == "float32" or pj == "eigh"]
    sweep_id = uuid.uuid4().hex[:12]
    done = set()
    if args.resume and args.out:
        import os
        if os.path.exists(args.out):
            with open(args.out) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a line cut by a crash
                    if "error" not in r:
                        done.add(config_key(r))
        print(f"# resume: {len(done)} configuration(s) already in {args.out}", flush=True)

    def write_out(row):
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")

    def log(row):
        if args.log is not None:
            st = ADMMSettings(tol=args.tol, max_iter=args.max_iter, check_every=args.check_every)
            append_run("sweep", {"sweep_id": sweep_id, "args": vars(args),
                                 "admm": dataclasses.asdict(st)}, [row],
                       label=args.label, path=args.log or None, argv=argv)

    for name, level in cases:
        for dtype, proj, mode in combos:
            for B in batches:
                key = (name, level if level else level, B, dtype, proj, mode)
                if done and any(k[0] == name and k[2] == B and k[3] == dtype and k[4] == proj
                                and k[5] == mode and k[1] in (level, _canon(level)) for k in done):
                    print(f"skip {key}", flush=True)
                    continue
                try:
                    row = run_config(name, level, B, dtype, proj, mode, args, ms_cache, solver_cache)
                except Exception as exc:  # typically out of device memory
                    msg = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
                    row = {"case": name, "level": level, "batch": B, "dtype": dtype,
                           "projection": proj, "mode": mode, "error": msg}
                    rows.append(row)
                    log(row)
                    write_out(row)
                    if on_row:
                        on_row(row)
                    print(json.dumps(row), flush=True)
                    break  # larger batches will fail too
                rows.append(row)
                log(row)
                write_out(row)
                if on_row:
                    on_row(row)
                solver_cache.clear()  # free device memory between configurations
                print(f"{name:7s} {row['level']:5s} n={row['n']:2d} {dtype:7s} {proj:16s} {mode:7s} B={B:6d} "
                      f"solve={row['solve_s_median']:8.3f}s cert={row['certify_s']:6.3f}s "
                      f"bounds/s={row['certified_bounds_per_s']:10.1f} "
                      f"J/bound={row['gpu_joules_per_bound'] if row['gpu_joules_per_bound'] is not None else float('nan'):.3g} "
                      f"it={row['iters_median']:.0f}/{row['iters_max']} conv={row['converged_fraction']:.2f} "
                      f"refills={row['refills']} evicted={row['evicted']} repacks={row['repacks']} "
                      f"cstop={row['cert_stopped']} nonfinite={row['nonfinite']} "
                      f"certfail={row['cert_failed']}",
                      flush=True)

    if args.log is not None:
        print(f"# logged {len(rows)} configuration(s), sweep_id {sweep_id}")
    return rows


if __name__ == "__main__":
    main()
