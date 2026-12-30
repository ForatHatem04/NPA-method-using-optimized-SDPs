"""PASC27 phase 3: masked BatchNPA vs a reference solver on random row subsets.

    python -m batchnpa.bench.pasc27_validate --cpu-devices 6 --devices all --log

Row subsets S of the 21 level-2 words beyond NPA1 (3322), NPA1 rows always included,
stratified over k = |S| - 7 = 0..21 (k = i mod 22). Objectives: I3322 (--n-i3322
subsets) and --n-expr random 3322 expressions (correlators + 0.5 x marginals, seeds
1000..) with --n-rand subsets each. Every instance is solved

  * by the reference solver (MOSEK by default) as a stand-alone SDP built only from the
    rows S (builder.masks.restrict), on --ref-workers processes;
  * by BatchNPA in ONE masked batch on the L2 template (FP64 eigh by default).

Reported: |primal - beta_ref|, U - beta_ref (U = certified bound), the fraction with
U >= beta_ref - tol_ref * max(1, |beta_ref|) (must be 100 %), throughput. Gate (plan):
all certificates valid and median |error| < 1e-6. CSV and plot in --out.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _repaired_lower(R, C, off, X):
    """Objective at the reference solver's primal point made exactly feasible: group means
    (affine constraints exact), then mixed with the strictly feasible Gamma0 so that a
    rigorous Cholesky bound proves PSD. A lower bound on the subset relaxation's value
    (objective evaluated in FP64; its rounding, ~1e-15, is far below every tolerance here)."""
    from ..screen.geometry import interior_point
    from ..screen.rigor import lam_min_lower
    X = 0.5 * (X + X.T)
    s = np.bincount(R.cls.ravel(), X.ravel(), R.G) / R.counts
    s[R.fixed_mask] = R.fixed_vals[R.fixed_mask]
    Xa = s[R.cls]
    lam = float(lam_min_lower(Xa[None])[0])
    G0, mu = interior_point(R)
    t = 0.0 if lam > 0 else min(1.0, -lam / (mu - lam) * (1 + 1e-6))
    Xr = (1 - t) * Xa + t * G0
    return float((C * Xr).sum() + off)


def _error_plot(ax, ks, err_u, err_p, rng):
    """|U - beta_ref| and |primal - beta_ref| against k (log scale); instances with
    U < beta_ref (reference overshoot, see the sound check) drawn as crosses."""
    jit = (rng.random(len(ks)) - 0.5) * 0.4
    floor = 1e-14
    neg = err_u < 0
    ax.scatter(ks + jit, np.maximum(np.abs(err_p), floor), s=4, color="#c0603a", label="|primal − β_ref|")
    ax.scatter((ks + jit)[~neg], np.maximum(err_u[~neg], floor), s=4, color="#2a6fb0",
               label="certified U − β_ref")
    ax.scatter((ks + jit)[neg], np.maximum(-err_u[neg], floor), s=18, marker="x", color="#222222",
               label="β_ref − U > 0 (reference overshoot)")


def _ref_job(args):
    rows, cg, solver, tol = args
    from ..builder import I3322_SCENARIO, build_moment_structure, objective_matrices
    from ..builder.masks import restrict
    from ..solvers import reference as ref
    L2 = build_moment_structure(I3322_SCENARIO, "2")
    R = restrict(L2, np.asarray(rows))
    C, off = objective_matrices(R, cg[None])
    try:
        ref._pool_init(R, solver, ref.solver_kwargs(solver, 1, tol))
        (_, v, wall, _, status, X, _), = ref._pool_solve([(0, C[0], float(off[0]))])
        low = _repaired_lower(R, C[0], float(off[0]), X) if X is not None else float("nan")
    except Exception as e:  # noqa: BLE001
        return float("nan"), 0.0, f"error: {type(e).__name__}", float("nan")
    return v, wall, "ok", low


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-i3322", type=int, default=1000)
    p.add_argument("--n-expr", type=int, default=3)
    p.add_argument("--n-rand", type=int, default=200, help="subsets per random expression")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--solver", default="MOSEK", choices=["MOSEK", "CLARABEL"])
    p.add_argument("--ref-tol", type=float, default=1e-9)
    p.add_argument("--ref-workers", type=int, default=6)
    p.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--projection", default="eigh")
    p.add_argument("--tol", type=float, default=1e-9)
    p.add_argument("--max-iter", type=int, default=100000)
    p.add_argument("--slots", type=int, default=1024)
    p.add_argument("--devices", default="1")
    p.add_argument("--cpu-devices", default=None)
    p.add_argument("--out", default="results/pasc27/validation")
    p.add_argument("--log", nargs="?", const="", default=None, metavar="PATH")
    p.add_argument("--label", default="pasc27-validation")
    args = p.parse_args(argv)

    if args.cpu_devices:
        from ..parallel.devices import configure_cpu_devices
        configure_cpu_devices(args.cpu_devices)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from ..builder import I3322_SCENARIO, build_moment_structure, correlator_marginal_batch, objective_matrices
    from ..builder.objectives import i3322
    from ..parallel.devices import batch_devices
    from ..solvers import ADMMSettings
    from ..solvers.admm_jax import BatchedADMM

    sc = I3322_SCENARIO
    L2 = build_moment_structure(sc, "2")
    rng = np.random.default_rng(args.seed)
    exprs = [("I3322", i3322(), args.n_i3322)]
    rand = correlator_marginal_batch(sc, args.n_expr, 0.5, seed_base=1000)
    exprs += [(f"rand{j}", rand[j], args.n_rand) for j in range(args.n_expr)]
    cgs, masks, names, ks = [], [], [], []
    for name, cg, cnt in exprs:
        for i in range(cnt):
            k = i % 22
            m = np.zeros(28, bool)
            m[:7] = True
            m[7 + rng.choice(21, size=k, replace=False)] = True
            cgs.append(cg); masks.append(m); names.append(name); ks.append(k)
    cgs, masks, ks = np.array(cgs), np.array(masks), np.array(ks)
    N = len(cgs)
    print(f"# {N} instances", flush=True)

    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.ref_workers) as ex:
        ref = list(ex.map(_ref_job, [(masks[i], cgs[i], args.solver, args.ref_tol) for i in range(N)],
                          chunksize=8))
    ref_wall = time.perf_counter() - t0
    beta = np.array([r[0] for r in ref])
    ref_ok = np.array([r[2] == "ok" for r in ref]) & np.isfinite(beta)
    lower = np.array([r[3] for r in ref])
    print(f"# reference: {ref_wall:.1f} s wall, {int((~ref_ok).sum())} failures", flush=True)

    C, off = objective_matrices(L2, cgs)
    st = ADMMSettings(tol=args.tol, max_iter=args.max_iter, slots=args.slots,
                      psd_projection=args.projection)
    solver = BatchedADMM(L2, st, dtype=getattr(jnp, args.dtype), devices=batch_devices(args.devices),
                         masked=True)
    comp = solver.compile(N)
    t0 = time.perf_counter()
    res, cert, timing = solver.solve_certify(C, off, mask=masks)
    batch_wall = time.perf_counter() - t0
    U, primal = cert["bound"], res.primal_value
    err_p = np.abs(primal - beta)
    err_u = U - beta
    # tolerance test as specified in the plan (depends on the reference's accuracy) and the
    # sound test: U must be >= the repaired (exactly feasible) reference point's objective
    valid = U >= beta - args.ref_tol * np.maximum(1.0, np.abs(beta))
    sound = U >= lower
    sel = ref_ok
    summary = {
        "N": N, "ref_failures": int((~ref_ok).sum()),
        "valid_fraction": float(valid[sel].mean()), "invalid": int((~valid[sel]).sum()),
        "sound_fraction": float(sound[sel & np.isfinite(lower)].mean()),
        "unsound": int((~sound[sel & np.isfinite(lower)]).sum()),
        "U_minus_repaired_lower_min": float(np.nanmin(U[sel] - lower[sel])),
        "abs_err_primal": {"median": float(np.median(err_p[sel])), "max": float(err_p[sel].max())},
        "U_minus_ref": {"median": float(np.median(err_u[sel])), "max": float(err_u[sel].max()),
                        "min": float(err_u[sel].min())},
        "converged": float(res.converged.mean()), "iters_median": float(np.median(res.iters)),
        "iters_max": int(res.iters.max()), "evicted": res.meta.get("evicted"),
        "batch_wall_s": batch_wall, "batch_compile_s": comp + res.compile_time,
        "batch_instances_per_s": N / batch_wall, "ref_wall_s": ref_wall,
        "ref_instances_per_s": N / ref_wall, "ref_solver": args.solver, "ref_workers": args.ref_workers,
        "n_devices": solver.ndev,
        "gate_pass": bool(valid[sel].all() and np.median(np.abs(err_u[sel])) < 1e-6),
        "gate_pass_sound": bool(sound[sel & np.isfinite(lower)].all()
                                and np.median(np.abs(err_u[sel])) < 1e-6),
    }
    by_k = {}
    for k in range(22):
        s = sel & (ks == k)
        if s.any():
            by_k[k] = {"n": int(s.sum()), "median_U_minus_ref": float(np.median(err_u[s])),
                       "max_U_minus_ref": float(err_u[s].max()),
                       "median_abs_primal_err": float(np.median(err_p[s]))}
    summary["by_k"] = by_k
    print(json.dumps({k: v for k, v in summary.items() if k != "by_k"}, indent=2))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "validation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["expr", "k", "rows", "beta_ref", "ref_status", "ref_repaired_lower", "U", "primal",
                    "U_minus_ref", "abs_primal_err", "valid", "sound", "iters", "converged"])
        for i in range(N):
            w.writerow([names[i], ks[i], "".join("1" if b else "0" for b in masks[i]), float(beta[i]),
                        ref[i][2], float(lower[i]), float(U[i]), float(primal[i]), float(err_u[i]),
                        float(err_p[i]), bool(valid[i]), bool(sound[i]), int(res.iters[i]),
                        bool(res.converged[i])])
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        _error_plot(ax, ks[sel], err_u[sel], err_p[sel], rng)
        ax.set_yscale("log")
        ax.set_xlabel("k (level-2 words added to NPA1)")
        ax.set_ylabel("error")
        ax.set_title(f"Masked batch vs {args.solver} ({N} instances)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "error_vs_k.png", dpi=150)
    except Exception as e:  # noqa: BLE001
        print(f"# plot skipped: {e}")
    if args.log is not None:
        from .runlog import append_run
        rid = append_run("pasc27-validation", {"args": vars(args), "admm": {"tol": args.tol,
                         "projection": args.projection, "dtype": args.dtype}},
                         summary, label=args.label, path=args.log or None, argv=argv)
        print(f"# logged run {rid}")
    return summary


if __name__ == "__main__":
    main()
