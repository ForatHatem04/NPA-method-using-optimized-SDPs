"""How often do raw solver outputs undercut the true quantum value? (Certified: never.)

    python -m batchnpa.bench.safety --cases chsh:1,i3322:1+AB,cglmp3:1+AB,i3322:2 \\
        --batch 256 --cores auto --log --label safety-<machine>

An upper bound on a Bell expression is only useful if it is never below the true
maximum. Numerical solvers return an approximate optimum: first-order methods (SCS)
stop at a modest accuracy, and even interior-point methods stop at a tolerance, so
the raw value can sit slightly *below* the true value. This benchmark measures that
on the same seeded instances:

* truth: MOSEK at a tight tolerance (``--truth-tol``). Its dual also goes through our
  FP64 certificate, which gives a rigorous upper end for the truth; the reported
  ``truth_bracket_max`` (certified bound - MOSEK value) shows how exact it is.
* raw outputs of the solvers in ``--solvers`` (``NAME`` = solver defaults,
  ``NAME:tol`` = that tolerance), and BatchNPA's raw ADMM value <C, X>.
* certified bounds: BatchNPA's, and every listed solver's dual put through the same
  certificate (the certificate is valid for any dual matrix).

A value counts as *below* the truth when it is lower than the MOSEK value by more
than ``--margin`` * max(1, |value|), well above MOSEK's own error at --truth-tol.
"""
from __future__ import annotations

import argparse
import dataclasses
import time

import numpy as np

from .cpu_baseline import _case, _instances, usable_cores


def _pool_run(ms, C, off, cores, solver, tol, chunk=4):
    from ..solvers.reference import _pool_solve, process_pool
    pool, _, _ = process_pool(ms, cores, solver, tol)
    tasks = [[(i, C[i], float(off[i])) for i in range(s, min(s + chunk, len(C)))]
             for s in range(0, len(C), chunk)]
    t0 = time.perf_counter()
    rows = sorted((r for part in pool.map(_pool_solve, tasks) for r in part), key=lambda r: r[0])
    wall = time.perf_counter() - t0
    pool.shutdown()
    vals = np.array([r[1] for r in rows])
    Y = np.stack([r[6] if r[6] is not None else np.full(C.shape[1:], np.nan) for r in rows])
    status = [r[4] for r in rows]
    return vals, Y, {s: status.count(s) for s in set(status)}, wall, float(np.median([r[2] for r in rows]))


def _below(values, truth, margin):
    """Fraction of finite values below the truth (beyond the margin), and the largest
    shortfall relative to max(1, |truth|)."""
    ok = np.isfinite(values)
    scale = np.maximum(1.0, np.abs(truth))
    short = (truth - values) / scale            # > 0: below the truth
    below = ok & (short > margin)
    return {"n": int(ok.sum()), "below": int(below.sum()),
            "below_fraction": float(below.sum() / max(1, ok.sum())),
            "max_shortfall_rel": float(short[ok].max()) if ok.any() else None,
            "median_abs_error_rel": float(np.median(np.abs(short[ok]))) if ok.any() else None}


def run_case(spec, args, cores):
    from ..certify.bounds import _certify_chunk
    name, sc, level = _case(spec)
    ms, C, off = _instances(sc, level, args.batch, args.seed)

    truth, Yt, st_t, _, _ = _pool_run(ms, C, off, cores, "MOSEK", args.truth_tol)
    ub_t = _certify_chunk(ms, C, off, Yt)["bound"]
    row = {"case": name, "level": ms.level, "n": ms.n, "batch": args.batch,
           "truth_solver": "MOSEK", "truth_tol": args.truth_tol, "truth_statuses": st_t,
           "truth_bracket_max": float(np.nanmax(ub_t - truth)), "margin_rel": args.margin,
           "solvers": {}}

    for spec_s in args.solvers.split(","):
        sname, _, tol = spec_s.partition(":")
        tol_v = float(tol) if tol else None
        vals, Y, st, wall, per = _pool_run(ms, C, off, cores, sname, tol_v)
        cert = _certify_chunk(ms, C, off, Y)["bound"]
        row["solvers"][spec_s] = {
            "tol": tol_v, "statuses": st, "per_instance_s_median": per,
            "bounds_per_s": args.batch / wall,
            "raw": _below(vals, truth, args.margin),
            "certified": _below(cert, truth, args.margin),
            "certified_excess_median": float(np.nanmedian(cert - truth)),
        }

    # BatchNPA: raw ADMM value and certified bound
    import jax.numpy as jnp
    from ..certify import certify_batch
    from ..solvers import ADMMSettings
    from ..solvers.admm_jax import BatchedADMM
    st = ADMMSettings(tol=args.tol, max_iter=args.max_iter)
    res = BatchedADMM(ms, st, dtype=getattr(jnp, args.dtype)).solve(C, off)
    cert = certify_batch(ms, C, off, res.dual_matrix)["bound"]
    row["solvers"]["BatchNPA"] = {
        "tol": args.tol, "dtype": args.dtype, "converged_fraction": float(res.converged.mean()),
        "raw": _below(res.primal_value, truth, args.margin),
        "certified": _below(cert, truth, args.margin),
        "certified_excess_median": float(np.median(cert - truth)),
    }
    return row, dataclasses.asdict(st)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", default="chsh:1,i3322:1+AB,cglmp3:1+AB,i3322:2")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cores", default="auto")
    p.add_argument("--truth-tol", type=float, default=1e-9)
    p.add_argument("--solvers", default="SCS,SCS:1e-6,MOSEK,CLARABEL",
                   help="comma list of NAME (solver defaults) or NAME:tol")
    p.add_argument("--margin", type=float, default=1e-7,
                   help="'below' means lower than the truth by more than margin*max(1,|truth|)")
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--tol", type=float, default=1e-5, help="BatchNPA ADMM tolerance")
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--log", nargs="?", const="", default=None, metavar="PATH")
    p.add_argument("--label", default="")
    args = p.parse_args(argv)
    cores = usable_cores() if args.cores == "auto" else int(args.cores)
    if args.dtype == "float64":
        import jax
        jax.config.update("jax_enable_x64", True)

    rows, admm = [], None
    for spec in args.cases.split(","):
        row, admm = run_case(spec.strip(), args, cores)
        rows.append(row)
        print(f"{row['case']} {row['level']} n={row['n']} B={row['batch']}  "
              f"truth bracket <= {row['truth_bracket_max']:.1e}", flush=True)
        for s, r in row["solvers"].items():
            print(f"   {s:12} raw below truth: {r['raw']['below']:4}/{r['raw']['n']} "
                  f"(max shortfall {r['raw']['max_shortfall_rel']:.1e})   "
                  f"certified below: {r['certified']['below']}/{r['certified']['n']}   "
                  f"certified excess median {r['certified_excess_median']:.1e}", flush=True)
    if args.log is not None:
        from .runlog import append_run
        rid = append_run("safety", {"args": vars(args), "admm": admm, "cores": cores}, rows,
                         label=args.label, path=args.log or None, argv=argv)
        print(f"# logged run {rid}")
    return rows


if __name__ == "__main__":
    main()
