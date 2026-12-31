"""Escalation 1+AB -> 2: cold start, warm start from the lifted 1+AB state, or one
level-2-shaped batch in which a mask is switched from 1+AB to 2.

    python -m batchnpa.bench.escalate --n 4096 --family full

Census rule: an instance is settled when its certified bound is <= L + delta (L - L_min).
All variants must give the same labels. The interior-point pipeline is the reference."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--family", default="full", choices=["full", "mixed"])
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--delta", type=float, default=1e-4)
    p.add_argument("--max-iter", type=int, default=4000)
    p.add_argument("--cores", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("results/pasc27/escalation"))
    args = p.parse_args(argv)
    from ..parallel.devices import batch_devices, configure_cpu_devices
    configure_cpu_devices(args.cores)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from ..builder import (I3322_SCENARIO as sc, build_moment_structure, correlator_marginal_batch,
                           deterministic_points, level_mask, objective_matrices, random_batch)
    from ..solvers import ADMMSettings
    from ..solvers.admm_jax import BatchedADMM, lift_state
    from ..solvers.ipm import BatchedIPM
    from ..certify import certify_batch
    cg = random_batch(sc, args.n) if args.family == "full" else correlator_marginal_batch(sc, args.n, args.lam)
    v = cg @ deterministic_points(sc).T
    L, thr = v.max(1), v.max(1) + args.delta * (v.max(1) - v.min(1))
    a, b = build_moment_structure(sc, "1+AB"), build_moment_structure(sc, "2")
    Ca, off = objective_matrices(a, cg)
    Cb, _ = objective_matrices(b, cg)
    st = lambda B: ADMMSettings(tol=args.tol, max_iter=args.max_iter, slots=max(args.cores, B // 4),
                                fallback_after=None, cert_every=100)
    dev = batch_devices("all")
    sa = BatchedADMM(a, st(args.n), dtype=jnp.float64, devices=dev)
    sa.warmup(args.n)
    ra, ca, ta = sa.solve_certify(Ca, off, target=thr)
    open_ = np.flatnonzero(ca["bound"] > thr)
    out = {"n": args.n, "family": args.family, "stage_1AB": {"s": ta["total_s"], "open": len(open_),
                                                             "iters": int(ra.iters.sum())}}
    labels = {}
    m = len(open_)
    for name, init in (("cold", None), ("warm", lift_state(a, b, ra, open_)),
                       ("warm_keep_rho", lift_state(a, b, ra, open_, keep_rho=True))):
        sb = BatchedADMM(b, st(m), dtype=jnp.float64, devices=dev)
        sb.warmup(m)
        r, c, t = sb.solve_certify(Cb[open_], off[open_], target=thr[open_], init=init)
        labels[name] = c["bound"] <= thr[open_]
        out[name] = {"s": t["total_s"], "iters_total": int(r.iters.sum()),
                     "iters_median": float(np.median(r.iters)), "converged": float(r.converged.mean()),
                     "settled": int(labels[name].sum())}
    # in place: the 1+AB stage itself runs as a mask of the level-2 template
    k = min(args.n, 512)
    si = BatchedADMM(b, st(k), dtype=jnp.float64, devices=dev)
    si._masked = True
    si.warmup(k)
    _, _, t = si.solve_certify(Cb[:k], off[:k], target=thr[:k], mask=np.tile(level_mask(b, "1+AB"), (k, 1)))
    s2 = BatchedADMM(a, st(k), dtype=jnp.float64, devices=dev)
    s2.warmup(k)
    _, _, t2 = s2.solve_certify(Ca[:k], off[:k], target=thr[:k])
    out["masked_1AB_in_level2_template"] = {"instances": k, "s": t["total_s"], "own_shape_s": t2["total_s"],
                                            "slowdown": t["total_s"] / t2["total_s"]}
    t0 = time.perf_counter()
    ia, ib = BatchedIPM(a), BatchedIPM(b)
    q = ia.solve(Ca, off)
    ub = certify_batch(a, Ca, off, q.Y, workers=1)["bound"]
    o = np.flatnonzero(ub > thr)
    ub[o] = certify_batch(b, Cb[o], off[o], ib.solve(Cb[o], off[o]).Y, workers=1)["bound"]
    out["ipm_one_core"] = {"s": time.perf_counter() - t0, "open_after_1AB": len(o),
                           "open_after_2": int((ub > thr).sum())}
    ref = ub[open_] <= thr[open_]
    out["labels_different_from_ipm"] = {k_: int((x != ref).sum()) for k_, x in labels.items()}
    print(json.dumps(out, indent=1))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.family}_{args.n}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    main()
