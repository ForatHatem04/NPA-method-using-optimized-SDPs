"""Follow-up of the atlas: instances with a gap between explicit strategies and level 2.

    python -m batchnpa.bench.open_cases results/pasc27/atlas/mixed0.25_n16384.json

For every ranked open instance: certified upper bounds at 1+AB+AAB+ABB (n = 52) and level 3
(n = 88), and proven lower bounds from see-saw strategies in dimension 2, 3 and 4 with many
restarts. "closed": the interval is within delta of the range, so the quantum value is known.
A positive gain of dimension 3 or 4 over qubits is a proven better strategy, but the qubit search is
heuristic, so it only suggests that qubits are not enough.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

_O: dict = {}


def _upper(job):
    from ..builder import I3322_SCENARIO, build_moment_structure, objective_matrices
    from ..certify import certify_batch
    from ..solvers.ipm import BatchedIPM
    level, cg = job
    if level not in _O:
        ms = build_moment_structure(I3322_SCENARIO, level)
        _O[level] = ms, BatchedIPM(ms, 1e-8)
    ms, s = _O[level]
    C, off = objective_matrices(ms, cg[None])
    return float(certify_batch(ms, C, off, s.solve(C, off).Y, workers=1)["bound"][0])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--restarts", type=int, default=64)
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--delta", type=float, default=1e-4)
    p.add_argument("--out", type=Path, default=Path("results/pasc27/atlas/open_cases.json"))
    args = p.parse_args(argv)
    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor
    from ..solvers.reference import THREAD_ENV
    os.environ.update({k: "1" for k in THREAD_ENV})
    import jax
    jax.config.update("jax_enable_x64", True)
    from ..builder import I3322_SCENARIO as sc, deterministic_points
    from ..certify.verified import gamma
    from ..screen.geometry import cg_to_corr
    from ..screen.library import safe_sum_down
    from ..screen.seesaw import seesaw, strategy_points
    rows, seen = [], False
    for f in args.files:
        for r in json.loads(f.read_text())["open_ranked"]:
            if r["name"] == "i3322":
                if seen:
                    continue
                seen = True
            rows.append({"source": f.stem, "name": r["name"], "cg": r["cg"], "level2": r["upper"]})
    cg = np.array([r["cg"] for r in rows])
    v = cg @ deterministic_points(sc).T
    rng = v.max(1) - v.min(1)
    d0, d, err = cg_to_corr(sc, cg)
    low = {}
    for dim in (2, 3, 4):
        Psi, A, B, _ = seesaw(sc, d, dim, args.restarts, args.iters, seed=99 + dim, chunk=max(1, min(8, len(d))))
        y, e = strategy_points(Psi, A, B)
        m = np.abs(d).sum(1) * e + 4 * gamma(17) * (np.abs(d) * np.abs(y)).sum(1)
        low[dim] = safe_sum_down(d0, (d * y).sum(1), -m, -err)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
        u52 = np.array(list(ex.map(_upper, [("1+AB+AAB+ABB", c) for c in cg])))
        u88 = np.array(list(ex.map(_upper, [("3", c) for c in cg])))
    for k, r in enumerate(rows):
        lo = max(low[q][k] for q in low)
        up = min(r["level2"], u52[k], u88[k])
        r.update(local=float(v[k].max()), range=float(rng[k]), qubit=float(low[2][k]), qutrit=float(low[3][k]),
                 ququart=float(low[4][k]), level_1AB_AAB_ABB=float(u52[k]), level3=float(u88[k]),
                 gap_level2_rel=float((r["level2"] - low[2][k]) / rng[k]),
                 gap_final_rel=float((up - lo) / rng[k]),
                 higher_dimension_gain_rel=float((max(low[3][k], low[4][k]) - low[2][k]) / rng[k]),
                 closed=bool(up - lo <= args.delta * rng[k]))
        print(f"{r['source']:20s} {r['name']:13s} L2-qubit {r['gap_level2_rel']:.1e}  L3-best {r['gap_final_rel']:.1e}  "
              f"dim 3,4 gain {r['higher_dimension_gain_rel']:+.1e}  {'closed' if r['closed'] else 'open'}", flush=True)
    args.out.write_text(json.dumps(rows, indent=1) + "\n")
    c = sum(r["closed"] for r in rows)
    print(f"# {len(rows)} cases: {c} closed at level 3, {len(rows) - c} still open")
    return rows


if __name__ == "__main__":
    main()
