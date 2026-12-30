"""Certified moment-selection lattice for I3322 (PASC27 Phase 4, timing benchmark).

Every subset S of the 21 level-2 words outside level 1 gives a relaxation: the moment
matrix on rows {level 1} ∪ S. This module solves all 2^21 of them up to the symmetry of
I3322, and certifies each one, so the timing counts certified bounds:

* Symmetry. The relabellings (party swap, input permutations, outcome flips) that fix the
  I3322 Collins–Gisin vector exactly form its stabilizer. An outcome flip P -> 1 - P maps a
  row word w to w' - w with w' already among the rows (level 1 is always present), so it
  acts trivially on subsets. The input permutations and the party swap permute the 21
  words, and a subset and its image give the same SDP value. Orbit representatives are the
  subsets with the smallest bitmask in their orbit.
* Solve. Each representative is solved on its own restricted moment structure with an
  interior-point solver (MOSEK by default, one thread per process).
* Certify. The PSD multiplier S of the solve gives Y = -S, which `certify_batch` turns
  into a rigorous upper bound on that restricted SDP (valid for any Y, see certify.bounds).
  A failed solve gets bound +inf.

Resumable: representatives are processed in numbered chunks, one .npz file each; a
chunk whose file exists is skipped. Nothing here is used by the default pipelines.

    python -m batchnpa.bench.lattice --out results/pasc27/lattice --workers 6
"""
from __future__ import annotations

import argparse
import json
import os
import time
from itertools import permutations, product
from pathlib import Path

import numpy as np

from ..builder import I3322_SCENARIO, build_moment_structure, objective_matrices
from ..builder.objectives import full_to_cg, i3322
from ..builder.reduce import ALICE, BOB

N_LEVEL1 = 7


# ---------------------------------------------------------------- symmetry
def _cg_to_full(sc, g):
    """A full coefficient tensor c[a,b,x,y] with full_to_cg(c) == g (binary outcomes):
    put the constant on p(11|00), marginals on p(0 1|x 0) / p(1 0|0 y)."""
    ia, ib = sc.inputs_a, sc.inputs_b
    from ..builder.objectives import _cg_index
    iA, iB, iAB = _cg_index(sc)
    c = np.zeros((2, 2, ia, ib))
    for x in range(ia):
        for y in range(ib):
            c[0, 0, x, y] = g[iAB(x, y, 0, 0)]
    # p_A(0|x) = p(00|x0) + p(01|x0): add the coefficient to both outcomes of b at y = 0
    for x in range(ia):
        c[0, 0, x, 0] += g[iA(x, 0)]
        c[0, 1, x, 0] += g[iA(x, 0)]
    for y in range(ib):
        c[0, 0, 0, y] += g[iB(y, 0)]
        c[1, 0, 0, y] += g[iB(y, 0)]
    c[:, :, 0, 0] += g[0]          # sum_ab p(ab|00) = 1
    return c


def _act(c, swap, pa, pb, sa, sb):
    """Coefficient tensor of the relabelled Bell operator: A_x^a -> A_{pa[x]}^{a xor sa[x]},
    B_y^b -> B_{pb[y]}^{b xor sb[y]}, then the parties swapped if `swap`."""
    out = np.zeros_like(c)
    ia, ib = c.shape[2], c.shape[3]
    for a, b, x, y in product(range(2), range(2), range(ia), range(ib)):
        out[a ^ sa[x], b ^ sb[y], pa[x], pb[y]] = c[a, b, x, y]
    if swap:
        out = out.transpose(1, 0, 3, 2)
    return out


def stabilizer(g=None, sc=I3322_SCENARIO):
    """Relabellings fixing the CG vector g exactly. Returns (elements, word action):
    elements is a list of (swap, pa, pb, sa, sb); the word action keeps (swap, pa, pb)."""
    g = i3322() if g is None else np.asarray(g, dtype=np.float64)
    c = _cg_to_full(sc, g)
    assert np.array_equal(full_to_cg(sc, c), g)
    ia, ib = sc.inputs_a, sc.inputs_b
    els = []
    for swap in (False, True):
        for pa in permutations(range(ia)):
            for pb in permutations(range(ib)):
                for sa in product((0, 1), repeat=ia):
                    for sb in product((0, 1), repeat=ib):
                        if np.array_equal(full_to_cg(sc, _act(c, swap, pa, pb, sa, sb)), g):
                            els.append((swap, pa, pb, sa, sb))
    return els


def word_permutations(ms, elements):
    """(E, 21) int: image index (0..20 among the rows beyond level 1) of each candidate
    word under each element's input permutation / party swap."""
    words = ms.words
    index = {w: i for i, w in enumerate(words)}
    cand = words[N_LEVEL1:]
    perms = set()
    for swap, pa, pb, _, _ in elements:
        img = []
        for w in cand:
            letters = [(p, (pa if p == ALICE else pb)[x], o) for p, x, o in w]
            if swap:
                letters = [(BOB if p == ALICE else ALICE, x, o) for p, x, o in letters]
            new = tuple([l for l in letters if l[0] == ALICE] + [l for l in letters if l[0] == BOB])
            img.append(index[new] - N_LEVEL1)
        perms.add(tuple(img))
    P = np.array(sorted(perms), dtype=np.int64)
    assert all(sorted(p) == list(range(len(cand))) for p in P)
    return P


def orbit_representatives(P):
    """Orbit representatives of all 2^L subsets under the word permutations P (E, L):
    returns (reps uint32 sorted, orbit sizes)."""
    L = P.shape[1]
    m = np.arange(1 << L, dtype=np.uint32)
    canon = m.copy()
    for p in P:
        img = np.zeros_like(m)
        for i in range(L):
            img |= ((m >> np.uint32(i)) & np.uint32(1)) << np.uint32(p[i])
        np.minimum(canon, img, out=canon)
    reps, sizes = np.unique(canon, return_counts=True)
    return reps, sizes


def popcount(m):
    m = np.asarray(m, dtype=np.uint32)
    return np.unpackbits(m.view(np.uint8).reshape(-1, 4), axis=1).sum(1)


# ---------------------------------------------------------------- worker
_W: dict = {}


def _init(solver, tol):
    from ..solvers.reference import solver_kwargs
    _W["ms"] = build_moment_structure(I3322_SCENARIO, "2")
    _W["g"] = i3322()[None]
    _W["solver"], _W["kwargs"] = solver, solver_kwargs(solver, 1, tol)


def _solve_masks(masks):
    """(mask, primal value, certified bound, solver wall s, certify s) per mask."""
    import cvxpy as cp
    from ..builder.masks import restrict
    from ..certify.bounds import certify_batch

    L2 = _W["ms"]
    out = []
    for mk in masks:
        rows = list(range(N_LEVEL1)) + [N_LEVEL1 + i for i in range(21) if (int(mk) >> i) & 1]
        ms = restrict(L2, np.array(rows))
        C, off = objective_matrices(ms, _W["g"])
        n = ms.n
        X = cp.Variable((n, n), symmetric=True)
        psd = X >> 0
        cons, first = [psd], {}
        for i in range(n):
            for j in range(i, n):
                gi = int(ms.cls[i, j])
                if ms.fixed_mask[gi]:
                    cons.append(X[i, j] == ms.fixed_vals[gi])
                elif gi in first:
                    cons.append(X[i, j] == X[first[gi]])
                else:
                    first[gi] = (i, j)
        prob = cp.Problem(cp.Maximize(cp.sum(cp.multiply(C[0], X)) + float(off[0])), cons)
        t0 = time.perf_counter()
        try:
            v = float(prob.solve(solver=_W["solver"], **_W["kwargs"]))
        except Exception:  # noqa: BLE001 - recorded as a failed solve (bound +inf)
            v = float("nan")
        t1 = time.perf_counter()
        bound = float("inf")
        if psd.dual_value is not None:
            Y = -np.asarray(psd.dual_value, dtype=np.float64)
            if np.isfinite(Y).all():
                bound = float(certify_batch(ms, C, off, Y[None], workers=1)["bound"][0])
        out.append((int(mk), v, bound, t1 - t0, time.perf_counter() - t1))
    return out


# ---------------------------------------------------------------- runner
def run(out: Path, workers: int, solver: str = "MOSEK", tol: float = 1e-9,
        chunk: int = 4096, sub: int = 64, limit: int | None = None):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from ..solvers.reference import THREAD_ENV

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ms = build_moment_structure(I3322_SCENARIO, "2")
    els = stabilizer()
    P = word_permutations(ms, els)
    reps, sizes = orbit_representatives(P)
    t_orbits = time.perf_counter() - t0
    np.savez(out / "orbits.npz", reps=reps, sizes=sizes, word_perms=P)
    meta = {"stabilizer_order": len(els), "word_action_order": len(P), "n_subsets": int(sizes.sum()),
            "n_orbits": int(len(reps)), "orbit_seconds": t_orbits, "solver": solver, "tol": tol,
            "workers": workers, "chunk": chunk}
    print(json.dumps(meta), flush=True)
    todo = reps if limit is None else reps[:limit]
    os.environ.update({k: "1" for k in THREAD_ENV})
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                             initializer=_init, initargs=(solver, tol)) as ex:
        for c0 in range(0, len(todo), chunk):
            f = out / f"chunk_{c0 // chunk:05d}.npz"
            if f.exists():
                continue
            part = todo[c0:c0 + chunk]
            tc = time.perf_counter()
            res = [r for fu in [ex.submit(_solve_masks, part[s:s + sub]) for s in range(0, len(part), sub)]
                   for r in fu.result()]
            wall = time.perf_counter() - tc
            a = np.array(res, dtype=np.float64)
            np.savez(f, mask=a[:, 0].astype(np.uint32), value=a[:, 1], bound=a[:, 2],
                     solve_s=a[:, 3], certify_s=a[:, 4], wall=wall)
            print(f"chunk {c0 // chunk}: {len(part)} in {wall:.1f} s "
                  f"({len(part) / wall:.1f}/s), inf bounds {np.isinf(a[:, 2]).sum()}", flush=True)
    meta["run_seconds_this_call"] = time.perf_counter() - t0
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def summarize(out: Path):
    """Per-k best certified bound and best primal value, weighted counts, timings."""
    o = np.load(out / "orbits.npz")
    size = dict(zip(o["reps"].tolist(), o["sizes"].tolist()))
    fs = sorted(out.glob("chunk_*.npz"))
    d = {k: np.concatenate([np.load(f)[k] for f in fs]) for k in ("mask", "value", "bound", "solve_s", "certify_s")}
    walls = [float(np.load(f)["wall"]) for f in fs]
    k = popcount(d["mask"])
    gap = d["bound"] - d["value"]
    rows = []
    for kk in range(22):
        s = k == kk
        if not s.any():
            continue
        i = np.argmin(np.where(s, d["bound"], np.inf))
        rows.append({"k": kk, "orbits": int(s.sum()),
                     "subsets": int(sum(size[int(m)] for m in d["mask"][s])),
                     "best_bound": float(d["bound"][i]), "best_value": float(np.nanmin(np.where(s, d["value"], np.inf))),
                     "best_mask": int(d["mask"][i])})
    summ = {"orbits_done": int(len(d["mask"])), "of": int(len(o["reps"])),
            "inf_bounds": int(np.isinf(d["bound"]).sum()),
            "gap_bound_minus_value": {"median": float(np.nanmedian(gap[np.isfinite(gap)])),
                                      "max": float(np.nanmax(gap[np.isfinite(gap)])),
                                      "min": float(np.nanmin(gap[np.isfinite(gap)]))},
            "wall_s": float(sum(walls)), "solve_s_sum": float(d["solve_s"].sum()),
            "certify_s_sum": float(d["certify_s"].sum()),
            "seconds_per_certified_bound": float(sum(walls) / len(d["mask"])),
            "per_k": rows}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("results/pasc27/lattice"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--solver", default="MOSEK")
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=None, help="only the first N representatives")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if not a.summarize:
        run(a.out, a.workers, a.solver, a.tol, a.chunk, limit=a.limit)
    print(json.dumps(summarize(a.out), indent=1))


if __name__ == "__main__":
    main()
