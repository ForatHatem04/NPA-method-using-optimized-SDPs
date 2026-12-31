r"""What the certified lattice says: best subset per size, thresholds, and pruning power.

    python -m batchnpa.lattice.analyze results/pasc27/lattice

Monotonicity (used throughout). If S is a subset of T, every point feasible for T is
feasible for S (X_SS is a principal submatrix of X_TT), so beta_T <= beta_S. Hence
upper[T] <= min over subsets of T, and lower[S] >= max over supersets of S; both
transforms run over all 2^N subsets in N 2^N steps and keep the bounds proven.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .symmetry import popcount


def subset_min(a: np.ndarray, N: int) -> np.ndarray:
    """out[T] = min of a[S] over all S subset of T."""
    a = a.copy().reshape((2,) * N)
    for ax in range(N):
        hi = np.moveaxis(a, ax, 0)
        np.minimum(hi[1], hi[0], out=hi[1])
    return a.reshape(-1)


def superset_max(a: np.ndarray, N: int) -> np.ndarray:
    """out[S] = max of a[T] over all T containing S."""
    a = a.copy().reshape((2,) * N)
    for ax in range(N):
        hi = np.moveaxis(a, ax, 0)
        np.maximum(hi[0], hi[1], out=hi[0])
    return a.reshape(-1)


def full_table(d: dict, canonical: np.ndarray, N: int):
    """(lower, upper) for all 2^N subsets from the per-orbit table, tightened by
    monotonicity. Raises if two proven bounds contradict each other."""
    pos = np.full(1 << N, -1, np.int64)
    pos[d["bits"]] = np.arange(len(d["bits"]))
    p = pos[canonical]
    if (p < 0).any():
        raise ValueError("the table does not cover every orbit")
    lo, up = superset_max(d["lower"][p], N), subset_min(d["upper"][p], N)
    if (lo > up).any():
        raise AssertionError("a proven lower bound exceeds a proven upper bound")
    return lo, up


def best_per_k(lo, up, canonical, N, eps=1e-6):
    """For every k: the interval of min_{|S| = k} beta_S, the best subset found, and the
    orbits that cannot be excluded as optimal (lower <= best upper)."""
    k = popcount(np.arange(1 << N))
    rows = []
    for kk in range(N + 1):
        ids = np.flatnonzero(k == kk)
        u = up[ids]
        best = ids[u.argmin()]
        lo_min = lo[ids].min()                        # proven: no subset of size k is below
        tie = np.unique(canonical[ids[lo[ids] <= up[best]]])
        others = ids[canonical[ids] != canonical[best]]
        gap = lo[others].min() - up[best] if len(others) else np.inf
        rows.append({"k": kk, "best_bits": int(canonical[best]), "lower": float(lo_min),
                     "upper": float(up[best]), "orbits_not_excluded": int(len(tie)),
                     "unique_optimum": bool(gap > 0),
                     "tied_within_eps": int(np.unique(canonical[ids[up[ids] <= lo_min + eps]]).size)})
    return rows


def thresholds(rows, v1, v2, eps=(0.05, 0.01)):
    """Smallest k whose optimum is proven within a fraction eps of the level-1 to level-2
    gap (metric of arXiv:2607.14755), and the largest k proven not to reach it. v1 and v2
    are (lower, upper) of the two levels."""
    out = {}
    for e in eps:
        reach = [r["k"] for r in rows if r["upper"] <= v2[0] + e * (v1[0] - v2[1])]
        miss = [r["k"] for r in rows if r["lower"] > v2[1] + e * (v1[1] - v2[0])]
        out[f"{e:g}"] = {"k_star": min(reach), "proven_too_small": max(miss) if miss else None}
    return out


def solves_needed(lo, up, canonical, N, eps, order="middle"):
    """How many orbit SDPs settle the whole lattice to width eps when every result is
    propagated by monotonicity: orbits are visited level by level (bisecting k), and an
    orbit whose propagated interval is already narrower than eps is skipped."""
    k = popcount(np.arange(1 << N))
    reps = np.flatnonzero(canonical == np.arange(1 << N))
    levels, todo = [], [(0, N)]
    while todo:                                        # breadth-first bisection of 0..N
        a, b = todo.pop(0)
        if a > b:
            continue
        m = (a + b) // 2
        levels.append(m)
        todo += [(a, m - 1), (m + 1, b)]
    levels = [0, N] + [x for x in levels if x not in (0, N)]
    L, Uu = np.full(1 << N, -np.inf), np.full(1 << N, np.inf)
    n = 0
    for kk in levels:
        ids = reps[k[reps] == kk]
        need = ids[~(Uu[ids] - L[ids] <= eps)]
        n += len(need)
        solved = np.isin(canonical, need)
        L[solved], Uu[solved] = lo[solved], up[solved]
        L, Uu = superset_max(L, N), subset_min(Uu, N)
    return n


def main(argv=None):
    from ..builder import I3322_SCENARIO, build_moment_structure, candidate_rows, i3322
    from .symmetry import orbit_table, row_action, stabilizer
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", type=Path)
    args = p.parse_args(argv)
    ms = build_moment_structure(I3322_SCENARIO, "2")
    perms = row_action(ms, stabilizer(ms, i3322()))
    N = 21
    can = orbit_table(perms, N)["canonical"]
    with np.load(args.dir / "lattice.npz") as z:
        d = {k: z[k] for k in z.files}
    lo, up = full_table(d, can, N)
    rows = best_per_k(lo, up, can, N)
    names = ["".join(f"{'AB'[o[0]]}{o[1]}" for o in ms.words[r]) for r in candidate_rows(ms)]
    for r in rows:
        r["best_words"] = [names[j] for j in range(N) if r["best_bits"] >> j & 1]
    v1, v2 = (lo[0], up[0]), (lo[-1], up[-1])
    w = up - lo
    k = popcount(np.arange(1 << N))
    res = {"level1": list(map(float, v1)), "level2": list(map(float, v2)),
           "width_after_propagation": {"median": float(np.median(w)), "max": float(w.max())},
           "best_per_k": rows, "thresholds": thresholds(rows, v1, v2),
           "subsets_at_level1_value": int((lo >= v1[0] - 1e-6).sum()),
           "subsets_at_level2_value": int((up <= v2[1] + 1e-6).sum()),
           "quantiles_per_k": [[float(np.percentile(up[k == kk], q)) for q in (0, 25, 50, 75, 100)]
                               for kk in range(N + 1)],
           "orbit_sdps_needed": {f"{e:g}": solves_needed(lo, up, can, N, e) for e in (1e-5, 1e-4, 1e-3)}}
    (args.dir / "analysis.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"level 1 in [{v1[0]:.9f}, {v1[1]:.9f}], level 2 in [{v2[0]:.9f}, {v2[1]:.9f}]")
    for r in rows:
        print(f"k={r['k']:2d}  [{r['lower']:.8f}, {r['upper']:.8f}]  not excluded: "
              f"{r['orbits_not_excluded']:6d}  {' '.join(r['best_words'])}")
    print({k_: v for k_, v in res.items() if k_ not in ("best_per_k", "quantiles_per_k")})
    return res


if __name__ == "__main__":
    main()
