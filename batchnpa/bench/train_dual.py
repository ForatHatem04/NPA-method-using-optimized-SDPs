"""Train the certificate predictor of screen.dual_predict.

    python -m batchnpa.bench.train_dual

Objectives of the three atlas families (seeds from 12,000,000 on, which no benchmark uses) that the closed form does not
settle are solved at 1+AB. Where the optimum is the local value, the dual matrix in deviation coordinates is a
training target, if it is positive definite after its group sums are set exactly. Ridge regression by normal
equations: one model for all rows, and one per k-means cluster, fitted on the rows that have the cluster among
their two nearest. The result is a 2 MB file of 32-bit weights.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from ..screen import dual_predict as dp

ROWS = ((0.25, 4, 12_000_000), (1.0, 3, 13_000_000), (None, 3, 14_000_000))         # family, batches of 65,536, first seed


def rows(lam, n, seed):
    """Standard coordinates of the objectives that the closed form leaves open."""
    from ..builder import I3322_SCENARIO as sc
    from ..builder import correlator_marginal_batch, deterministic_points, random_batch
    from ..certify.decide import local_range
    from ..screen import flow
    cg = random_batch(sc, n, seed) if lam is None else correlator_marginal_batch(sc, n, lam, seed)
    R = local_range(cg, deterministic_points(sc))
    cg = cg[~R.settled(R.lo, flow.upper(cg))]
    return dp.coordinates(cg)[0]


def targets(x, solver):
    """(free entries (B, 63), usable (B,)) from 1+AB solutions of the objectives with best point 0 and value 0."""
    from ..builder import objective_matrices
    L = dp.layout()
    C, off = objective_matrices(L.ms, np.concatenate([np.zeros((len(x), 1)), -x], 1))
    Z = -solver.solve(C, off).Y[:, 1:, 1:]
    e = Z[:, L.row, L.col]
    have = np.zeros((len(x), 57))
    np.add.at(have.T, L.group, (e * L.weight).T)
    need = np.zeros((len(x), 57))
    need[:, L.code] = x
    e = e + ((need - have) / L.count)[:, L.group]                         # spread the residual over each group
    free = e[:, L.free]
    return free, np.linalg.eigvalsh(L.complete(free, x))[:, 0] > 1e-9


def fit(x, y, ridge=1e-6):
    from scipy.linalg import solve
    G, H = 0.0, 0.0
    for s in range(0, len(x), 20000):
        f = dp.features(x[s:s + 20000])
        G, H = G + f.T @ f, H + f.T @ y[s:s + 20000]
    return solve(G + ridge * len(x) / 50000 * np.eye(len(G)), H, assume_a="pos")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clusters", type=int, default=8)
    p.add_argument("--out", default=str(dp.WEIGHTS))
    args = p.parse_args(argv)
    from scipy.cluster.vq import kmeans2
    from ..solvers.ipm_native import make_ipm
    t0 = time.perf_counter()
    solver = make_ipm(dp.layout().ms, 1e-8)
    X, Y = [], []
    for lam, batches, seed in ROWS:
        for b in range(batches):
            x = rows(lam, 65536, seed + 65536 * b)
            y, ok = targets(x, solver)
            X.append(x[ok]), Y.append(y[ok])
    X, Y = np.concatenate(X), np.concatenate(Y)
    rng = np.random.default_rng(0)
    centers, _ = kmeans2(X[rng.choice(len(X), 30000, replace=False)], args.clusters, seed=1, minit="++")
    near = np.argsort(((X[:, None] - centers[None]) ** 2).sum(2), 1)[:, :2]
    W = [fit(X[(near == k).any(1)], Y[(near == k).any(1)]) for k in range(args.clusters)] + [fit(X, Y)]
    W = np.pad(np.stack(W), ((0, 0), (0, 0), (0, 1))).astype(np.float32)
    np.savez_compressed(args.out, W=W, centers=centers, rows=len(X), seeds=str(ROWS))
    print(f"{len(X)} targets, {len(W)} models, {time.perf_counter() - t0:.1f} s, wrote {args.out}")


if __name__ == "__main__":
    main()
