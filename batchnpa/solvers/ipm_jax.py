r"""The interior-point method of solvers.ipm in JAX, for accelerators (FP64).

Same mathematics as solvers.ipm (read that first): HKM direction, Mehrotra
predictor-corrector, exact affine feasibility from Gamma0, Schur matrix M = V V^T. The whole
batch runs in one jitted while_loop of dense batched kernels (Cholesky, triangular solve,
matrix products), so there is no host synchronisation until the batch is finished. That is
affordable here because the iteration counts of a batch are nearly equal; finished instances
are frozen, and the best iterate of every instance is returned.

Masked instances run in the full template (rows outside S are decoupled identity blocks),
which keeps one compiled shape for every row set. On a CPU use solvers.ipm: it packs masked
instances to their own size and its blocks fit the cache.
"""
from __future__ import annotations

import time

import numpy as np

from ..builder.moment import MomentStructure
from ..certify.bounds import group_sums
from .ipm import IPMResult


def _build(ms: MomentStructure, tol: float, max_iter: int, patience: int):
    import jax
    import jax.numpy as jnp
    from jax.scipy.linalg import solve_triangular

    n = ms.n
    free = np.flatnonzero(~ms.fixed_mask)
    m = len(free)
    col = np.full(ms.G, m)                                  # fixed groups -> dummy variable m
    col[free] = np.arange(m)
    c = col[ms.cls]
    flat = jnp.asarray(c.ravel())
    F0 = jnp.asarray(np.where(c == m, ms.fixed_vals[ms.cls], 0.0))
    p, q = np.divmod(np.arange(n * n), n)
    order = np.argsort(p * (m + 1) + c.ravel(), kind="stable")
    to = jnp.asarray((p * (m + 1) + c.ravel())[order])
    src = jnp.asarray(q[order])
    eye = jnp.eye(n)

    T = lambda A: jnp.swapaxes(A, -1, -2)
    sym = lambda A: 0.5 * (A + T(A))
    total = lambda A: jax.ops.segment_sum(A.reshape(A.shape[0], -1).T, flat, num_segments=m + 1)[:m].T
    matrix = lambda v: jnp.pad(v, ((0, 0), (0, 1)))[:, flat].reshape(-1, n, n)
    inv_lower = lambda L: solve_triangular(L, jnp.broadcast_to(eye, L.shape), lower=True)

    def schur(P, Q, unused):
        B = P.shape[0]
        FQ = jax.ops.segment_sum(jnp.swapaxes(Q[:, src], 0, 1), to, num_segments=n * (m + 1),
                                 indices_are_sorted=True)                         # (p k, b, j)
        FQ = FQ.reshape(n, m + 1, B, n)[:, :m].transpose(2, 0, 1, 3).reshape(B, n, m * n)
        V = (P @ FQ).reshape(B, n, m, n).transpose(0, 2, 1, 3).reshape(B, m, n * n)
        M = V @ T(V)
        i = jnp.arange(m)
        d = M[:, i, i]
        return M.at[:, i, i].set(jnp.where(unused, 1.0, d * (1 + 1e-15)))

    def max_step(Pinv, D):
        lam = jnp.linalg.eigvalsh(sym(Pinv @ D @ T(Pinv)))[:, 0]
        return jnp.where(lam < 0, -1.0 / jnp.minimum(lam, -1e-300), jnp.inf)

    def run(w, y, Z, mask):
        M3 = mask[:, :, None] & mask[:, None, :]
        pad = jnp.where(M3, 0.0, eye)                       # identity on the rows outside S
        size = mask.sum(axis=1).astype(w.dtype)
        unused = total(M3.astype(w.dtype)) == 0
        cut = lambda A: jnp.where(M3, A, 0.0)

        def cond(s):
            return (s["it"] <= max_iter) & s["live"].any()

        def body(s):
            y, Z, live = s["y"], s["Z"], s["live"]
            X = cut(F0 + matrix(y)) + pad
            XZ = (X * Z).sum(axis=(1, 2))
            rd = w + total(Z)
            g = (jnp.abs(XZ) + jnp.abs(rd).sum(axis=1)) / (1 + jnp.abs((w * y).sum(axis=1)))
            better = live & (g < s["bg"])
            b3 = better[:, None, None]
            by, bZ = jnp.where(better[:, None], y, s["by"]), jnp.where(b3, Z, s["bZ"])
            bg, bi = jnp.where(better, g, s["bg"]), jnp.where(better, s["it"], s["bi"])
            Lx, Lz = jnp.linalg.cholesky(X), jnp.linalg.cholesky(Z + pad)
            Lxi, Lzi = inv_lower(Lx), inv_lower(Lz)
            Xi = cut(T(Lxi) @ Lxi)
            Ls = jnp.linalg.cholesky(schur(cut(Lxi), cut(Lz), unused))
            ok = jnp.isfinite(Ls[:, -1, -1]) & jnp.isfinite(Lxi[:, -1, -1]) & jnp.isfinite(Lzi[:, -1, -1])
            live = live & ok & (bg > tol) & (s["it"] - bi < patience)

            def sol(r):
                u = solve_triangular(Ls, r[:, :, None], lower=True)
                return solve_triangular(Ls, u, lower=True, trans=1)[:, :, 0]
            mu = XZ / size
            dX = cut(matrix(sol(w)))
            dZ = -Z - sym(Xi @ dX @ Z)
            ap, ad = jnp.minimum(1.0, max_step(Lxi, dX)), jnp.minimum(1.0, max_step(Lzi, dZ))
            aff = ((X + ap[:, None, None] * dX) * (Z + ad[:, None, None] * dZ)).sum(axis=(1, 2)) / size
            a = jnp.minimum(ap, ad)                         # solvers.ipm.centering_rule
            power, step = jnp.maximum(1.0, 3.0 * a ** 2), 0.9 + 0.09 * a
            sm = mu * jnp.clip((jnp.maximum(aff, 0) / mu) ** power, 1e-6, 1.0)
            H = sym(Xi @ dX @ dZ)
            dy = sol(w + sm[:, None] * total(Xi) - total(H))
            dX = cut(matrix(dy))
            dZ = sm[:, None, None] * Xi - Z - sym(Xi @ dX @ Z) - H
            ap = jnp.minimum(1.0, step * max_step(Lxi, dX))
            ad = jnp.minimum(1.0, step * max_step(Lzi, dZ))
            yn, Zn = y + ap[:, None] * dy, cut(sym(Z + ad[:, None, None] * dZ))
            return {"y": jnp.where(live[:, None], yn, y), "Z": jnp.where(live[:, None, None], Zn, Z),
                    "by": by, "bZ": bZ, "bg": bg, "bi": bi, "live": live, "it": s["it"] + 1}

        B = w.shape[0]
        s = {"y": y, "Z": Z, "by": y, "bZ": Z, "bg": jnp.full(B, jnp.inf), "bi": jnp.zeros(B, int),
             "live": jnp.ones(B, bool), "it": 0}
        s = jax.lax.while_loop(cond, body, s)
        return s["by"], s["bZ"], s["bg"], s["bi"], s["it"]

    return jax.jit(run), free


class BatchedIPMJax:
    """Same interface as solvers.ipm.BatchedIPM.solve. Needs jax_enable_x64."""

    def __init__(self, ms: MomentStructure, tol: float = 1e-8, max_iter: int = 40,
                 patience: int = 3, batch: int | None = None, device=None):
        """batch: instances per device call (default: as many as keep V within 2 GB)."""
        import jax
        if not jax.config.jax_enable_x64:
            raise RuntimeError("the interior-point solver needs FP64: "
                               "jax.config.update('jax_enable_x64', True)")
        from ..screen.geometry import interior_point
        self.ms, self.tol, self.device = ms, tol, device
        self.G0, self.mu0 = interior_point(ms)
        self.g0 = np.zeros(ms.G)
        self.g0[ms.cls.ravel()] = self.G0.ravel()
        self._run, self.free = _build(ms, tol, max_iter, patience)
        self.batch = batch or max(1, min(4096, int(2e9 // (8 * len(self.free) * ms.n ** 2))))

    def solve(self, C: np.ndarray, offset=None, mask: np.ndarray | None = None) -> IPMResult:
        import jax
        ms, B = self.ms, len(C)
        t0 = time.perf_counter()
        offset = np.zeros(B) if offset is None else np.broadcast_to(np.asarray(offset, float), (B,))
        w = group_sums(ms, np.asarray(C, dtype=np.float64))[:, self.free]
        mask = np.ones((B, ms.n), bool) if mask is None else np.asarray(mask, bool)
        M3 = mask[:, :, None] & mask[:, None, :]
        if np.any((group_sums(ms, M3.astype(float))[:, self.free] == 0) & (w != 0)):
            raise ValueError("the objective uses a moment outside the masked block")
        scale = np.maximum(np.abs(w).max(axis=1), 1e-300)
        ws = w / scale[:, None]
        Z = np.where(M3, np.eye(ms.n), 0.0) * (np.maximum(1.0, np.abs(ws).sum(axis=1))
                                               / mask.sum(axis=1) ** 0.5)[:, None, None]
        y0 = np.tile(self.g0[self.free], (B, 1))
        put = (lambda a: jax.device_put(a, self.device)) if self.device is not None else jax.numpy.asarray
        P = min(self.batch, B)
        parts = []
        for s in range(0, B, P):
            idx = np.minimum(np.arange(s, s + P), B - 1)          # pad the last call: one shape
            r = self._run(put(ws[idx]), put(y0[idx]), put(Z[idx]), put(mask[idx]))
            parts.append([np.asarray(a)[: B - s] for a in r[:4]])
        yb, Zb, gap, it = (np.concatenate([q[k] for q in parts]) for k in range(4))
        y = np.tile(np.where(ms.fixed_mask, ms.fixed_vals, self.g0), (B, 1))
        y[:, self.free] = yb
        return IPMResult(y=y, Y=-Zb * scale[:, None, None], value=(w * yb).sum(axis=1) + offset,
                         iters=it, converged=gap <= self.tol, gap=gap,
                         solve_time=time.perf_counter() - t0,
                         meta={"backend": "jax-ipm", "tol": self.tol, "batch": P,
                               "device": str(self.device or jax.devices()[0])})
