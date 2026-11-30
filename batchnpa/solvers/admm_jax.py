"""Batched ADMM in JAX: one jit-compiled kernel advances the whole batch.

Layout: contiguous (B, n, n) arrays.  ``check_every`` ADMM iterations run inside
a ``lax.fori_loop`` on the device; the host only reads the convergence mask in
between.  Finished instances are frozen (masking); compaction comes in Phase 5.

The structure (group ids, counts, fixed values) is baked into the compiled
kernel as constants, so one ``BatchedADMM`` object is built per scenario/level
and reused for every batch.  Compilation is done ahead of time per batch size
and timed separately from solving.
"""
from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from ..builder.moment import MomentStructure
from .common import ADMMResult, ADMMSettings


class BatchedADMM:
    def __init__(self, ms: MomentStructure, settings: ADMMSettings | None = None,
                 dtype=jnp.float32, device=None):
        self.ms = ms
        self.settings = st = settings or ADMMSettings()
        self.dtype = jnp.dtype(dtype)
        self.device = device
        self._compiled: dict = {}

        n, G = ms.n, ms.G
        cls_flat = jnp.asarray(ms.cls.ravel(), dtype=jnp.int32)
        counts = jnp.asarray(ms.counts, dtype=self.dtype)
        fixed_mask = jnp.asarray(ms.fixed_mask)
        fixed_vals = jnp.asarray(ms.fixed_vals, dtype=self.dtype)
        dt = self.dtype

        def proj_affine(V):
            B = V.shape[0]
            sums = jax.ops.segment_sum(V.reshape(B, n * n).T, cls_flat, num_segments=G).T
            means = jnp.where(fixed_mask, fixed_vals, sums / counts)
            return means[:, cls_flat].reshape(B, n, n)

        def proj_psd(V):
            V = 0.5 * (V + jnp.swapaxes(V, -1, -2))
            w, Q = jnp.linalg.eigh(V)
            return (Q * jnp.maximum(w, 0)[:, None, :]) @ jnp.swapaxes(Q, -1, -2)

        def fro(M):
            return jnp.sqrt(jnp.sum(M * M, axis=(-2, -1)))

        one = jnp.asarray(1.0, dt)

        def chunk(state, C):
            def body(_, s_):
                X, Z, U, rho, done, iters, r, s = s_
                rho3 = rho[:, None, None]
                Xn = proj_affine(Z - U + C / rho3)
                Zn = proj_psd(Xn + U)
                Un = U + Xn - Zn
                rn = fro(Xn - Zn) / jnp.maximum(one, jnp.maximum(fro(Xn), fro(Zn)))
                sn = rho * fro(Zn - Z) / jnp.maximum(one, rho * fro(Un))
                keep = done[:, None, None]
                return (jnp.where(keep, X, Xn), jnp.where(keep, Z, Zn), jnp.where(keep, U, Un),
                        rho, done, iters + (~done).astype(jnp.int32),
                        jnp.where(done, r, rn), jnp.where(done, s, sn))

            X, Z, U, rho, done, iters, r, s = jax.lax.fori_loop(0, st.check_every, body, state)
            done = done | ((r <= st.tol) & (s <= st.tol))
            if st.adaptive_rho:
                up = (~done) & (r > st.mu * s)
                down = (~done) & (s > st.mu * r)
                f = jnp.where(up, st.tau, jnp.where(down, 1.0 / st.tau, 1.0)).astype(dt)
                rho = rho * f
                U = U / f[:, None, None]
            return (X, Z, U, rho, done, iters, r, s)

        self._chunk = jax.jit(chunk, donate_argnums=(0,))

    # ------------------------------------------------------------------
    def _init_state(self, B: int):
        n, dt = self.ms.n, self.dtype
        # Separate buffers: the state is donated, and a buffer cannot be donated twice.
        X, Z, U = (jnp.zeros((B, n, n), dt) for _ in range(3))
        state = (X, Z, U, jnp.full((B,), self.settings.rho0, dt),
                 jnp.zeros((B,), bool), jnp.zeros((B,), jnp.int32),
                 jnp.full((B,), jnp.inf, dt), jnp.full((B,), jnp.inf, dt))
        if self.device is not None:
            state = jax.device_put(state, self.device)
        return state

    def compile(self, B: int) -> float:
        """Ahead-of-time compile for batch size B; returns compile seconds."""
        if B in self._compiled:
            return 0.0
        t0 = time.perf_counter()
        n = self.ms.n
        state = self._init_state(B)
        C = jax.ShapeDtypeStruct((B, n, n), self.dtype)
        self._compiled[B] = self._chunk.lower(state, C).compile()
        return time.perf_counter() - t0

    def solve(self, C, offset=None) -> ADMMResult:
        C_np = np.asarray(C)
        B = C_np.shape[0]
        offset = np.zeros(B) if offset is None else np.asarray(offset, dtype=np.float64)
        compile_time = self.compile(B)
        kernel = self._compiled[B]

        Cd = jnp.asarray(C_np, self.dtype)
        if self.device is not None:
            Cd = jax.device_put(Cd, self.device)
        state = self._init_state(B)
        jax.block_until_ready((Cd, state))

        t0 = time.perf_counter()
        for _ in range(math.ceil(self.settings.max_iter / self.settings.check_every)):
            state = kernel(state, Cd)
            if bool(state[4].all()):  # host sync on the mask only
                break
        state = jax.block_until_ready(state)
        solve_time = time.perf_counter() - t0

        X, Z, U, rho, done, iters, r, s = (np.asarray(a) for a in state)
        primal = np.einsum("bij,bij->b", C_np.astype(np.float64), X.astype(np.float64)) + offset
        return ADMMResult(X=X, Z=Z, U=U, rho=rho, iters=iters, converged=done, r_rel=r, s_rel=s,
                          primal_value=primal, solve_time=solve_time, compile_time=compile_time,
                          meta={"backend": "jax", "dtype": self.dtype.name,
                                "device": str(jax.devices()[0] if self.device is None else self.device)})
