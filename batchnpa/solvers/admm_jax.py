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
from .admm_numpy import objective_scale
from .common import ADMMResult, ADMMSettings


class BatchedADMM:
    def __init__(self, ms: MomentStructure, settings: ADMMSettings | None = None,
                 dtype=jnp.float32, device=None, devices=None):
        """devices: list of JAX devices to split the batch over (e.g. jax.devices()).
        Instances are independent, so each device runs ADMM on its own slice of the
        batch with no communication. On CPU, create one device per core with
        batchnpa.parallel.devices.configure_cpu_devices() before importing JAX.
        """
        self.ms = ms
        self.settings = st = settings or ADMMSettings()
        self.dtype = jnp.dtype(dtype)
        self.device = device
        self._compiled: dict = {}
        self.devices = list(devices) if devices is not None and len(devices) > 1 else None
        self.ndev = len(self.devices) if self.devices else 1
        if self.devices:
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
            self._mesh = Mesh(np.array(self.devices), ("b",))
            self._sharding = NamedSharding(self._mesh, P("b"))
        else:
            self._sharding = None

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

        def make_proj(kind, poly_dtype):
            if kind == "eigh":
                def proj_psd(V):
                    V = 0.5 * (V + jnp.swapaxes(V, -1, -2))
                    w, Q = jnp.linalg.eigh(V)
                    return (Q * jnp.maximum(w, 0)[:, None, :]) @ jnp.swapaxes(Q, -1, -2)
                return proj_psd
            from .polyproj import make_proj_psd_poly_jax
            return make_proj_psd_poly_jax(kind, poly_dtype, st.matmul_precision)

        def fro(M):
            return jnp.sqrt(jnp.sum(M * M, axis=(-2, -1)))

        one = jnp.asarray(1.0, dt)

        alpha = st.relax

        def make_chunk(proj_psd):
          def chunk(state, C, adapt):
            def body(_, s_):
                X, Z, U, rho, done, iters, r, s = s_
                rho3 = rho[:, None, None]
                Xn = proj_affine(Z - U + C / rho3)
                Xh = Xn if alpha == 1.0 else alpha * Xn + (1.0 - alpha) * Z
                Zn = proj_psd(Xh + U)
                Un = U + Xh - Zn
                rn = fro(Xn - Zn) / jnp.maximum(one, jnp.maximum(fro(Xn), fro(Zn)))
                sn = rho * fro(Zn - Z) / jnp.maximum(one, rho * fro(Un))
                keep = done[:, None, None]
                return (jnp.where(keep, X, Xn), jnp.where(keep, Z, Zn), jnp.where(keep, U, Un),
                        rho, done, iters + (~done).astype(jnp.int32),
                        jnp.where(done, r, rn), jnp.where(done, s, sn))

            X, Z, U, rho, done, iters, r, s = jax.lax.fori_loop(0, st.check_every, body, state)
            done = done | ((r <= st.tol) & (s <= st.tol))
            if st.adaptive_rho:
                # `adapt` is a traced bool chosen by the host (growing interval).
                up = adapt & (~done) & (r > st.mu * s)
                down = adapt & (~done) & (s > st.mu * r)
                f = jnp.where(up, st.tau, jnp.where(down, 1.0 / st.tau, 1.0)).astype(dt)
                rho = rho * f
                U = U / f[:, None, None]
            return (X, Z, U, rho, done, iters, r, s)
          return chunk

        def wrap(chunk_fn):
            if self.devices:
                from jax.sharding import PartitionSpec as P
                spec = tuple(P("b") for _ in range(8))  # every state array is batch-leading
                chunk_fn = jax.shard_map(chunk_fn, mesh=self._mesh, in_specs=(spec, P("b"), P()),
                                         out_specs=spec, check_vma=False)
            return jax.jit(chunk_fn, donate_argnums=(0,))

        self._chunk = wrap(make_chunk(make_proj(st.psd_projection, st.poly_dtype)))
        # Optional cheap projection (e.g. FP16 polynomial) for the first warm_iters iterations.
        self._warm_chunks = (math.ceil(st.warm_iters / st.check_every)
                             if st.warm_projection and st.warm_iters > 0 else 0)
        self._warm = (wrap(make_chunk(make_proj(st.warm_projection, st.warm_poly_dtype)))
                      if self._warm_chunks else None)
        self._compiled_warm: dict = {}

    # ------------------------------------------------------------------
    def _init_state(self, B: int):
        n, dt = self.ms.n, self.dtype
        # Separate buffers: the state is donated, and a buffer cannot be donated twice.
        X, Z, U = (jnp.zeros((B, n, n), dt) for _ in range(3))
        state = (X, Z, U, jnp.full((B,), self.settings.rho0, dt),
                 jnp.zeros((B,), bool), jnp.zeros((B,), jnp.int32),
                 jnp.full((B,), jnp.inf, dt), jnp.full((B,), jnp.inf, dt))
        if self._sharding is not None:
            state = jax.device_put(state, self._sharding)
        elif self.device is not None:
            state = jax.device_put(state, self.device)
        return state

    def padded_size(self, B: int) -> int:
        """Batch size actually run: a multiple of the number of devices."""
        return -(-B // self.ndev) * self.ndev

    def compile(self, B: int) -> float:
        """Ahead-of-time compile for batch size B; returns compile seconds."""
        B = self.padded_size(B)
        if B in self._compiled:
            return 0.0
        t0 = time.perf_counter()
        n = self.ms.n
        state = self._init_state(B)
        C = jax.ShapeDtypeStruct((B, n, n), self.dtype, sharding=self._sharding)
        adapt = jax.ShapeDtypeStruct((), jnp.bool_)
        self._compiled[B] = self._chunk.lower(state, C, adapt).compile()
        if self._warm is not None:
            self._compiled_warm[B] = self._warm.lower(self._init_state(B), C, adapt).compile()
        return time.perf_counter() - t0

    def solve(self, C, offset=None) -> ADMMResult:
        st = self.settings
        C_np = np.asarray(C, dtype=np.float64)
        B = C_np.shape[0]
        offset = np.zeros(B) if offset is None else np.asarray(offset, dtype=np.float64)
        scale = objective_scale(C_np, st.scale_objective)
        compile_time = self.compile(B)
        Bp = self.padded_size(B)
        kernel = self._compiled[Bp]
        warm = self._compiled_warm.get(Bp)

        Cs = C_np / scale[:, None, None]
        if Bp > B:  # pad with copies of instance 0 so every device gets an equal slice
            Cs = np.concatenate([Cs, np.repeat(Cs[:1], Bp - B, 0)])
        Cd = jnp.asarray(Cs, self.dtype)
        if self._sharding is not None:
            Cd = jax.device_put(Cd, self._sharding)
        elif self.device is not None:
            Cd = jax.device_put(Cd, self.device)
        state = self._init_state(Bp)
        jax.block_until_ready((Cd, state))

        t0 = time.perf_counter()
        yes, no = jnp.asarray(True), jnp.asarray(False)
        next_adapt, interval = st.check_every, float(st.check_every)
        for c in range(1, math.ceil(st.max_iter / st.check_every) + 1):
            k = c * st.check_every
            adapt = st.adaptive_rho and k >= next_adapt
            if adapt:
                interval *= st.adapt_growth
                next_adapt = k + int(round(interval))
            k_fn = warm if c <= self._warm_chunks else kernel
            state = k_fn(state, Cd, yes if adapt else no)
            if bool(state[4].all()):  # host sync on the mask only
                break
        state = jax.block_until_ready(state)
        solve_time = time.perf_counter() - t0

        X, Z, U, rho, done, iters, r, s = (np.asarray(a)[:B] for a in state)
        primal = np.einsum("bij,bij->b", C_np, X.astype(np.float64)) + offset
        return ADMMResult(X=X, Z=Z, U=U, rho=rho, iters=iters, converged=done, r_rel=r, s_rel=s,
                          primal_value=primal, scale=scale, solve_time=solve_time,
                          compile_time=compile_time,
                          meta={"backend": "jax", "dtype": self.dtype.name,
                                "psd_projection": st.psd_projection, "poly_dtype": st.poly_dtype,
                                "matmul_precision": st.matmul_precision,
                                "warm": [st.warm_projection, st.warm_poly_dtype, st.warm_iters]
                                if self._warm_chunks else None,
                                "device": str(jax.devices()[0] if self.device is None else self.device),
                                "n_devices": self.ndev})
