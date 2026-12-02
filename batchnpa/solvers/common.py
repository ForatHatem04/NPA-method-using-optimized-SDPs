"""Types and settings shared by all ADMM backends.

All backends solve, for every instance b of the batch,

    maximize <C_b, X> + offset_b   s.t.  X in A (shared affine set),  X PSD

with scaled ADMM on the splitting X = Z:

    X <- Pi_A(Z - U + C / rho)
    Z <- Pi_PSD(X + U)
    U <- U + X - Z

At a fixed point, Y = rho * U is (approximately) dual feasible and is what the
certification step turns into a rigorous bound.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ADMMSettings:
    rho0: float = 0.25          # tuned with scale_objective=True (see README)
    tol: float = 1e-6           # on relative primal and dual residuals
    max_iter: int = 20000
    check_every: int = 50       # iterations between host-side convergence checks
    adaptive_rho: bool = True   # per-instance residual balancing
    mu: float = 10.0
    tau: float = 2.0
    # The interval between rho updates grows by this factor after each update
    # check, so rho eventually freezes and ADMM's convergence guarantee applies.
    # 1.0 = adapt at every check (can oscillate and stall).
    adapt_growth: float = 2.0
    relax: float = 1.0          # over-relaxation alpha in (0, 2)
    scale_objective: bool = True  # solve with C / ||C||_F, undo for the dual
    # PSD projection: "eigh" (exact), or factorization-free composite polynomial
    # filtering (Kang et al. 2025): "poly-single" (31 GEMMs) / "poly-half" (22 GEMMs);
    # "...-fused" evaluates the whole polynomial in one Pallas kernel per matrix
    # (padded n <= 64; larger n silently uses the unfused path).
    psd_projection: str = "eigh"
    poly_dtype: str | None = None  # compute dtype for poly (e.g. "float16"); None = solver dtype
    matmul_precision: str | None = None  # JAX: "default" (TF32 on Ampere+), "high", "highest"
    # Warm start (JAX backend): a cheaper projection for the first warm_iters iterations,
    # e.g. warm_projection="poly-half", warm_poly_dtype="float16", warm_iters=100.
    warm_projection: str | None = None
    warm_poly_dtype: str | None = None
    warm_iters: int = 0
    # Compaction (JAX backend): run with this many device slots; every check_every
    # iterations, finished instances leave and queued ones take their slots once at
    # least refill_frac of the slots are free. None = whole batch at once (masking).
    slots: int | None = None
    refill_frac: float = 0.1
    # Polynomial projections only: an instance is finished by an eigh solver, from its
    # current state, when it STALLS (max(r, s) has not fallen by stall_factor within the
    # last stall_window iterations, after at least stall_min_iters), or at the latest
    # after fallback_after iterations. None disables the fallback.
    fallback_after: int | None = 10000
    stall_window: int = 1000
    stall_factor: float = 0.5
    stall_min_iters: int = 1000
    # Tail re-packing (JAX): once the queue is empty and at most repack_frac of the
    # slots are still active, the remaining instances continue (with their state) in a
    # smaller batch (next power of two >= their count, at least repack_min_slots).
    repack: bool = True
    repack_frac: float = 0.25
    repack_min_slots: int = 64


@dataclass
class ADMMResult:
    X: np.ndarray               # (B, n, n) affine-feasible iterate
    Z: np.ndarray               # (B, n, n) PSD iterate
    U: np.ndarray               # (B, n, n) scaled dual
    rho: np.ndarray             # (B,)
    iters: np.ndarray           # (B,) iterations each instance actually ran
    converged: np.ndarray       # (B,) bool
    r_rel: np.ndarray           # (B,) final relative primal residual
    s_rel: np.ndarray           # (B,) final relative dual residual
    primal_value: np.ndarray    # (B,) <C, X> + offset (approximate)
    scale: np.ndarray | None = None  # (B,) objective scale; dual of the original is scale*rho*U
    solve_time: float = 0.0     # seconds, excluding compilation
    compile_time: float = 0.0   # seconds, reported separately
    meta: dict = field(default_factory=dict)

    @property
    def dual_matrix(self) -> np.ndarray:
        """Y = scale * rho * U in float64, the input to certification."""
        f = self.rho.astype(np.float64)
        if self.scale is not None:
            f = f * self.scale.astype(np.float64)
        return f[:, None, None] * self.U.astype(np.float64)
