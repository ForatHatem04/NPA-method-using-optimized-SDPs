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
    rho0: float = 1.0
    tol: float = 1e-6           # on relative primal and dual residuals
    max_iter: int = 20000
    check_every: int = 50       # iterations between host-side convergence checks
    adaptive_rho: bool = True   # per-instance residual balancing
    mu: float = 10.0
    tau: float = 2.0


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
    solve_time: float = 0.0     # seconds, excluding compilation
    compile_time: float = 0.0   # seconds, reported separately
    meta: dict = field(default_factory=dict)

    @property
    def dual_matrix(self) -> np.ndarray:
        """Y = rho * U in float64, the input to certification."""
        return self.rho[:, None, None].astype(np.float64) * self.U.astype(np.float64)
