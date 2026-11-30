"""Factorization-free PSD projection by composite polynomial filtering.

Method and coefficients: S. Kang, H. Han, A. Groudiev, H. Yang,
"Factorization-free Orthogonal Projection onto the Positive Semidefinite Cone
with Composite Polynomial Filtering", arXiv:2507.09165 (v2), Tables 1 and 2
(refined coefficients, eps = 1e-3, odd quintics). Checked digit by digit
against the PDF.

    Pi_PSD(X) = 1/2 * X (I + sign(X)),   sign(X) ~ f_T o ... o f_1 (X / s)

with s >= ||X||_2. Each odd quintic f(y) = a y + b y^3 + c y^5 costs three
matrix multiplications (Y^2, Y^4, Y (a I + b Y^2 + c Y^4)), plus one for the
final X S: 31 GEMMs (single), 22 (half).

Differences from the paper:
  * s = ||X||_F instead of a Lanczos bound: n <= ~50 here, so the cost is at
    most log10(sqrt(n)) < 1 digit, and there is no data-dependent iteration.
  * Batched over the leading axis.
  * Stability rescaling (Section 3.4): the iterate is divided by 1.001 after
    each of the first eight single-precision steps, as in the paper. In half
    precision it is divided by 1.01 after every step *except the last*. The
    paper's final rescale leaves sign ~ 0.99, i.e. about 0.5% projection error.
    Without the rescaling at all, FP16 overflows.

The projection is approximate (error ~1e-5 * s single, ~1e-4 * s half; worse
for eigenvalues within 1e-3 * s of zero). This is safe here because
certification only needs *some* dual matrix: a rougher projection gives a
looser bound, never a wrong one.
"""
from __future__ import annotations

import numpy as np

# (a, b, c) for f_t(y) = a y + b y^3 + c y^5, applied in order t = 1..T.
SINGLE = (
    (8.3119043343, -23.0739115930, 16.4664144722),
    (4.1439360087, -2.9176674704, 0.5246212487),
    (4.0257813209, -2.9025002398, 0.5334261214),
    (3.5118574347, -2.5740236523, 0.5050097282),
    (2.4398158400, -1.7586675341, 0.4191290613),
    (1.9779835097, -1.3337358510, 0.3772169049),
    (1.9559726949, -1.3091355170, 0.3746734515),
    (1.9282822454, -1.2823649693, 0.3704626545),
    (1.9220135179, -1.2812524618, 0.3707011753),
    (1.8942192942, -1.2613293407, 0.3676616051),
)
HALF = (
    (8.2885332412, -22.5927099246, 15.8201383114),
    (4.1666196466, -2.9679004036, 0.5307623217),
    (4.0611848147, -2.9698947955, 0.5492133813),
    (3.6678301399, -2.7561018955, 0.5421513305),
    (2.7632556383, -2.0607754898, 0.4695405857),
    (2.0527445797, -1.4345145882, 0.4070669182),
    (1.8804816691, -1.2583997294, 0.3779501813),
)

# variant -> (coefficients, rescale factor, number of leading steps rescaled)
VARIANTS = {
    "poly-single": (SINGLE, 1.001, 8),
    # Paper: rescale after every half step. We skip the last step: that rescale leaves
    # sign ~ 0.99 (0.5% error); without it FP16 error drops from ~4e-3 to ~3e-3 (median).
    "poly-half": (HALF, 1.01, len(HALF) - 1),
}


def gemm_count(variant: str) -> int:
    return 3 * len(VARIANTS[variant][0]) + 1


def proj_psd_poly_numpy(V: np.ndarray, variant: str = "poly-single", compute_dtype=None) -> np.ndarray:
    """Batched polynomial PSD projection in NumPy (reference; not fast)."""
    coeffs, r, k_rescale = VARIANTS[variant]
    out_dtype = V.dtype
    cd = np.dtype(compute_dtype) if compute_dtype is not None else V.dtype
    V = 0.5 * (V + np.swapaxes(V, -1, -2))
    s = np.sqrt(np.sum(V.astype(np.float64) ** 2, axis=(-2, -1)))
    s = np.where(s > 0, s, 1.0)[:, None, None]
    X0 = (V / s).astype(cd)
    Y = X0
    for t, (a, b, c) in enumerate(coeffs):
        Y2 = Y @ Y
        Y4 = Y2 @ Y2
        Y = Y @ (b * Y2 + c * Y4) + a * Y
        if t < k_rescale:
            Y = Y / cd.type(r)
    P = 0.5 * (X0 + X0 @ Y)
    P = 0.5 * (P + np.swapaxes(P, -1, -2))
    return (P.astype(np.float64) * s).astype(out_dtype)


def make_proj_psd_poly_jax(variant: str = "poly-single", compute_dtype=None, precision=None):
    """Return a jit-friendly batched polynomial projection V (B,n,n) -> Pi_PSD(V).

    compute_dtype: dtype of the matrix products (e.g. jnp.float16 / bfloat16 for
        tensor cores); None keeps the input dtype.
    precision: jax.lax.Precision for the products ("default" lets XLA use TF32
        on Ampere+ for float32 inputs; "highest" forces true FP32).
    """
    import jax.numpy as jnp
    from jax import lax

    coeffs, r, k_rescale = VARIANTS[variant]
    prec = None if precision is None else lax.Precision[precision.upper()]
    mm = lambda A, B: jnp.matmul(A, B, precision=prec)

    def project(V):
        out_dtype = V.dtype
        cd = out_dtype if compute_dtype is None else jnp.dtype(compute_dtype)
        V = 0.5 * (V + jnp.swapaxes(V, -1, -2))
        s = jnp.sqrt(jnp.sum(V * V, axis=(-2, -1)))
        s = jnp.where(s > 0, s, jnp.ones_like(s))[:, None, None]
        X0 = (V / s).astype(cd)
        Y = X0
        for t, (a, b, c) in enumerate(coeffs):
            Y2 = mm(Y, Y)
            Y4 = mm(Y2, Y2)
            Y = mm(Y, b * Y2 + c * Y4) + a * Y
            if t < k_rescale:
                Y = Y * jnp.asarray(1.0 / r, cd)
        P = 0.5 * (X0 + mm(X0, Y))
        P = P.astype(out_dtype)
        return 0.5 * (P + jnp.swapaxes(P, -1, -2)) * s

    return project


def fused_unsupported_reason() -> str | None:
    """Why the fused GPU kernel cannot run here (None = it can, or we are on CPU)."""
    import jax
    if jax.default_backend() != "gpu":
        return None
    cc = getattr(jax.devices()[0], "compute_capability", None)
    try:
        major = int(str(cc).split(".")[0])
    except (TypeError, ValueError):
        return f"unknown compute capability {cc!r}"
    return None if major >= 8 else f"Triton needs compute capability >= 8.0, got {cc}"


def fused_pad(n: int) -> int:
    """Padded size for the fused kernel: a power of two >= 16 (Triton dot tiles)."""
    return max(16, 1 << (n - 1).bit_length())


def make_proj_psd_poly_fused(variant: str, n: int, compute_dtype=None, interpret=None,
                             max_pad: int = 64):
    """Fused batched polynomial PSD projection (JAX Pallas; Triton on GPU).

    One program per matrix evaluates the whole composite polynomial with every
    intermediate on chip: one read of X and one write of the result, instead of
    (3T+1) separate library GEMMs that each round-trip through device memory.
    Matrices are zero-padded to a power of two >= 16; padding adds zero
    eigenvalues, which the projection maps to zero, so the result is unchanged.
    Products run in compute_dtype (e.g. float16 for tensor cores) with float32
    accumulation.

    Returns None when the padded size exceeds max_pad (intermediates no longer fit
    on chip) or on GPUs the Triton backend does not support; callers then use
    make_proj_psd_poly_jax. interpret=None runs the Pallas interpreter on non-GPU
    backends (for testing on CPU).

    GPU requirements (measured on Modal, JAX 0.10.2): the default Pallas GPU
    backend (Mosaic GPU) does not lower these dot products, so the Triton backend
    is requested explicitly; Triton needs compute capability >= 8.0 (A100, H100,
    L4, A10G), so T4 (7.5) and V100 (7.0) use the unfused path.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    N = fused_pad(n)
    if N > max_pad:
        return None
    coeffs, r, k_rescale = VARIANTS[variant]
    cd = jnp.dtype(compute_dtype) if compute_dtype is not None else jnp.dtype(jnp.float32)
    f32 = jnp.float32
    if interpret is None:
        interpret = jax.default_backend() != "gpu"
    compiler_params = None
    if not interpret:
        if fused_unsupported_reason() is not None:
            return None
        from jax.experimental.pallas import triton as pltr
        compiler_params = pltr.CompilerParams(num_warps=4, num_stages=1)
    sq = pl.Squeezed() if hasattr(pl, "Squeezed") else None

    def kernel(x_ref, o_ref):
        X = x_ref[...].astype(f32)
        Xc = X.astype(cd)
        Y = Xc
        for t, (a, b, c) in enumerate(coeffs):
            Y2 = jnp.dot(Y, Y, preferred_element_type=f32)
            Y2c = Y2.astype(cd)
            Y4 = jnp.dot(Y2c, Y2c, preferred_element_type=f32)
            M = (b * Y2 + c * Y4).astype(cd)
            Yn = jnp.dot(Y, M, preferred_element_type=f32) + a * Y.astype(f32)
            if t < k_rescale:
                Yn = Yn * (1.0 / r)
            Y = Yn.astype(cd)
        P = 0.5 * (X + jnp.dot(Xc, Y, preferred_element_type=f32))
        o_ref[...] = P.astype(o_ref.dtype)

    def project(V):
        out_dtype = V.dtype
        B = V.shape[0]
        V = 0.5 * (V + jnp.swapaxes(V, -1, -2))
        s = jnp.sqrt(jnp.sum(V * V, axis=(-2, -1)))
        s = jnp.where(s > 0, s, jnp.ones_like(s))[:, None, None]
        X0 = (V / s).astype(f32)
        if N > n:
            X0 = jnp.pad(X0, ((0, 0), (0, N - n), (0, N - n)))
        spec = pl.BlockSpec((sq, N, N), lambda b: (b, 0, 0))
        P = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((B, N, N), f32), grid=(B,),
                           in_specs=[spec], out_specs=spec, interpret=interpret,
                           compiler_params=compiler_params,
                           name=f"poly_psd_{variant.replace('-', '_')}_{N}")(X0)
        P = P[:, :n, :n].astype(out_dtype)
        return 0.5 * (P + jnp.swapaxes(P, -1, -2)) * s

    return project
