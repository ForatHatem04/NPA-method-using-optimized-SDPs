"""Level-one, two-setting binary full-correlation SDP in the observable basis."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

CHSH = np.array([[1, 1], [1, -1]], dtype=np.float32)


def make_batch(size, seed=0):
    """Instance 0 is CHSH. Each subsequent instance has its own random seed."""
    if size < 1 or seed < 0:
        raise ValueError("size must be positive and seed must be nonnegative")
    weights = np.empty((size, 2, 2), dtype=np.float32)
    weights[0] = CHSH
    for index in range(1, size):
        rng = np.random.default_rng(seed + index)
        weights[index] = rng.uniform(-1, 1, size=(2, 2))
    return weights


def objective(weights):
    # Both symmetric off-diagonal blocks contribute to the trace inner product.
    if weights.ndim != 3 or weights.shape[0] == 0 or weights.shape[1:] != (2, 2):
        raise ValueError("expected a nonempty batch of 2 by 2 coefficient matrices")
    zero = jnp.zeros_like(weights)
    top = jnp.concatenate((zero, weights / 2), axis=-1)
    bottom = jnp.concatenate((weights.swapaxes(-1, -2) / 2, zero), axis=-1)
    return jnp.concatenate((top, bottom), axis=-2)


def project_affine(value):
    value = jnp.asarray(value)
    symmetric = (value + value.swapaxes(-1, -2)) / 2
    index = jnp.arange(value.shape[-1])
    return symmetric.at[..., index, index].set(1)


def project_psd(value):
    eigenvalues, vectors = jnp.linalg.eigh(value)
    scaled = vectors * jnp.maximum(eigenvalues, 0)[..., None, :]
    return jnp.matmul(
        scaled, vectors.swapaxes(-1, -2), precision=jax.lax.Precision.HIGHEST
    )


class Solution(NamedTuple):
    moment: jax.Array
    dual_diagonal: jax.Array
    estimate: jax.Array
    iterations: jax.Array
    primal_residual: jax.Array
    dual_residual: jax.Array
    converged: jax.Array


class _State(NamedTuple):
    step: jax.Array
    x: jax.Array
    z: jax.Array
    u: jax.Array
    iterations: jax.Array
    primal: jax.Array
    dual: jax.Array
    active: jax.Array


@jax.jit
def solve(weights, tolerance=1e-5, max_iterations=2000):
    """Run masked ADMM with rho=1 and absolute Frobenius residual tolerances."""
    cost = objective(weights)
    shape = weights.shape[:1]
    identity = jnp.broadcast_to(jnp.eye(4, dtype=cost.dtype), cost.shape)
    inf = jnp.full(shape, jnp.inf, dtype=cost.dtype)
    start = _State(
        0,
        identity,
        identity,
        jnp.zeros_like(cost),
        jnp.zeros(shape, dtype=jnp.int32),
        inf,
        inf,
        jnp.ones(shape, bool),
    )

    def keep_going(state):
        return (state.step < max_iterations) & jnp.any(state.active)

    def step(state):
        x = project_affine(state.z - state.u + cost)
        z = project_psd(x + state.u)
        u = state.u + x - z
        primal = jnp.linalg.norm(x - z, axis=(-2, -1))
        dual = jnp.linalg.norm(z - state.z, axis=(-2, -1))
        active = state.active
        update = active[:, None, None]
        done = (primal <= tolerance) & (dual <= tolerance)
        return _State(
            state.step + 1,
            jnp.where(update, x, state.x),
            jnp.where(update, z, state.z),
            jnp.where(update, u, state.u),
            state.iterations + active,
            jnp.where(active, primal, state.primal),
            jnp.where(active, dual, state.dual),
            active & ~done,
        )

    state = jax.lax.while_loop(keep_going, step, start)
    return Solution(
        state.x,
        -jnp.diagonal(state.u, axis1=-2, axis2=-1),
        jnp.sum(cost * state.x, axis=(-2, -1)),
        state.iterations,
        state.primal,
        state.dual,
        ~state.active,
    )
