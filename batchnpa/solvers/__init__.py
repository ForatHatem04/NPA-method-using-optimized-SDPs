from .common import ADMMResult, ADMMSettings

__all__ = ["ADMMResult", "ADMMSettings"]
# Backends are imported explicitly (admm_jax needs JAX, reference needs CVXPY):
#   from batchnpa.solvers.admm_jax import BatchedADMM
#   from batchnpa.solvers import admm_numpy
