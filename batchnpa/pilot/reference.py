"""Independent single-instance level-one SDP in the projector basis."""

import cvxpy as cp
import numpy as np


def reference_value(weights, solver="SCS"):
    """Solve in the basis (I, P0, P1, Q0, Q1), with +/-1 observable 2P-I."""
    moment = cp.Variable((5, 5), symmetric=True)
    constraints = [moment >> 0, moment[0, 0] == 1]
    for i in range(1, 5):
        constraints.append(moment[i, i] == moment[0, i])
    terms = []
    for (x, y), weight in np.ndenumerate(weights):
        pa, pb, pab = moment[0, 1 + x], moment[0, 3 + y], moment[1 + x, 3 + y]
        constraints.extend(
            [pab >= 0, pa - pab >= 0, pb - pab >= 0, 1 - pa - pb + pab >= 0]
        )
        terms.append(weight * (1 - 2 * pa - 2 * pb + 4 * pab))
    problem = cp.Problem(cp.Maximize(sum(terms)), constraints)
    options = {"eps": 1e-8, "max_iters": 100000} if solver == "SCS" else {}
    value = problem.solve(solver=solver, **options)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"{solver} returned status {problem.status}")
    return float(value)
