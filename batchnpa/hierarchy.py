"""Exact certificates for the CGLMP3 and I3322 projector relaxations.

A moment matrix is indexed by reduced operator words, and equal words share one
group value.  A Bell expression is a linear function of those groups, and each
joint probability p(ab|xy) is another.  Any PSD factor L and any nonnegative
probability multipliers mu therefore give, for every feasible moment vector m,

    sum_g w_g m_g  <=  sum_g w_g m_g + sum_j mu_j p_j + <L L^T, X>,

because every p_j >= 0 and <L L^T, X> >= 0.  Multiplying by the certificate
scale S and collecting the entries of each group,

    r_g = S^2 w_g + S sum_j mu_j joint[j, g] + sum_{(i,j) in g} (L L^T)_ij,

turns this into  sum_g r_g m_g / S^2 >= Bell value.  The identity group has
m = 1, the zero group m = 0 and every free moment obeys |m_g| <= 1, so

    bound = (r_id + sum_free |r_g|) / S^2

is an upper bound on the quantum value of the Bell expression, for any
certificate; the SDP dual only decides how tight it is.  Every quantity is an
integer, so the bound is exact and carries no floating-point caveat.

    python -m batchnpa.hierarchy --family cglmp3 --level 1+AB --out records.json
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import cvxpy as cp
import numpy as np
import scs

from .builder import (FAMILIES, LEVELS, build_moment_structure, cg_words, full_to_cg,
                      local_bound)

SCALE = 1 << 32
TOLERANCE = 1e-8
MAX_GAP = 1e-5          # largest accepted (exact bound - solver value)
SCS_MAX_ITERS = 20000   # the relaxations SCS can solve need fewer than 1000


def _integers(values, name):
    """The values as int64, refusing anything that is not an exact integer."""
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite")
    if not np.array_equal(values, np.rint(values)):
        raise ValueError(f"{name} must be integral")
    return np.rint(values).astype(np.int64)


def coefficients(ms):
    """Group ids of the CG words and the (integral) joint-probability maps.

    Row (a, b, x, y) of the returned matrix is the CG vector of p(ab|xy), so
    ``joint @ m`` gives every joint probability of the moment vector m.
    """
    sc = ms.scenario
    groups = [ms.group_of(word) for word in cg_words(sc)]
    if len(set(groups)) != len(groups):
        raise ValueError("two CG words share a moment group")
    shape = (sc.outputs_a, sc.outputs_b, sc.inputs_a, sc.inputs_b)
    joint = np.zeros((int(np.prod(shape)), ms.G), dtype=np.int64)
    indicator = np.zeros(shape)
    for row in range(joint.shape[0]):
        indicator.flat[row] = 1.0
        joint[row, groups] = _integers(full_to_cg(sc, indicator), "joint probability")
        indicator.flat[row] = 0.0
    return groups, joint


def bell_weights(ms, cg):
    """Group coefficients of a CG vector; the constant term sits on the identity."""
    cg = _integers(cg, "Bell coefficients")
    if cg.shape != (ms.scenario.n_cg,):
        raise ValueError(f"expected a CG vector of length {ms.scenario.n_cg}, "
                         f"got {cg.shape}")
    groups = [ms.group_of(word) for word in cg_words(ms.scenario)]
    if len(set(groups)) != len(groups):
        raise ValueError("two CG words share a moment group")
    weights = np.zeros(ms.G, dtype=np.int64)
    weights[groups] = cg
    return weights


def verify(ms, weights, joint, proof):
    """Return the exact upper bound (numerator, denominator) of a certificate.

    Raises ValueError if the certificate is malformed, so a proof that was
    truncated, rounded wrongly or edited by hand is rejected instead of being
    turned into a bound that is too low.
    """
    scale = proof["scale"]
    if type(scale) is not int or scale <= 0:
        raise ValueError("scale must be a positive integer")
    L = np.asarray(proof["psd_factor"], dtype=object)
    multipliers = np.asarray(proof["probability_multipliers"], dtype=object)
    joint = _integers(joint, "joint probabilities").reshape(len(joint), ms.G)
    weights = np.asarray(weights)
    if weights.shape != (ms.G,):
        raise ValueError(f"expected {ms.G} group weights, got {weights.shape}")
    if L.shape != (ms.n, ms.n):
        raise ValueError(f"psd_factor must have shape {(ms.n, ms.n)}, got {L.shape}")
    if multipliers.shape != (len(joint),):
        raise ValueError(f"expected {len(joint)} probability multipliers, "
                         f"got {multipliers.shape}")
    if not all(type(k) is int for k in L.flat):
        raise ValueError("psd_factor entries must be integers")
    if not all(type(k) is int and k >= 0 for k in multipliers):
        raise ValueError("probability multipliers must be nonnegative integers")

    residual = weights.astype(object) * (scale * scale)
    residual = residual + (multipliers @ joint) * scale
    np.add.at(residual, ms.cls.ravel(), (L @ L.T).ravel())
    numerator = residual[ms.group_of(())] + sum(abs(v) for v in residual[~ms.fixed_mask])
    return int(numerator), scale * scale


def solve_family(name, level, tolerance=TOLERANCE):
    """Solve one relaxation and return its record with an exact bound.

    ``scs_estimate`` is the value of the solver named in ``solver`` (SCS, or Clarabel
    where SCS stalls); the key keeps the name used in the stored records."""
    sc, bell = FAMILIES[name]
    ms = build_moment_structure(sc, level)
    groups, joint = coefficients(ms)
    cg = bell()
    weights = bell_weights(ms, cg)
    local = float(local_bound(sc, cg)[0])
    if abs(local - round(local)) > 1e-9:
        raise ValueError("the local bound of an integer Bell expression must be integral")

    m = cp.Variable(ms.G)
    psd = m[ms.cls] >> 0
    positive = joint @ m >= 0
    constraints = [psd, positive, m[ms.fixed_mask] == ms.fixed_vals[ms.fixed_mask],
                   m <= 1, m >= -1]
    problem = cp.Problem(cp.Maximize(weights @ m), constraints)
    # The solver only proposes a dual; verify() turns any proposal into an exact bound.
    # SCS 3.4 stalls near 1e-7 on I3322 level 2, so an interior-point solve takes over there.
    solver = "SCS"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)   # "may be inaccurate": gated on the exact bound
        estimate = problem.solve(solver="SCS", eps=tolerance, max_iters=SCS_MAX_ITERS)
        if problem.status != cp.OPTIMAL:
            solver, tol = "CLARABEL", max(tolerance, 1e-9)
            estimate = problem.solve(solver=solver, tol_gap_abs=tol, tol_gap_rel=tol, tol_feas=tol)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"{name} level {level}: {solver} returned {problem.status}")

    eigenvalues, vectors = np.linalg.eigh(psd.dual_value)
    factor = vectors * np.sqrt(np.maximum(eigenvalues, 0.0))
    multipliers = np.maximum(positive.dual_value, 0.0)
    if not (np.isfinite(factor).all() and np.isfinite(multipliers).all()):
        raise RuntimeError(f"{name} level {level}: the SCS dual is not finite")
    proof = {"scale": SCALE,
             "psd_factor": np.rint(factor * SCALE).astype(int).tolist(),
             "probability_multipliers": np.rint(multipliers * SCALE).astype(int).tolist()}
    numerator, denominator = verify(ms, weights, joint, proof)
    if not numerator / denominator - estimate <= MAX_GAP:
        raise RuntimeError(f"{name} level {level}: the exact bound is {numerator / denominator}, "
                           f"but {solver} ({problem.status}) reported {estimate}")
    return {"family": name, "level": ms.level, "matrix_size": ms.n, "groups": ms.G,
            "local_bound": int(round(local)), "solver": solver, "scs_estimate": float(estimate),
            "upper_numerator": numerator, "upper_denominator": denominator,
            "proof": proof}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Construct, solve and certify the CGLMP3 and I3322 projector "
                    "relaxations.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=["cglmp3", "i3322"], action="append")
    parser.add_argument("--level", choices=LEVELS, action="append")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE,
                        help="SCS tolerance (the bound itself is exact)")
    parser.add_argument("--out", metavar="PATH",
                        help="write the records to this JSON file")
    args = parser.parse_args(argv)
    if not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("--tolerance must be finite and positive")
    rows = [solve_family(name, level, args.tolerance)
            for name in (args.family or ["cglmp3", "i3322"])
            for level in (args.level or LEVELS)]
    text = json.dumps({"solver": "SCS", "scs_version": scs.__version__,
                       "cvxpy": cp.__version__, "scs_tolerance": args.tolerance,
                       "runs": rows}, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return rows


if __name__ == "__main__":
    main()
