"""Run a seeded pilot, timing compilation, execution, and certification."""

import argparse
import json
import math
import platform
from fractions import Fraction
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jaxlib
import numpy as np

from .certificate import certify
from .solver import make_batch, solve


def outward(value, *, upper):
    number = float(value)
    delta = Fraction.from_float(number) - value
    if (upper and delta < 0) or (not upper and delta > 0):
        return math.nextafter(number, math.inf if upper else -math.inf)
    return number


def run(
    size=16,
    seed=0,
    repeats=5,
    tolerance=1e-5,
    max_iterations=2000,
    target_gap=1e-4,
    require_gpu=False,
    records_path=None,
):
    if repeats < 1 or max_iterations < 1:
        raise ValueError("repeats and max_iterations must be positive")
    if not all(math.isfinite(x) and x > 0 for x in (tolerance, target_gap)):
        raise ValueError("tolerances must be finite and positive")
    device = jax.devices()[0]
    if require_gpu and device.platform != "gpu":
        raise RuntimeError(
            f"JAX selected {device.platform}. Select a GPU runtime and rerun."
        )
    weights = make_batch(size, seed)
    device_weights = jax.device_put(weights, device).block_until_ready()
    start = perf_counter()
    compiled = solve.lower(device_weights, tolerance, max_iterations).compile()
    compile_time = perf_counter() - start
    # Warm up libraries and synchronize the full output before measuring repeats.
    jax.block_until_ready(compiled(device_weights, tolerance, max_iterations))
    samples = []
    cutoff = Fraction.from_float(target_gap)
    for _ in range(repeats):
        start = perf_counter()
        staged_weights = jax.device_put(weights, device)
        solution = jax.device_get(compiled(staged_weights, tolerance, max_iterations))
        solved_at = perf_counter()
        certificates = [
            certify(w, y, x[0, 1])
            for w, y, x in zip(
                weights, solution.dual_diagonal, solution.moment, strict=True
            )
        ]
        gaps = [c.upper - c.lower for c in certificates]
        passed = sum(gap <= cutoff for gap in gaps)
        finished_at = perf_counter()
        elapsed = finished_at - start
        samples.append(
            {
                "solve_and_transfer_s": solved_at - start,
                "certification_and_gap_check_s": finished_at - solved_at,
                "total_s": elapsed,
                "within_target": passed,
                "within_target_per_s": passed / elapsed,
            }
        )
    if records_path is not None:
        with Path(records_path).open("w") as stream:
            for i, cert in enumerate(certificates):
                row = {
                    "index": i,
                    "weights": weights[i].tolist(),
                    "estimate": float(solution.estimate[i]),
                    "iterations": int(solution.iterations[i]),
                    "converged": bool(solution.converged[i]),
                    "primal_residual": float(solution.primal_residual[i]),
                    "dual_residual": float(solution.dual_residual[i]),
                    "lower": str(cert.lower),
                    "upper": str(cert.upper),
                    "alice_overlap": str(cert.alice_overlap),
                    "dual_diagonal": list(map(str, cert.dual_diagonal)),
                }
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    first = certificates[0]
    rates = [row["within_target_per_s"] for row in samples]
    return {
        "family": "CHSH plus seeded 2x2 binary correlators",
        "level": "1",
        "backend": device.platform,
        "device": device.device_kind,
        "system": platform.system(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "numpy": np.__version__,
        "batch_size": size,
        "seed": seed,
        "dtype": str(weights.dtype),
        "admm_tolerance": tolerance,
        "iteration_limit": max_iterations,
        "absolute_target_gap": target_gap,
        "compile_s": compile_time,
        "warmup_runs": 1,
        "repeats": samples,
        "chsh": {
            "estimate": float(solution.estimate[0]),
            "lower": outward(first.lower, upper=False),
            "upper": outward(first.upper, upper=True),
            "iterations": int(solution.iterations[0]),
        },
        "admm_converged": int(np.count_nonzero(solution.converged)),
        "max_certified_gap": outward(max(gaps), upper=True),
        "median_within_target_per_s": median(rates),
        "range_within_target_per_s": [min(rates), max(rates)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--max-iterations", type=int, default=2000)
    parser.add_argument("--target-gap", type=float, default=1e-4)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument(
        "--records", type=Path, help="write exact per-instance certificates as JSONL"
    )
    args = parser.parse_args()
    result = run(
        args.batch_size,
        args.seed,
        args.repeats,
        args.tolerance,
        args.max_iterations,
        args.target_gap,
        args.require_gpu,
        args.records,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
