# BatchNPA — NPA-method-using-optimized-SDPs

BatchNPA solves thousands of NPA semidefinite programs at once and returns a
**certified upper bound** on the quantum value of each Bell inequality. All
instances in a batch share one moment-matrix structure; only the Bell
coefficients change. The solver is a batched ADMM that runs the whole batch
through one compiled kernel (JAX on GPU or CPU).

Headline metric: certified bounds per second (and per joule) at a fixed accuracy.

## Status

| Phase | Content | State |
|---|---|---|
| 1 | Single-GPU JAX prototype, CHSH level 1 = 2√2 | **implemented** |
| 2 | General builder: CHSH, CGLMP d=3, I3322, random; levels 1, 1+AB, 2 | **implemented** (tests for known values included) |
| 3 | FP64 certification; check against MOSEK | **done**: 0 violations on 450 random instances (`python -m batchnpa.bench.compare`) |
| 4 | C++/OpenMP CPU kernel + reference solvers | CVXPY reference (`solvers/reference.py`) only |
| 5 | Masking vs compaction, pipelining | masking implemented |
| 6 | MPI across GPUs/nodes, Slurm | not started |
| 7 | Symmetry reduction | not started |
| 8 | Benchmark campaign, release | not started |

## Install

```bash
conda env create -f environment.yml && conda activate batchnpa
# or: pip install -e ".[jax,dev]"          (CPU)
#     pip install -e ".[gpu,dev]"          (CUDA 12)
#     pip install -e ".[reference]"        (CVXPY + SCS + MOSEK baselines)
pytest
```

## Quick start

```bash
python -m batchnpa.bench.run --family chsh --level 1 --batch 1000
python -m batchnpa.bench.run --family random --scenario 3,3,2,2 --level 1+AB --batch 4096
python -m batchnpa.bench.run --family cglmp3 --level 1+AB --backend numpy --dtype float64
```

```python
from batchnpa.builder import CHSH_SCENARIO, build_moment_structure, random_batch, objective_matrices
from batchnpa.solvers import ADMMSettings
from batchnpa.solvers.admm_jax import BatchedADMM
from batchnpa.certify import certify_batch

ms = build_moment_structure(CHSH_SCENARIO, "1+AB")           # once per scenario/level
C, offset = objective_matrices(ms, random_batch(CHSH_SCENARIO, 4096, seed_base=0))
res = BatchedADMM(ms, ADMMSettings(tol=1e-5)).solve(C, offset)  # FP32 on the device
cert = certify_batch(ms, C, offset, res.dual_matrix)          # FP64, thread pool
cert["bound"]                                                 # certified upper bounds
```

## How it works

**Builder** (`batchnpa/builder/`). Operator words use Collins–Gisin projectors
(last outcome of each measurement dropped). Each entry `<S_i† S_j>` is reduced
(idempotence, orthogonality, Alice–Bob commutation) and identified with its
adjoint (real moment matrix). Equal words form groups. Zero and identity words
are fixed groups. The output is `cls` (n×n group ids), `counts`, and fixed values.
Bell expressions are CG vectors; `objective_matrices` spreads each group's
coefficient evenly over the group's entries, so `<C, X> + offset` is the Bell value.

**Batched ADMM** (`solvers/admm_jax.py`, reference copy in `solvers/admm_numpy.py`):

```
X ← Π_A(Z − U + C/ρ)     group averaging (segment_sum) + fixed entries
Z ← Π_PSD(X + U)         one batched eigh, negative eigenvalues clipped
U ← U + X − Z
```

Every instance has its own ρ and convergence flag. Converged instances are
frozen (masking). Each objective is scaled to ‖C‖_F = 1 (undone for the dual).
ρ (initially 0.25) is rebalanced from the primal/dual residual ratio, but the
interval between updates doubles each time, so ρ eventually stays fixed.
Adapting at a fixed interval made ρ oscillate and stalled 10–13% of instances
on I3322/CGLMP₃ 1+AB and level 2; with the doubling schedule all converge.
Over-relaxation is available (`relax`) but was slower in our tests.

**PSD projection.** Either exact (`eigh`) or factorization-free composite
polynomial filtering (Kang et al., arXiv:2507.09165): `psd_projection=
"poly-single"` (31 matmuls, ~1e-6 error, a drop-in for eigh) or `"poly-half"`
in FP16 (22 matmuls, ~3e-3 error: coarse but still certified bounds, or a
warm start via `warm_projection`). `check_every` iterations run on the
device between host checks. Compilation is ahead of time per batch size and is
reported separately from solve time.

**Certification** (`certify/bounds.py`). For *any* symmetric Y and any quantum
moment matrix X,
`<C,X> = Σ_fixed v_g r_g + Σ_free y_k r_k + <Y,X>`, with `r_g = Σ_{(i,j)∈g}(C−Y)_ij`.
Moments of projector products satisfy |y_k| ≤ 1 and tr X ≤ n, so

```
bound = offset + Σ_fixed v_g r_g + Σ_free |r_k| + n · max(0, λ_max(Y)) + rounding slack
```

We take Y = ρU from ADMM and shift it so every r_k is ≈ 0. Then λ_max(Y) ≈ 0
and the bound is tight. Because the inequality holds for any Y, a poorly
converged instance still gets a valid, just looser, bound.

*Caveat:* the λ_max error term is a LAPACK backward-error bound
(10·n·ε·‖Y‖_F), not interval arithmetic. If you need a proof that holds to the
last bit, replace it with a verified eigenvalue bound (e.g. Rump's Cholesky
test). The code is written so that only this one term changes.

## Layout

```
batchnpa/
  builder/   reduce.py, operators.py, moment.py, objectives.py
  solvers/   common.py, admm_jax.py, admm_numpy.py, reference.py, cpu/ (C++ kernel, Phase 4)
  certify/   bounds.py
  parallel/  (MPI driver, pipeline — Phases 5–6)
  bench/     run.py, configs/
  slurm/     (Phase 6)
tests/       test_builder.py, test_solvers.py, test_admm_jax.py
```

## Technical history and run log

[`docs/HISTORY.md`](docs/HISTORY.md) records what was built, why, and the
results of each experiment. Benchmark scripts append machine-readable records
to [`docs/runs/runs.jsonl`](docs/runs/runs.jsonl) when run with
`--log --label <tag>` (commit, hardware, versions, settings, results).

## Reproducibility

Random instance `i` always uses seed `seed_base + i`, so a batch has the same
contents however it is split across ranks or threads.

## License

GPL-3.0 — see `LICENSE`.
# BatchNPA

BatchNPA computes upper bounds on the quantum value of Bell inequalities. The first implementation solves CHSH and arbitrary real two-setting, two-outcome full-correlation objectives at level one of the NPA hierarchy. One JAX operation processes a batch of independent objectives on the selected device. A CPU verifier returns a rigorous interval for each optimum.

[Open the GPU pilot in Colab](https://colab.research.google.com/github/ForatHatem04/NPA-method-using-optimized-SDPs/blob/main/notebooks/chsh_gpu.ipynb) · [Research proposal and compute credits](docs/research-credits.md) · [Project roadmap](https://github.com/ForatHatem04/NPA-method-using-optimized-SDPs/issues/1)

## Pilot result

An Apple M4 CPU run solved CHSH and 63 seeded random objectives. All 64 certified intervals were narrower than the absolute target of 0.0001. The widest interval was 0.00004272, rounded up. The CHSH interval contained the known value of 2√2. Each record includes the coefficients and witnesses needed to replay both sides of its certificate. [Five CPU repeats](benchmarks/cpu-pilot.json) · [Exact certificates](benchmarks/cpu-pilot-certificates.jsonl) · [Independent SCS comparison](benchmarks/cpu-pilot-scs.json)

## Reproduce the CPU run

Use Python 3.11 or newer in a virtual environment.

```sh
python -m pip install -e '.[test]'
python -m pytest -q
python -m batchnpa.bench --batch-size 64 --seed 42 --repeats 5 --records pilot.jsonl
python -m batchnpa.check_reference pilot.jsonl
```

The first instance is CHSH, with coefficient rows (1, 1) and (1, −1). Instance i > 0 draws coefficients with seed 42 + i in this example. The benchmark measures device transfers, solve time, CPU certification and the accuracy check. Compilation and a warm-up run precede the timed repeats. The throughput numerator counts only intervals meeting the absolute gap target. The SCS comparison verifies the saved exact witnesses and solves a separate five-by-five projector formulation for each objective. With CVXPY, MOSEK and a suitable license installed, the same comparison accepts `--solver MOSEK`.

## Run on a free GPU

In Colab, select **Runtime → Change runtime type → GPU** and run the linked notebook. In Kaggle, import the notebook, enable Internet access for the install cell and choose a GPU in the notebook settings. The notebook uses the runtime's JAX installation, records its device and requires a GPU for the benchmark. On your own NVIDIA Linux environment, install the CUDA-enabled JAX build compatible with the driver and run the same command with `--require-gpu`. [JAX GPU installation](https://docs.jax.dev/en/latest/installation.html)

## What the certificate proves

For coefficient matrix W, the objective is the unnormalized sum of Wᵢⱼ times ⟨AᵢBⱼ⟩. The four observables have unit norm. Their real Gram matrix X is positive semidefinite with unit diagonal, and its cross-party block gives the correlators. For this family the identity word can be added as an orthogonal unit vector with zero marginals. The vector representation of binary full correlations makes the optimum attainable. [Cleve et al.](https://arxiv.org/abs/quant-ph/0404076)

The symmetric objective C has W/2 in its upper right block. Any vector y with diag(y) − C positive semidefinite gives the upper bound ∑yᵢ by weak duality. The verifier takes a diagonal suggested by ADMM, repairs it if needed, and checks its two-by-two Schur complement using rational arithmetic. The row sums of |C| also supply a feasible diagonal. For the lower bound it fixes Alice's vector overlap t ∈ [−1, 1] and aligns each Bob vector with its weighted Alice sum. Each resulting norm is rounded down using an integer square root. Bounds refer to the exact binary coefficients stored in the record.

The present verifier uses the special four-observable block structure. The next milestone is a general projector-word builder for CGLMP₃ and I3322 at levels 1, 1+AB and 2, followed by certification for those larger matrices. GPU measurements, MOSEK validation and multi-node scaling are open milestones. [Build order and acceptance criteria](https://github.com/ForatHatem04/NPA-method-using-optimized-SDPs/issues/1)
