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
| 2 | General builder: CHSH, CGLMP d=3, I3322, random; levels 1, 1+AB, 2 and higher (`1+AB+AAB+ABB`, 3) | **implemented** (tests for known values included) |
| 3 | FP64 certification; check against MOSEK | **done**: 0 violations on 450 random instances (`python -m batchnpa.bench.compare`) |
| 4 | Reference solvers | CVXPY reference and a pinned interior-point worker pool (`solvers/reference.py`, `bench/cpu_baseline.py`); no C++ kernel |
| 5 | Compaction, pipelining, sharding | **implemented**: slot compaction, tail re-packing, stall eviction with eigh/IPM rescue, certified early stop, `shard_map` over devices |
| 6 | MPI across GPUs/nodes, Slurm | not started (single-GPU Slurm script in `bench_remote/`) |
| 7 | Symmetry reduction | prototype on branch `FT-maths-edge-FHM` (`batchnpa/screen/`, relabelling orbits for certificate reuse); no block-diagonalisation yet |
| 8 | Benchmark campaign, release | **in progress**: CPU, T4, L4 and A100 runs logged in `docs/runs/runs.jsonl` |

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

## Exact rational certificates (CGLMP₃ and I3322)

`batchnpa/hierarchy.py` builds the projector-word moment matrices of CGLMP₃
and I3322 at levels 1, 1+AB and 2, solves one relaxation with SCS, and turns
the dual into an exact rational bound: an integer PSD factor and a vector of
nonnegative integer probability multipliers, evaluated in integer arithmetic.
No step of the bound is a floating-point error estimate, so it holds to the
last bit.

```sh
python -m batchnpa.hierarchy --out benchmarks/projector-hierarchy.json
```

| Family | Level | Matrix | Groups | Certified bound |
|---|---|---|---|---|
| CGLMP₃ | 1 | 9 | 34 | 3.154700550 |
| CGLMP₃ | 1+AB | 25 | 98 | 2.914854413 |
| CGLMP₃ | 2 | 41 | 250 | 2.914855114 |
| I3322 | 1 | 7 | 22 | 0.366025425 |
| I3322 | 1+AB | 16 | 58 | 0.251470977 |
| I3322 | 2 | 28 | 154 | 0.250940532 |

The level-1 bounds are the closed forms 2 + 2/√3 and (√3 − 1)/2, and level
1+AB already reaches 1 + √(11/3) for CGLMP₃. Each bound lies 1e-8 to 8e-7
above the SCS estimate it was built from, and a 1e-12 SCS solve of the same
relaxation stays at or below every bound (slack 2e-8 to 9e-7). The tests replay
the recorded certificates, check the closed forms and the local bounds, and
require malformed certificates to be rejected.
[Records](benchmarks/projector-hierarchy.json). The SCS re-solve at tolerance 1e-12 is reproduced by `python -m batchnpa.check_hierarchy benchmarks/projector-hierarchy.json`.

## Layout

```
batchnpa/
  builder/   reduce.py, operators.py, moment.py, objectives.py
  solvers/   common.py, admm_jax.py, admm_numpy.py, polyproj.py, reference.py
  certify/   bounds.py
  parallel/  devices.py (CPU/GPU device sharding)
  bench/     run, sweep, census, compare, cpu_baseline, safety, energy, roofline,
             parse_console, runlog (replay.py on FT-maths-edge-FHM)
  pilot/     CHSH level-1 pilot with exact certificates (see below)
bench_remote/  Modal app, Colab/Kaggle notebook, Slurm script
notebooks/   chsh_gpu.ipynb (pilot on a free GPU)
benchmarks/  pilot results (CPU) and benchmarks/runs/ (CPU, T4, L4, A100 run logs)
tests/
```

## CHSH pilot with exact certificates (`batchnpa/pilot`)

A self-contained first implementation: CHSH and arbitrary real two-setting,
two-outcome full-correlation objectives at NPA level 1, solved as one JAX batch,
with a CPU verifier that returns a **rigorous interval** for each optimum
(rational arithmetic for the dual side, an explicit strategy for the lower
side). On an Apple M4 CPU, CHSH and 63 seeded random objectives all certified
to an interval width below 1e-4 (widest 4.272e-5); the CHSH interval contains
2√2. [Five CPU repeats](benchmarks/cpu-pilot.json) ·
[Exact certificates](benchmarks/cpu-pilot-certificates.jsonl) ·
[Independent SCS comparison](benchmarks/cpu-pilot-scs.json) ·
[GPU notebook](notebooks/chsh_gpu.ipynb) ·
[Research proposal and compute request](docs/research-credits.md)

```sh
pip install -e '.[test]'
python -m pytest -q tests/test_pilot_chsh.py
python -m batchnpa.pilot.bench --batch-size 64 --seed 42 --repeats 5 --records pilot.jsonl
python -m batchnpa.pilot.check_reference pilot.jsonl          # SCS (or --solver MOSEK)
```

*What the certificate proves.* For coefficient matrix W the objective is
Σ Wᵢⱼ⟨AᵢBⱼ⟩ with unit-norm observables; their real Gram matrix X is PSD with
unit diagonal. Any y with diag(y) − C PSD gives the upper bound Σyᵢ (weak
duality); the verifier repairs the ADMM diagonal if needed and checks it
exactly. For the lower bound it fixes Alice's overlap and aligns each Bob vector
with its weighted Alice sum, rounding norms down with an integer square root.
[Cleve et al.](https://arxiv.org/abs/quant-ph/0404076)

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
