# BatchNPA — NPA-method-using-optimized-SDPs

BatchNPA solves thousands of NPA semidefinite programs at once and returns a
**certified upper bound** on the quantum value of each Bell inequality. All
instances in a batch share one moment-matrix structure; only the Bell
coefficients change. Two batched solvers are included: an interior-point method that
returns a **proven interval** (lower and upper bound) for every instance (native
multi-threaded kernel, NumPy and JAX versions), and an ADMM that runs the whole batch through one compiled kernel in reduced precision.

![Throughput and time per million values](results/pasc27/figures/round2.png)

![Detector limits for two qubits](results/pasc27/figures/detector.png)

![Efficiency limit for qubits and the census](results/pasc27/figures/qubits.png)

**Results** (one Apple M4 laptop; details in [docs/PASC27.md](docs/PASC27.md)):

- **Theorem:** every rooted binary tree defines a Bell inequality (I3322 and all I_NN22 are among them), and with one perfect detector and one of efficiency eta, two qubits
  violate each of them if and only if eta > 3/7. More settings do not help. The checker needs only the Python standard library and 0.2 s. We found only numerical evidence for limits near 0.43 in earlier work.
- **For every Bell inequality at once:** strongly entangled qubits (|00> + t|11>, t >= 0.74) violate nothing at eta <= 3/7, and in the limit of weak entanglement in which 3/7 is approached nothing is
  violated at eta <= 2/5, with any finite number of settings. Proofs: [docs/detector_limits.md](docs/detector_limits.md).
- **When are qubits not enough?** Of 3,000,000 random (3,3,2,2) inequalities, 358 have a quantum value that exceeds the best two-qubit value by more
  than 1e-4 of the range; for 94 of them qubits reach exactly the classical value and no more. Integer certificates for all 399 cases that needed a search.
- Quantum values of 3 x 1,000,000 random (3,3,2,2) inequalities, certified to 1e-4 of their range
  in 18.5, 4.0 and 1.2 s, and none stays open. 23, 77 and 93 % of them need no SDP: a closed-form dual proves that the local
  bound is the quantum value. For at least half of the others the dual matrix is predicted by a regression and then certified.
- 7.6, 4.7, 2.9, 3.1 and 2.5 times more certified bounds per second than MOSEK at n = 7, 16, 28, 52 and 88
  (paired runs, ten threads, MOSEK in the dual form it recommends), from coefficients to certified bounds.
  Values agree: 1,040 instances solved by both at tolerance 1e-9, none of MOSEK's bounds below our proven lower bounds.
- All 2,097,152 moment subsets between NPA levels 1 and 2 of I3322, certified in 30 s.
  Level 2 is reached with 16 extra moments, not 8 as reported in arXiv:2607.14755, and a theorem that needs 24 programs
  says exactly which subsets reach it.
- [`proofs/`](proofs/): integer certificates for these statements and for the 88 hardest inequalities, with short checkers
  that do not use this package.
- On a Tesla T4 the interior point is 2 to 5 times faster than the ADMM and 8 to 19 times slower than the laptop (FP64 is slow on a T4,
  and the GPU version does not have the third-order start and the Nesterov-Todd direction yet).

Headline metric: certified bounds per second (and per joule) at a fixed accuracy.

## Status

| Phase | Content | State |
|---|---|---|
| 1 | Single-GPU JAX prototype, CHSH level 1 = 2√2 | **implemented** |
| 2 | General builder: CHSH, CGLMP d=3, I3322, random; levels 1, 1+AB, 2 and higher (`1+AB+AAB+ABB`, 3) | **implemented** (tests for known values included) |
| 3 | FP64 certification; check against MOSEK | **done**: proven end to end (Rump's Cholesky test); 0 violations on 450 random instances (`python -m batchnpa.bench.compare`) |
| 4 | Solvers | Batched ADMM and batched interior point (`solvers/`); references: CVXPY pool, Clarabel and MOSEK called directly (`bench/solvers.py`) |
| 5 | Compaction, pipelining, sharding | **implemented**: slot compaction, tail re-packing, stall eviction with eigh/IPM rescue, certified early stop, `shard_map` over devices |
| 6 | MPI across GPUs/nodes, Slurm | not started (single-GPU Slurm script in `bench_remote/`) |
| 7 | Symmetry reduction | relabelling orbits for certificate reuse (`screen/`) and for the subset lattice (`lattice/`); no block-diagonalisation yet |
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

Proven intervals with the interior-point solver, here for three relaxations of different size in
one batch (row masks):

```python
import numpy as np
from batchnpa.builder import (I3322_SCENARIO, build_moment_structure, i3322, level_mask,
                              mask_from_words, objective_matrices)
from batchnpa.builder.objectives import cg_group_map
from batchnpa.certify import certify_batch, certify_lower
from batchnpa.solvers.ipm_native import make_ipm

ms = build_moment_structure(I3322_SCENARIO, "2")
cg = np.tile(i3322(), (3, 1))
C, offset = objective_matrices(ms, cg)
A = lambda x: (0, x, 0)
mask = np.stack([level_mask(ms, "1+AB"), level_mask(ms, "2"),
                 mask_from_words(ms, "1", [(A(0), A(1)), (A(1), A(0))])])
solver = make_ipm(ms, tol=1e-9)                 # C kernel in threads; NumPy without a compiler
res = solver.solve(C, offset, mask)
upper = certify_batch(ms, C, offset, res.Y, mask=mask)["bound"]
lower = certify_lower(ms, cg @ cg_group_map(ms), offset, res.y, solver.G0, solver.mu0, mask)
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

Every rounding error is covered: λ_max(Y) < μ is proven with Rump's floating-point Cholesky
test (`certify/verified.py`), the sums carry Higham's γ_k bounds, and the rounding of `C` is
included. The assumptions are IEEE 754 arithmetic and a BLAS without Strassen-type products.
`certify_lower` proves lower bounds on the relaxation in the same way.

**Interior point** (`solvers/ipm_native.py` with the C kernel in `native/`, `solvers/ipm.py` in
NumPy, `solvers/ipm_jax.py` for GPUs). All instances share one feasible set, so they share its
analytic center X_c. Because <F_k, X_c⁻¹> = 0 there, X_c and t X_c⁻¹ − C are strictly feasible for the
primal and the dual of *every* objective C. Every iterate therefore carries a lower and an upper
bound, and an instance can stop as soon as a target is proven. The native kernel moves this start along the central
path with a third-order expansion that is again exactly feasible, starts in FP32, and uses the Nesterov-Todd direction where half
a Schur matrix is worth an eigendecomposition (n >= 28 in FP32, n >= 52 in FP64). 8 to 10 iterations are typical. The C
kernel is compiled on first use with the system compiler.

**Quantum values** (`screen/flow.py`, `screen/seesaw.py`, `screen/chain.py`, `bench/atlas.py`). `flow.upper(cg)` returns closed-form
upper bounds for 3322 in 0.014 us each; they equal the local bound whenever no no-signalling box beats it. Lower bounds come from explicit
strategies: random see-saw starts in dimension 2 to 4, then strategies of dimension 8 to 40 grown from the I3322 chain.
`certify/decide.py` compares such intervals with outward rounding.

**Predicted duals** (`screen/dual_predict.py`). Level 1+AB proves "the quantum value is the local value" through a 15 x 15 matrix with 63 free entries. A ridge regression
guesses them, the other entries follow exactly, and the result goes through the usual certificate, so a wrong guess can only cost time. It makes the atlas 1.44, 1.55 and 1.38 times faster
in paired runs, without changing one decision.

**Two-qubit bounds** (`builder/pauli.py`, `solvers/qubit.py`, `certify/sos.py`, `bench/dimension.py`). A projector on a qubit is 0, 1 or of rank one, so 13 cases cover all two-qubit strategies: twelve
with a constant measurement (ordinary NPA levels) and one with six reflections that satisfy S_i S_j + S_j S_i = 2 g_ij. Exact statements use sums of squares on a face,
where the numerical kernel of the dual is recognized as simple fractions and the rest is solved exactly.

**Row masks** (`builder/masks.py`). `solve(..., mask=m)` restricts instance i to the rows with
`m[i, j] = True`, in both solvers and in the certificate, so one batch can hold relaxations of
different size.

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
  builder/   reduce.py, operators.py, moment.py, objectives.py, masks.py
  solvers/   ipm_native.py, ipm.py, ipm_jax.py (interior point), admm_jax.py, admm_numpy.py,
             polyproj.py, common.py, reference.py
  native/    C kernels (interior point, see-saw, closed-form duals, certificates), compiled on first use
  certify/   bounds.py (upper), inner.py (lower), verified.py (Rump's Cholesky test), decide.py (comparisons),
             exact.py (integer witnesses)
  screen/    flow.py (closed-form duals), seesaw.py and chain.py (strategies); certificate reuse: walls, orbits, transfer LP
  lattice/   moment selection: symmetry, certified values of all subsets, the row theorem (deletion.py), exact checks
  hierarchy.py, check_hierarchy.py   exact rational certificates
  parallel/  devices.py (CPU/GPU device sharding)
  bench/     atlas, duel (paired runs against MOSEK), solvers, precision, validate_masks, mosek_check, escalate,
             open_cases, figures;
             run, sweep, census, compare, replay, cpu_baseline, safety, energy, roofline, runlog
  pilot/     CHSH level-1 pilot with exact certificates (see below)
bench_remote/  Modal app, Colab/Kaggle notebook, Slurm script
notebooks/   chsh_gpu.ipynb (pilot on a free GPU)
proofs/      integer certificates and independent checkers
results/pasc27/  data and figures of docs/PASC27.md (round2/: the current results)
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
