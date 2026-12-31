# Technical history

A dated record of what was built, why, and what each run showed. Newest entries
go at the **bottom** of the log. Raw data for every logged run is in
[`runs/runs.jsonl`](runs/runs.jsonl); this file holds the interpretation.

## How to use this file

**Logging a run.** Add `--log` (and a short `--label`) to any benchmark command:

```bash
python -m batchnpa.bench.run --family i3322 --level 1+AB --batch 256 --repeats 5 \
    --log --label "gpu-t4-baseline"
python -m batchnpa.bench.compare --batch 50 --log --label "mosek-check"
```

Each line of `runs.jsonl` stores the commit (and whether the tree had
uncommitted changes), CPU/GPU model, usable cores, library versions, thread
environment variables, every solver setting, and the results. Load it with
`pandas.read_json("docs/runs/runs.jsonl", lines=True)`.

**Rules for benchmark-grade numbers**
- Commit before running; a run with `git.dirty = true` is exploratory only.
- Use `--repeats 5` or more and quote the median (the scripts report medians).
- Compile time is reported separately and is not in the throughput.
- Set and record thread counts (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
  MOSEK's `--ref-threads`). An unfair baseline invalidates the comparison.
- Note anything else running on the machine. Laptop numbers are for regression
  tracking, not for the paper.

**Adding an entry.** Add one entry per piece of work: date, commit(s), what
changed and why, results (table plus run ids), decisions, open issues. Results
from before the run log existed are marked *(not in log)*.

---

## Machines

| Name | CPU | Cores | GPU | Notes |
|---|---|---|---|---|
| laptop | Intel i7-10750H @ 2.60 GHz | 6 cores / 12 threads | none used (JAX CPU backend) | 15 GB RAM; development only |
| colab/kaggle | varies | varies | T4 16 GB (Colab, Kaggle), P100 16 GB (Kaggle) | free tier; session limits |
| cluster | TBD | TBD | V100, A100 | access to be confirmed |
| modal | varies | varies | T4, L4, A10G, A100, H100 | pay per second; cost metric |

---

## Log

### 2026-11-30 · Phases 1–2: builder, batched ADMM, certification · `1addc3d`

**Built**
- `builder/`: Collins–Gisin operator lists for NPA levels 1, 1+AB and 2; word
  reduction (idempotence, orthogonality, Alice–Bob commutation); `w` and `w†`
  identified (real moment matrix); equality groups `cls`/`counts`; zero and
  identity groups fixed. Families: CHSH, I3322, CGLMP d=3, random (instance `i`
  uses seed `base + i`).
- `solvers/admm_jax.py`: the whole batch in one jit-compiled kernel;
  `check_every` iterations per device call; masking of finished instances;
  ahead-of-time compile timed separately. `solvers/admm_numpy.py`: the same
  algorithm in NumPy (tests, oracle).
- `certify/bounds.py`: FP64 bound from any dual matrix
  `Y`: `offset + Σ_fixed v_g r_g + Σ_free |r_k| + n·max(0, λ_max(Y)) + rounding slack`.
- `solvers/reference.py`: CVXPY reference (MOSEK, SCS, Clarabel).

**Moment-matrix sizes** (checked against the literature)

| Scenario | Level 1 | 1+AB | 2 |
|---|---|---|---|
| CHSH (2222) | 5 | 9 | 13 |
| I3322 (3322) | 7 | 16 | 28 |
| CGLMP₃ (2233) | 9 | 25 | 41 |

CHSH level 1 has 11 groups (1 fixed).

### 2026-11-30 · Environment setup

- Ubuntu 24.04 with system Python 3.12: `pip install` is blocked (PEP 668), and
  `python3-venv` is not installed by default. Fix: `sudo apt install
  python3-venv python3-pip`, then use a venv in `.venv/` (git-ignored).
- Installed: numpy 2.5.5, scipy 1.18.1, jax 0.12.1 (CPU), cvxpy, clarabel, scs,
  mosek 11.2.9.
- The MOSEK license is kept as `mosek.lic` in the repo root; `*.lic` is
  git-ignored. Point to it with `MOSEKLM_LICENSE_FILE`.
- First test run: 18/18 passed.

### 2026-11-30 · Known values verified with Clarabel *(not in log)*

| Problem | BatchNPA certified bound | Clarabel | Reference |
|---|---|---|---|
| CHSH, level 1 | 2.8284341 | — | 2√2 = 2.8284271 |
| CGLMP₃, 1+AB | 2.914854 | — | 1 + √(11/3) = 2.914854 |
| I3322, level 1 | 0.375 | 0.375 | |
| I3322, 1+AB | 0.2514709 | 0.2514709 | |
| I3322, level 2 | 0.2509576 (ADMM not converged) | 0.2509398 | |

The I3322 1+AB test range, first set from memory, was tightened to the
verified 0.2514709.

### 2026-11-30 · Phase 3, first MOSEK comparison *(not in log)*

Batch of 50 random inequalities per case; batched ADMM in JAX FP32, tol 1e-5;
MOSEK 11.2.9 with 1 thread, tol 1e-8. Times are on the laptop.

| Case | n | Violations | Median bound − MOSEK | Worst | Converged | ADMM | MOSEK |
|---|---|---|---|---|---|---|---|
| CHSH 1 | 5 | 0 | 1.4e-5 | 1.3e-4 | 100% | 0.08 s | 0.53 s |
| CHSH 1+AB | 9 | 0 | 4.1e-5 | 4.8e-4 | 100% | 0.42 s | 1.16 s |
| CHSH 2 | 13 | 0 | 9.2e-5 | 3.5e-4 | 100% | 2.37 s | 2.66 s |
| I3322 1 | 7 | 0 | 2.7e-5 | 4.4e-4 | 100% | 0.15 s | 0.86 s |
| I3322 1+AB | 16 | 0 | 2.9e-4 | 3.1e-2 | 98% | 18.4 s | 2.99 s |
| I3322 2 | 28 | 0 | 6.9e-4 | 1.2e-1 | 92% | 106 s | 10.2 s |
| CGLMP₃ 1 | 9 | 0 | 7.3e-5 | 8.7e-4 | 100% | 0.39 s | 0.85 s |
| CGLMP₃ 1+AB | 25 | 0 | 4.1e-4 | 2.7e-2 | 96% | 46.6 s | 8.13 s |
| CGLMP₃ 2 | 41 | 0 | 9.1e-4 | 3.7e-3 | 100% | 30.7 s | 27.4 s |

Safety held: 0 of 450 certified bounds were below MOSEK. But a few instances
ran to `max_iter` = 20 000 without converging; they dominated batch time and
gave loose bounds.

### 2026-11-30 · ADMM stall diagnosed and fixed · `5759d68`

**Diagnosis.** In the stuck instance (I3322 1+AB, random seed 44) the primal
residual reached 1.9e-5 at iteration 1 000, then *grew* to 9e-3 and stayed
there. With ρ held fixed, the same instance converged to 1e-15 by iteration
5 000 and matched Clarabel (5.645789). Cause: ρ was rebalanced every 50
iterations (×/÷ 2 when the residual ratio exceeded 10) and oscillated. ADMM's
convergence guarantee needs ρ to settle eventually. FP32 was ruled out: FP64
gave identical iteration counts.

**Variant sweep** (NumPy FP64, tol 1e-6, 30 random instances, max 20 000 iterations;
iterations shown as median / p90 / max) *(not in log)*

| Variant | I3322 1+AB | CGLMP₃ 1+AB | I3322 2 |
|---|---|---|---|
| old: adapt every 50 | 1050 / 11405 / 20000 (90% conv.) | 800 / 20000 / 20000 (87%) | 2575 / 20000 / 20000 (87%) |
| fixed ρ = 1 | 1000 / 2810 / 5050 | 750 / 1650 / 1750 | 2475 / 7370 / 14150 |
| fixed ρ + objective scaling | 1550 / 3535 / 9150 | 1125 / 2405 / 4500 | 3625 / 8125 / 20000 (97%) |
| adapt, doubling interval + scaling | 1375 / 3015 / 4600 | 1000 / 2005 / 2150 | 2750 / 7195 / 14300 |
| … + over-relaxation α = 1.6 | 1775 / 4290 / 8450 | 1225 / 2610 / 3700 | 4525 / 10405 / 20000 (97%) |
| **doubling + scaling, ρ₀ = 0.25 (chosen)** | **925 / 2505 / 5200** | **700 / 1605 / 2000** | **2300 / 6585 / 11800** |
| doubling, no scaling | 975 / 2705 / 4750 | 750 / 1615 / 2000 | 2325 / 6630 / 12000 |
| doubling interval ×1.5 | 1250 / 2945 / 4150 | 1000 / 1810 / 2050 | 2800 / 7060 / 13350 |
| μ = 5 | 1250 / 2820 / 4600 | 825 / 1950 / 2100 | 2600 / 7225 / 14300 |

**Decisions**
- Adapt ρ, but double the interval between updates after each update.
- Scale each objective to ‖C‖_F = 1 (about the same speed as unscaled here,
  but robust to coefficient magnitude); ρ₀ = 0.25.
- Over-relaxation is kept as the option `relax` but is off: it was slower in
  every case.
- The JAX and NumPy backends give identical iteration counts (values differ by
  at most 1e-13 in FP64).
- Regression test added for the seed-44 instance.

**MOSEK comparison after the fix** (same setup as above; run `7fe7818ce74d` at
commit `73e4187` reproduces it)

| Case | Converged | Worst bound − MOSEK | ADMM | MOSEK |
|---|---|---|---|---|
| I3322 1+AB | 98% → **100%** | 3.1e-2 → **1.1e-3** | 18.4 → **3.7 s** | 3.4 s |
| I3322 2 | 92% → **100%** | 1.2e-1 → **2.4e-3** | 106 → **42 s** | 10.7 s |
| CGLMP₃ 1+AB | 96% → **100%** | 2.7e-2 → **2.4e-3** | 46.6 → **3.9 s** | 8.6 s |
| CGLMP₃ 2 | 100% | 3.7e-3 → 3.2e-3 | 30.7 → 22 s | 30.3 s |

Other cases were unchanged. Violations: 0 / 450.

### 2026-11-30 · Run log added; first logged baselines · `73e4187`

`bench/runlog.py`; `--log`/`--label` on `bench.run` and `bench.compare`.

Laptop, JAX CPU FP32, tol 1e-5, `OMP_NUM_THREADS=1`, 5 repeats (medians):

| Run id | Case | Batch | Iterations (median) | Solve | Certify | Certified bounds/s |
|---|---|---|---|---|---|---|
| `54c44511f04b` | CHSH 1 | 1000 | 100 | 0.37 s | 0.11 s | 2083 |
| `7814728b831e` | CGLMP₃ 1+AB | 256 | 1150 | 15.4 s | 0.04 s | 16.6 |
| `5e3894af2968` | I3322 1+AB | 256 | 2000 | 11.5 s | 0.04 s | 22.2 |
| `7fe7818ce74d` | MOSEK comparison, all 9 cases | 50 each | — | — | — | 0 violations |

The named-family runs repeat a single inequality `batch` times, so every
instance needs the same number of iterations (no stragglers). Random batches
are the realistic case.

**Correction:** earlier notes said the laptop had "1 core". That was wrong:
`nproc` was run with `OMP_NUM_THREADS=1`, which it obeys. The laptop has 12
logical cores, and JAX's CPU backend may use several of them. The laptop
timings above are therefore not single-core numbers.

### 2026-11-30 · Poster direction decided; multi-GPU benchmark tooling

**Target:** ACM Student Research Competition poster at PASC27. The PASC26
deadline was 31 January, so expect about late January 2027 (to be confirmed
once the call is out).

**Novelty discussion.** None of the components is new on its own: NPA, ADMM
for SDPs, VSDP-style certification (Jansson et al.), NPA symmetry reduction
(Ioannou & Rosset), and GPU SDP solvers (cuADMM, cuLoRADS, cuHALLaR), which all
target *one large* SDP. A quick literature search found no batched or GPU
solver for *many independent* NPA SDPs. The nearest work is batched GPU
gradient descent for *lower* bounds (arXiv 2610.01699), which pairs naturally
with our certified *upper* bounds. A full literature review is still needed.

**Chosen framing:** throughput-oriented SDP, plus mixed precision made safe by
certification, plus a science result:
1. Shared-structure batching; the key result is the crossover against MOSEK
   (bounds/s, bounds/J, $/10⁶ bounds) by batch size and problem size.
2. FP32 iterations with an FP64 certificate: every bound is valid however
   rough the solve, so precision becomes a free speed knob. This should matter
   most on GPUs with weak FP64 (T4, L4, A10G) versus V100/A100/H100.
3. **Science demo: NPA hierarchy-tightness census.** For ~10⁶ random Bell
   inequalities (3322, CGLMP₃), certified bounds at levels 1, 1+AB and 2 on
   the same instances, the distribution of gaps between levels, and the
   fraction violating the local bound. Chosen over boundary mapping, because
   2D quantum-set slices with NPA already exist (Goh et al. 2018).

Expected reviewer question: "these are embarrassingly parallel, so why not run
MOSEK on many cores?" The answer must be efficiency on the same hardware, so
MPI scaling is de-emphasised.

**GPUs planned:** T4 (Colab/Kaggle), P100 (Kaggle), V100 and A100 (cluster,
access to be confirmed), Modal (T4, L4, A10G, A100, H100).

**Tooling added**
- `bench/sweep.py`: problem × batch size × precision grid (`--preset quick|full`).
  Records median solve time, certification time, certified bounds/s, GPU
  energy per bound (NVML), peak device memory, iterations (median/p90/max)
  and convergence; stops increasing the batch size after an out-of-memory error.
- `bench/energy.py`: NVML energy counter (Volta and newer), falling back to
  power sampling (P100).
- The run log now records the GPU model, memory, driver and power limit, plus
  the platform (`BATCHNPA_PLATFORM`). A git commit can be passed by
  environment for runs without `.git`.
- Launchers in `bench_remote/`: `modal_app.py` (uploads the repo without
  `.venv`, `.git`, `docs` or `*.lic`, checked with Modal's own matcher, and
  appends results to the local log), `gpu_benchmark.ipynb` (Colab/Kaggle) and
  `slurm_single_gpu.sh`.
- Tested on CPU only. No GPU run yet.

### 2026-11-30 · Contributions refined; factorization-free PSD projection

**Contributions (after the user's literature review)**
1. *Batching across Bell inequalities.* Existing GPU SDP solvers batch cones
   inside one problem, and the quantum-information GPU work (Boghiu & Simonov)
   solves problems one at a time.
2. *Precision as a free knob, because of certification.* Iterate in FP32 or
   lower and certify in FP64. A low-precision solve cannot give a wrong bound,
   only a looser one, and the looseness is measurable.
3. *Batched, factorization-free PSD projection.* Composite polynomial filtering
   (Kang, Han, Groudiev, Yang, arXiv:2507.09165) needs only matrix
   multiplications, which suit tensor cores. It was proposed for single large
   problems; using it batched, inside NPA, with certification is new.

**Implementation** (`solvers/polyproj.py`): Π(X) = ½X(I + sign(X)), with sign
given by a composite of odd quintics. The coefficients were checked digit by
digit against Tables 1 and 2 of the v2 PDF: single precision T = 10 (31 GEMMs),
half precision T = 7 (22 GEMMs). Deviations from the paper:
- scaling by ‖X‖_F instead of Lanczos (n ≤ 41 costs < 1 digit);
- in half precision, no rescale after the last step. The paper's final ÷1.01
  leaves sign ≈ 0.99, i.e. 0.5% error. FP16 median error 4.3e-3 → 2.6e-3.

Without the rescaling at all, FP16 overflows to NaN. Settings added:
`psd_projection`, `poly_dtype`, `matmul_precision` (JAX), and a warm start
(`warm_projection`, `warm_poly_dtype`, `warm_iters`).

**Projection accuracy** (relative Frobenius error vs `eigh`, random 28×28) *(not in log)*

| Variant | Compute | Median | Max |
|---|---|---|---|
| poly-single | FP32 | 1.2e-6 | 2.4e-6 |
| poly-single, 16/28 eigenvalues ≈ 0 | FP32 | 1.2e-5 | 1.6e-5 |
| poly-half | FP16 | 2.5e-3 | 6.4e-3 |
| poly-half | BF16 | 2.8e-2 | 1.2e-1 |

BF16 is too coarse (8-bit mantissa), so FP16 is the half-precision format to use.

**Inside ADMM** (30 random instances; bound − optimum, where the optimum comes
from a tol 1e-9 solve) *(not in log)*

| Case | Projection | Iterations (med/max, tol 1e-5) | Bound − opt (median) |
|---|---|---|---|
| CHSH 2 | eigh FP32 | 400 / 3050 | 8.8e-5 |
| CHSH 2 | poly-single FP32 | 400 / 3050 | 8.3e-5 |
| I3322 1+AB | eigh FP32 | 725 / 4000 | 2.8e-4 |
| I3322 1+AB | poly-single FP32 | 725 / 4050 | 2.8e-4 |
| CHSH 2 | poly-half FP16 | never converges | 1.4e-2 (min +3.1e-3: still valid) |

- poly-single is a drop-in replacement for eigh: same iterations, same bounds.
- FP16 stalls at residual ≈ 5e-3 after about 200 iterations (eigh passes that
  level by iteration 100). So FP16 is useful only as (a) a short warm start or
  (b) **coarse certified bounds for screening**. In the census, an instance
  whose cheap FP16 bound is already below the local bound is settled; only
  borderline instances need FP32. Certification makes that decision safe:
  adaptive precision with certificates.
- FP16 warm start (100 iterations), I3322 1+AB, 64 instances, JAX: iterations
  550/4050 → 500/3100, same bounds.

**Laptop CPU, JAX FP32, I3322 1+AB, B = 64** (indicative only; GPU is the real test):
eigh 5.04 s; poly-single 4.34 s; poly-single-tf32 4.13 s; warm16 3.29 s;
screen16 0.38 s (300 iterations, coarse bounds); FP64 eigh 6.81 s.

**Sweep:** `--projections eigh,poly-single,poly-single-tf32,warm16,screen16` is
now in both presets. On A100/H100, `poly-single-tf32` (TF32 tensor cores) vs
`poly-single` (true FP32) is another point on the precision axis.

### 2026-11-30 · Census driver; local bounds; batch sharding over devices

**Local bound** (`builder.local_bound`): maximum over all deterministic
strategies (16 / 64 / 81 for 2222 / 3322 / CGLMP₃). Checked: CHSH 2, I3322 0,
CGLMP₃ 2.

**Census driver** (`bench/census.py`): random inequalities, then stages
FP16 level-1 screen → L1 → L1+AB → L2 in FP32. Each stage runs only on
undecided instances. An instance is settled when its certified bound ≤ L + δ,
with δ = 1e-4 × (local range). Sub-batches are padded to powers of two so the
compiled solvers are reused. Per-instance data goes to `results/*.npz`, the
summary to the run log.

**First census, 3322, 256 Gaussian full-probability inequalities** (laptop CPU) *(not in log)*
- Settled by stage: screen 2%, L1 30%, L1+AB 64%, L2 3%; 3 undecided.
- The 3 undecided were **artifacts**. Solved tightly (FP64, tol 1e-10, and
  Clarabel), each level-2 bound equals L within 1e-9. FP32 at tol 1e-5 leaves
  bounds about 1e-4 relative above the truth, the same size as δ. **Fix needed:**
  a final FP64 tight stage for the few undecided instances (an FP16 → FP32 →
  FP64 ladder).
- The FP16 screen settled only 2%: at δ = 1e-4 its bounds (~1e-2 loose) are too
  coarse. Screening only pays off when δ is large or the margin is large.

**Which random inequalities violate?** (level 1+AB, tol 1e-6, 512 each)

| Scenario | Full-probability N(0,1) | Correlator-only N(0,1) (XOR games) |
|---|---|---|
| 2222 | 0.0% | 21.7% (>1e-3 of range) |
| 3322 | 0.0% | 50.6% |

Consistent with "quantum beats classical in almost any XOR game" (Ambainis
et al. 2012). But level 1 is exact for XOR games (Tsirelson), so there are no
hierarchy gaps there. **Marginal-strength sweep** (3322, correlators plus λ ×
marginals, 256 instances; the run was killed after two λ values):

| λ | Violating | Gap L1−L1AB (rel., median among violating) | Gap L1AB−L2 |
|---|---|---|---|
| 0 | 50.4% | −2.9e-6 (≈0, Tsirelson: correct) | ≈0 |
| 0.5 | 4.7% | 3.5e-2 | ≈0 |

→ Candidate science plot: violation fraction and hierarchy gaps against λ.

**Batch sharding** (`BatchedADMM(..., devices=...)`, `parallel/devices.py`,
`--devices all --cpu-devices auto`): the batch is split over devices with
`jax.shard_map` (one slice per device, no communication) and padded to a
multiple of the device count. On CPU, XLA's batched `eigh` loops over the
matrices one at a time (1.3 cores busy), so all earlier laptop `eigh` timings
were effectively single-core. `OMP_NUM_THREADS` has no effect on JAX. The same
code splits a batch over several GPUs (e.g. Kaggle T4×2). Test: 4 CPU devices,
B = 10, gives identical iterations and values to 1 device.

I3322 1+AB, B = 1000, laptop (6 cores / 12 threads); timings noisy because
another job was running *(not in log)*:

| CPU devices | eigh | cores busy | poly-single |
|---|---|---|---|
| 1 | 194 s | 1.3 | 155 s |
| 6 | 60 s | 6.1 | 90 s |
| 12 | 60 s | 10.1 | 74 s |

- 6 devices is the limit (6 physical cores).
- Slow instances dominate: median 500 iterations, max 7850. Each device waits
  for the slowest instance in its slice, so compaction is the next speed-up.
- **poly-single had 1 of 1000 instances run to max_iter (20000)**, while eigh's
  max was 7850. Not a perfect drop-in; fall back to eigh for stalled instances.

### 2026-11-30 · First GPU run (Modal T4, pre-fix code) · run `9c570cc15d5d`

Commit `caac9ef`, quick preset, masking only. The run was stopped after 62
configurations (the remaining I3322 L2 cases were superseded by the fixes
below). Results were parsed from the streamed output: that code logged only at
the end, which is now fixed.

**What worked**
- Everything converges and certifies on the GPU; NVML energy per bound works.
- Easy problems scale with batch size: CHSH L1 eigh goes from 841 to 4044
  bounds/s (B = 64 → 4096); the polynomial projection reaches 4811 and TF32 5011.
- **FP64 costs 6–12× on the T4** (I3322 1+AB B = 4096: 375 s vs 30 s FP32),
  which supports mixed precision.

**Problem 1: stragglers grow with batch size.** I3322 1+AB eigh: 324 → 124 →
133 bounds/s for B = 256 → 1024 → 4096, while the maximum iterations rose from
4100 to 13 150 (median 500). CGLMP₃ 1+AB: 123 → 44.

**Problem 2: polynomial stalls at scale.** For B ≥ 1024, some instances hit
20 000 iterations, making poly-single 3–4× slower than eigh.

**Problem 3: certification is the bottleneck on easy problems.** CHSH B = 4096:
certification 0.62 s vs solve 0.40 s.

**Projection crossover** (time per iteration at B = 4096, i.e. solve time /
maximum iterations):

| n | eigh | poly-single FP32 | screen16 FP16 |
|---|---|---|---|
| 5 | 0.50 ms | 0.23 ms | — |
| 16 | 2.3 ms | 5.4 ms | 1.8 ms |
| 25 | 12.1 ms | 11.4 ms | — |

The T4 (Turing) has no TF32 and no FP32 tensor cores, so poly-single-tf32
equals poly-single. eigh cost rises steeply from n = 16 to 25. The crossover
is expected at n ≳ 25; the A100/H100 tensor-core test and n = 41 are needed.

### 2026-11-30 · Fixes: compaction, eigh fallback, batched certification · `8e1890a`

- **Compaction** (`settings.slots`): a fixed number of slots; once
  `refill_frac` of them are free, finished instances are harvested and queued
  ones take their slots. Masking = slots ≥ batch. The rho schedule is now **per
  instance** (`adapt_points`), so trajectories do not depend on when an
  instance enters a slot. JAX iterations now equal the NumPy reference
  exactly (test), and compaction gives the same per-instance iterations and
  values as masking (test).
- **eigh fallback** (`fallback_after`, default 3000, polynomial projections
  only): unconverged instances are frozen and finished by an eigh solver
  continuing from their state.
- **Batched certification**: vectorized over the batch, bincount group sums,
  threads. Matches the per-instance version to 1e-12. B = 4096:
  n = 5 0.22 → 0.007 s (33×); n = 16 0.27 → 0.046 s (6×); n = 41 0.88 → 0.31 s
  (3×, limited by eigvalsh itself).
- **Sweep**: `mask`/`compact` modes, `gpu` preset with CGLMP₃ L2 (n = 41), and
  **one log record per configuration**. The Modal app streams records back
  (`remote_gen`), so a timeout keeps finished work.
- **Modal pitfall:** stopping the local `modal run` left the remote app
  running; it had to be stopped with `modal app stop`. Now documented in the app.

**Laptop check** (6 CPU devices, I3322 1+AB, B = 256, compaction slots = 64)
*(scratch log, not in main log)*:

| Projection | mask | compact | Speed-up | Evicted to eigh |
|---|---|---|---|---|
| eigh | 8.03 s | 3.00 s | 2.7× | — |
| poly-single | 3.55 s | 2.19 s | 1.6× | 7 / 256 (all converged) |

**Census updates:** compaction in every stage; `--family mixed --lam`
(correlators + λ × marginals; checked to reproduce the earlier experiment's
instances); an FP64 polish stage (eigh, tol 1e-9) applied only to *borderline*
undecided instances (bound − L ≤ 1 % of range), since clear violations cannot be
settled by precision. Smoke test, λ = 0.5, n = 128: settled screen 1 %, L1 27 %,
L1+AB 59 %, L2 5 %, polish 2 % (2 of 5 borderline were FP32 artifacts);
candidate violations 7 %.

### 2026-11-30 · T4 confirms compaction · Modal sweep `modal-t4-fixes` (commit `8e1890a`)

| T4, I3322 1+AB, B = 4096 | masking | compaction (slots = B/4) |
|---|---|---|
| eigh | 140.5 bounds/s, 0.494 J/bound | **481 bounds/s, 0.143 J/bound** (3.4×) |
| poly-single (+ eigh fallback, 61 evicted) | 234 bounds/s | **523 bounds/s, 0.124 J/bound** |
| certification | 0.06 s (was 0.94 s before batching) | |

Before the fixes, poly-single at B = 4096 managed 38 bounds/s, so the fallback
plus compaction gives a 14× improvement. FP16 screening reaches 6187–6522
bounds/s (coarse bounds). Remaining rows (I3322 L2, CGLMP₃ L2) are in the run log.

### 2026-11-30 · λ census (3322, correlators + λ × marginals, 512 per λ, CPU, 6 devices)

Runs `2eb03bb94717`, `c7516c66defc`, `ff25af8cbc93`, `af5beb5c336a`,
`c9cb4ba20075`, `c68025f08df1`. These are marked `dirty` only because docs had
uncommitted edits; the code was at `8e1890a`. The dirty flag now ignores docs.

| λ | violating | gap L1−L1AB (median, rel.) | gap L1AB−L2 (median / max) | wall |
|---|---|---|---|---|
| 0 | 54.5 % | −6e-5 (≈0, Tsirelson) | ≈0 / 1.3e-4 | 358 s |
| 0.25 | 13.7 % | 1.3e-2 | −2e-5 / 7.6e-4 | 204 s |
| 0.5 | 5.1 % | 1.7e-2 | 4e-5 / 3.3e-4 | 107 s |
| 1 | 2.5 % | 2.1e-2 | 2e-5 / 1.8e-4 | 102 s |
| 2 | 0.6 % | 1.4e-2 | 7e-5 / 2.2e-4 | 24 s |
| 4 | 0.0 % | 6.7e-3 | 1e-6 / 1.6e-4 | 20 s |

- The violation fraction falls monotonically as marginals grow.
- Marginals break level-1 exactness at once (a gap of ~1–2 % of the range).
- The L1AB−L2 gap is at the FP32 noise floor (the λ = 0 control shows ±1e-4).
  Resolving it needs tighter (FP64) re-solves of those instances.

### 2026-11-30 · HPC methods (merge `72e8412`, from branch `hpc-methods` `90e0cb0`)

Applied from the user's checklist (★ = flagged as key):

| Method | Implementation |
|---|---|
| ★ batched linear algebra, ★ JIT fusion, contiguous (B,n,n) | already in place |
| keep data on device | only finished slots copied to host (on-device gather, power-of-two buckets); Z only when the fallback needs it |
| asynchronous execution | one chunk always in flight: host reads chunk k's flags while chunk k+1 runs (decisions lag one chunk; finished slots are frozen, so this is safe) |
| ★ pipelining | `BatchedADMM.solve_certify`: finished instances certified on CPU threads during the solve (identical bounds, tested); census generates the next chunk in a background thread; generation vectorized (4×) |
| checkpoint/restart | census: atomic checkpoint per chunk, `--resume` (rejects changed settings; resumed == uninterrupted, tested). Sweep: `--out --resume` skips finished configurations |
| warm-up | `warmup(B)` runs every compiled kernel once on dummy data (same B), including the eigh rescue solver; rescue batches rounded to powers of two; compile time kept out of solve time |
| per-precision tolerance | `--tol-by-dtype` (default: the same target for all, for fair speed comparisons) |
| ★ profiling / roofline | `--profile DIR` (JAX trace); XLA cost analysis per kernel (FLOPs and bytes **per iteration**, since XLA counts a loop body once; checked: 308 kFLOP vs ≈254 kFLOP analytic for poly n = 16); `bench/roofline.py` against nominal peaks (T4 … H100, A100 40/80 GB distinguished) |
| energy | NVML (GPU) already; RAPL (CPU) added. On the laptop RAPL needs `sudo chmod o+r /sys/class/powercap/intel-rapl:*/energy_uj` |
| Modal robustness | Volume `batchnpa-results`, committed after every configuration; in-process sweep with resume; `cpu=8`; `spawn` + `fetch`; launch with `modal run --detach bench_remote/modal_app.py::main` |
| CUDA Graphs | deferred: XLA manages command buffers; A/B its flags on GPU later |
| MPI, dynamic scheduling across ranks, NUMA, bucketing | deferred (Phase 6/7) |
| ★ symmetry reduction, Anderson acceleration, warm start from lower levels | deferred (algorithmic work) |

### 2026-11-30 · Higher NPA levels (`d837f43`)

The user decided to keep 1, 1+AB and 2 as the core; add one higher census
stage on unsettled instances; and use higher levels as a GPU stress test.

- General level syntax: an integer k, or terms like `1+AB+AAB+ABB`.

| Scenario | 1 | 1+AB | 2 | 1+AB+AAB+ABB | 3 |
|---|---|---|---|---|---|
| 2222 | 5 | 9 | 13 | 17 | 25 |
| 3322 | 7 | 16 | 28 | **52** | **88** |
| 2233 | 9 | 25 | 41 | **89** | **137** |

- Correctness (Clarabel): I3322 level 3 = **0.2508757** (literature 0.250876);
  1+AB+AAB+ABB = 0.2508896. BatchNPA (FP32, 50 000 iterations, tol 1e-7 not
  reached) gives valid but looser bounds: 0.2509319 and 0.2511499.
- **Memory is not the constraint on a T4** (XLA memory analysis, P = 64,
  including the in-flight state copy): 0.04 (n = 28) … 0.41 (n = 88) … 1.00
  (n = 137) MiB/slot for eigh, 0.07 … 0.65 … 1.58 for poly-single. 4096
  slots at n = 137 need ≈ 6.5 GB of 16 GB. The GPU eigh workspace is extra but
  small. **Time per iteration is the constraint**, so the stress test uses a
  fixed iteration count.
- Census default levels: 1, 1+AB, 2, 1+AB+AAB+ABB (the last runs only on
  instances undecided after L2; 8 of 96 in a smoke test).
- Sweep `stress` preset: n = 28, 41, 52, 88, 89, 137; eigh / poly-single /
  TF32 / FP16; `--fixed-iters 200`. Rows report `ms_per_batch_iter` and
  `slot_iters_per_s`.

### 2026-11-30 · T4 masking vs compaction, complete (`modal-t4-fixes`, 48 configs, commit `8e1890a`)

Certified bounds/s (J/bound); compaction uses B/4 slots; FP32, tol 1e-5.

| Case (n) | B | eigh mask | eigh compact | poly mask | poly compact | best vs eigh mask |
|---|---|---|---|---|---|---|
| I3322 1+AB (16) | 4096 | 141 (0.49) | 481 (0.14) | 234 (0.29) | **523 (0.12)** | 3.7× |
| CGLMP₃ 1+AB (25) | 4096 | 45 (1.55) | 159 (0.44) | 113 (0.60) | **235 (0.28)** | 5.2× |
| I3322 L2 (28) | 4096 | 18 (3.91) | 57 (1.22) | 65 (1.06) | **84 (0.82)** | 4.7× |
| CGLMP₃ L2 (41) | 4096 | 5.2 (13.1) | 18.4 (3.78) | 40 (1.68) | **61 (1.10)** | 11.8× |

- Compaction gives 1.5–4.3× on every converging configuration; FP16 screening
  (fixed 300 iterations) is unaffected, as expected.
- **The polynomial projection wins end to end from n = 25 upward, and the
  margin grows with n:** at n = 41, 3.3× over eigh, both with compaction.
- Combined (compaction + polynomial + fallback): 3.7–11.8× over plain eigh
  masking; energy per bound falls 4–12×.
- **0.1 % of I3322 L2 instances do not converge in 20 000 iterations even with
  eigh**: genuinely hard instances; their bounds are certified but looser.
- **The fallback threshold is too aggressive at higher levels.** At L2 the
  90th-percentile instance needs ≈4000 iterations > fallback_after = 3000, so
  12 % of instances (484/4096) moved to eigh, and the rescue took ≈25 s of
  ≈49 s. Next: evict on *stagnation* (no residual progress) instead of a fixed
  count, or scale the threshold with the level.
- Per-iteration costs cannot be read off these rows cleanly (the rescue's eigh
  iterations are mixed in); the fixed-iteration `stress` sweep measures them.

### 2026-11-30 · GPU stress test: per-iteration cost up to n = 137 (Modal T4, `stress-t4-stress`, 72 configs, commit `5ebb55f`)

First run of the Volume-based Modal app: detached, saved after every
configuration, fetched with `::fetch`. Fixed 200 iterations (tol 0, no
fallback), mask mode, FP32 state. ms per batch iteration at B = 1024:

| n (case) | eigh | poly FP32 | poly FP16 | FP32 / eigh | FP16 / eigh |
|---|---|---|---|---|---|
| 28 (I3322 L2) | 3.02 | 3.30 | 1.73 | 0.9× | 1.7× |
| 41 (CGLMP₃ L2) | 12.99 | 7.97 | 3.88 | 1.6× | 3.3× |
| 52 (I3322 1+AB+AAB+ABB) | 17.95 | 10.75 | 4.92 | 1.7× | 3.7× |
| 88 (I3322 L3) | 46.12 | 36.38 | 12.28 | 1.3× | 3.8× |
| 89 (CGLMP₃ 1+AB+AAB+ABB) | 49.87 | 41.00 | 16.40 | 1.2× | 3.0× |
| 137 (CGLMP₃ L3) | 161.6 | 122.6 | 45.17 | 1.3× | 3.6× |

TF32 equals FP32 (the T4 has no TF32). B = 64 and 256 show the same trend; at
B = 64, n = 28, poly is 0.8× eigh.

**The end-to-end gain is larger than the per-iteration gain.** At n = 41, the
earlier sweep gave 3.3× end to end, but only 1.6× per iteration. The likely
cause: the fallback moves the slowest instances into a *small* eigh batch
(rescue P = power of two ≥ evicted count, e.g. 64 slots at 1.2 ms/iteration
instead of 1024 slots at 13 ms). Under plain compaction, the tail of a run
keeps the full-size kernel busy for a few remaining instances. → **Tail
re-packing** (move the last instances into a smaller compiled slot count) is a
general fix, for eigh too.

**Roofline (analytic FLOPs/bytes).** XLA's cost analysis is unusable on GPU:
GEMMs and eigh are cuBLAS/cuSOLVER custom calls it does not count (XLA/analytic
= 0.01–0.10). `bench/roofline.py` now uses analytic counts. At B = 1024:

| n | eigh | poly FP32: GFLOP/s, % peak, GB/s (% of 320) | poly FP16: GFLOP/s, % of TC peak |
|---|---|---|---|
| 28 | 82 GFLOP/s (1.0 %) | 422, 5.2 %, 102 (32 %) | 572 (0.9 %) |
| 52 | 88 (1.1 %) | 830, 10.3 %, 108 (34 %) | 1289 (2.0 %) |
| 137 | 179 (2.2 %) | 1331, 16.4 %, 66 (21 %) | 2565 (3.9 %) |

- Batched small eigh reaches only 1–2 % of peak, which is why it loses.
- The polynomial kernels sit **below both roofs** (≤ 16 % compute, 20–36 %
  bandwidth): they are limited by overhead. Each of the 31 GEMMs is a separate
  small cuBLAS call that writes its result to HBM and reads it back.
- **Fusion opportunity:** evaluate the whole composite polynomial for one
  matrix in a single kernel, with Y kept in shared memory/registers (n ≤ 64:
  64² × 4 B = 16 KB). Traffic drops from (3T+1)·3n² to ≈2n² elements per
  projection; arithmetic intensity rises ~45×, making the kernel compute-bound
  and putting the tensor cores to work. Candidate: a JAX Pallas (Triton) kernel.
  Also padding n to multiples of 16 for the tensor cores.

### 2026-12-02 · First notebook run (Kaggle T4, `quick`, 192 configs, commit `d1add46`) and L4 fused check

**Data.** The full Kaggle `runs.jsonl` (192 records, label `kaggle-quick`,
sweep `ca7c43c5db2c`) was recovered on 2026-12-06 and merged into
`docs/runs/runs.jsonl`; a copy is in
`benchmarks/runs/t4/2026-11-30_kaggle-quick.jsonl`. It agrees with the
console lines recovered earlier with `python -m batchnpa.bench.parse_console`
([`runs/kaggle-t4-quick.console.jsonl`](runs/kaggle-t4-quick.console.jsonl)),
except that the console rounded `converged_fraction` to two decimals: on
I3322 L2 FP32, eigh leaves 0.10–0.27 % and the polynomial 0.07–0.12 % of
instances unconverged at 20 000 iterations (console: 1.0). The
machine had two T4s but only `cuda:0` was used (`--devices` defaulted to 1).
The notebook now passes `--devices all` when there are several GPUs and
writes the log straight to `/kaggle/working`. L4 rows:
`results/modal/fusedcheck-l4-stress.jsonl` (run log `docs/runs/runs.jsonl`,
label `fusedcheck-l4-stress`).

Certified bounds/s, FP32 (FP64: eigh only), tol 1e-5, compaction B/4 slots:

| case (n) | B | eigh mask | eigh compact | poly mask | poly compact | screen16 mask | eigh FP64 compact | it median/max (poly compact) | evicted |
|---|---|---|---|---|---|---|---|---|---|
| CHSH 1 (5) | 64 | 877 | 459 | 684 | 316 | 710 | 292 | 200/450 | 0 |
| CHSH 1 (5) | 4096 | 9280 | 12874 | 20152 | 14686 | 10552 | 2594 | 150/800 | 0 |
| I3322 1+AB (16) | 64 | 156 | 116 | 48 | 42 | 630 | 32 | 550/3950 | 1 |
| I3322 1+AB (16) | 256 | 344 | 339 | 164 | 190 | 2360 | 61 | 500/4100 | 6 |
| I3322 1+AB (16) | 4096 | 125 | 432 | 136 | 409 | 5053 | 38 | 500/14700 | 47 |
| CGLMP₃ 1+AB (25) | 64 | 113 | 77 | 64 | 50 | 639 | 9 | 550/2400 | 1 |
| CGLMP₃ 1+AB (25) | 256 | 130 | 284 | 181 | 173 | 1333 | 25 | 500/3250 | 2 |
| CGLMP₃ 1+AB (25) | 4096 | 46 | 156 | 65 | 194 | 1561 | 13 | 500/9500 | 59 |
| I3322 L2 (28) | 64 | 26 | 30 | 23 | 25 | 611 | 3 | 1000/8400 | 2 |
| I3322 L2 (28) | 1024 | 16 | 49 | 36 | 82 | 1463 | 6 | 900/20000 | 58 |
| I3322 L2 (28) | 4096 | 16 | 51 | 36 | 78 | 1450 | 5 | 950/20000 | 215 |

- **The slow tail sets the throughput.** Median ≈ 500–1000 iterations, maximum
  up to the 20 000 cap; past B ≈ 1024 bounds/s stop growing. Compaction (≈3×)
  and poly (≈1.6×) do not remove it.
- **Compaction loses for small batches and tiny matrices** (B = 64; CHSH n = 5
  at every B ≤ 1024). → `slots="auto"` / sweep mode `auto`: compact iff
  B ≥ 256 and n ≥ 16.
- The stall-based fallback still evicts ≈5 % at L2, B = 4096 (was 12 %).
- FP64 on a T4 is unusable (2–6 bounds/s at L2): FP64 belongs in the CPU or
  A100/H100 polish stage only. `warm16` gives nothing over `poly-single`.
- Agrees with the Modal T4 entry above (`8e1890a`) within ≈10–20 %.

**L4 (Ampere, Triton) fused kernel, ms per batch iteration, × eigh:**

| case (n) | B | eigh | poly-single | poly-fused | screen16-fused |
|---|---|---|---|---|---|
| I3322 L2 (28) | 1024 | 1.46 | 0.79 (1.9×) | 0.57 (2.6×) | 0.46 (3.2×) |
| CGLMP₃ L2 (41) | 1024 | 6.96 | 2.69 (2.6×) | 2.02 (3.5×) | 1.64 (4.3×) |
| I3322 1+AB+AAB+ABB (52) | 256 | 2.32 | 0.84 (2.8×) | 0.50 (4.6×) | 0.42 (5.5×) |

The fused kernel works on Ampere and is 1.3–1.7× faster than the unfused
polynomial; bounds agree with eigh to ≈0.01–0.03 (200 fixed iterations).

**Bug found:** two L4 configurations (`poly-single-tf32` n = 28 and
`poly-fused` n = 52, both B = 1024) died in certification with
`LinAlgError: Eigenvalues did not converge`: a diverged (non-finite) iterate
reached the host, and one bad instance failed the whole configuration.

**Fixes (this commit):**
1. *Robust certification.* A non-finite dual gives bound = +inf and `ok = False`
   (valid, never settles anything); if LAPACK fails on a finite matrix,
   λ_max falls back to the Gershgorin bound (valid, looser). In the solver, a
   slot with non-finite residuals is done at once; with a polynomial
   projection it is restarted from scratch by the eigh rescue. Sweep rows
   record `nonfinite` and `cert_failed`.
2. *Kaggle data recovered* (above), notebook fixed.
3. *Re-packing measurement:* sweep preset `tail` (modes `mask`,
   `compact-norepack`, `compact`, `auto`); rows record `repacks`.
4. *Early stop on the certified bound* (`cert_every`): active instances are
   certified on CPU threads, overlapped with the device. With a target
   (`solve(target=...)`), an instance stops once bound ≤ target: rigorous. The
   census now passes its settle threshold L + δ as the target (`--cert-every`,
   default 500), so settled instances no longer run to tolerance. A
   heuristic gap rule (`cert_gap`: bound − ⟨C, X⟩ ≤ gap with residual ≤
   `cert_max_r`) also exists, but ⟨C, X⟩ is not a lower bound and overshoots:
   on 64 I3322 instances (FP64) with gap 1e-2 and `cert_max_r` 1e-4, the true
   gap reached 3.4e-3 at 1+AB but 3.9e-2 at L2 (looser gates: up to 0.5). Its
   iteration savings are large (L2 max 22 450 → 3 950), but tightness is not
   guaranteed; bounds stay valid either way.
5. *Auto batch mode* (`slots="auto"`), from the table above.

CPU smoke test of the `tail` preset (laptop, exploratory: dirty tree, 1 repeat),
I3322 1+AB, B = 512, FP32, certified bounds/s:

| projection | mask | compact, no re-packing | compact + re-packing | auto |
|---|---|---|---|---|
| eigh | 7.3 | 27.3 | **45.7** | 45.6 |
| poly-single | 31.9 | 53.9 | **63.8** | 62.7 |

Re-packing adds 1.7× (eigh) and 1.2× (poly; its 9 evicted instances already
finish in a small rescue batch) on top of compaction; auto picks compaction
here. No non-finite instances, no certification failures. GPU numbers pending:
`modal run --detach bench_remote/modal_app.py::main --gpu T4,L4 --preset tail`
and again with `--extra "--cert-every 500 --cert-target-rel 1e-4" --label certstop`.

### 2026-12-06 · Same-hardware CPU baseline; eviction parity; interior-point tail rescue

**CPU baseline** (`bench/cpu_baseline.py`, Modal `::cpu`, commit `2e343d2`): MOSEK in
one single-threaded process per core (model built once, objective swapped) vs
BatchNPA on the same cores and instances, B = 1024 (MOSEK on the first 512), FP32,
tol 1e-5, 0 violations everywhere. Labels `cpu-baseline-modal-cpu8/16`.

| case | BatchNPA 8 / 16 cores | MOSEK 8 / 16 cores |
|---|---|---|
| CHSH L1 | 1079 / 725 | 1244 / 2637 |
| I3322 1+AB | 38.6 / 38.7 | 277 / 567 |
| CGLMP₃ 1+AB | 26.4 / 30.8 | 103 / 240 |
| I3322 L2 | 5.4 / 5.6 | 88 / 183 |

- MOSEK scales linearly with cores; BatchNPA did not scale at all.
- The old `bench.compare` MOSEK timings (single thread, CVXPY model rebuilt per
  instance: 15/s on I3322 1+AB) mostly measured CVXPY overhead; not a baseline.

**Why BatchNPA did not scale: the tail.** Fixed 500 iterations scale with cores
(65 → 297 bounds/s, 1 → 4 laptop cores), but iterations per instance are p50 500,
p90 1650, p99 3400, max 7250 (I3322 1+AB), and the last few instances run on a
nearly empty batch whatever the core count (~70 % of wall time). Larger batches
do not help (B = 8192 contains a 19 700-iteration instance); single-threaded XLA
devices are slower.

**Fixes.**
- *Eviction parity:* stall/iteration-cap eviction now applies to every projection,
  eigh included (`fallback_after`, default 10 000). For eigh the eigh rescue
  continues from the same state, so iterates are unchanged (tested); only the
  scheduling changes. Removes the Kaggle confound (poly evicted, eigh did not).
- *Interior-point tail rescue* (`ADMMSettings.rescue = "MOSEK" | "CLARABEL" | "SCS"`):
  evicted instances go at once to a pool of single-threaded worker processes and
  are solved while the batch continues. Their dual (Y = −S, S the PSD multiplier)
  goes through the same FP64 certificate: excess 1e-9 to 2e-7 over the optimum,
  far tighter than ADMM's ~1e-4.

Laptop (i7-1165G7, 4 cores), I3322 1+AB, B = 1024: solve 8.4 s → 7.1 s (evict
after 1000 → MOSEK, 210 instances) → 6.6 s (after 500, 467 instances); the ideal
with no tail (every instance 500 iterations) is 4.7 s. Against MOSEK on the same 4
cores: 1.04–1.14× (I3322 and CGLMP₃ 1+AB), median excess 2.6e-4 → 8e-5. The tail is
gone; what remains is ADMM's own CPU cost, so on CPU BatchNPA ≈ MOSEK (ceiling
≈ 1.3–1.5×). The speed case stays on the GPU.

### 2026-12-30 · Census: interior-point polish; walls vs no walls · `15fb2ff`

**Why.** In the 21 Dec 4096-instance census (3322, λ = 0.5, levels 1, 1+AB, 2, 6 CPU
devices) the FP64 ADMM polish took 932 s of 1258 s (no walls) and 777 s of 1108 s (walls),
and it settled only 55 of 234 (40 of 200) borderline instances: ADMM does not reach tol 1e-9.

**Change.** `--polish-solver {admm, MOSEK, CLARABEL, SCS}` (default MOSEK): the polish queue
goes straight to single-threaded interior-point workers (`StageRunner.run_ipm`, the
`process_pool` of the tail rescue); each dual Y = −S goes through the same FP64 certificate.
256-instance check: polish 17.6 s → 0.3 s, 8/11 settled instead of 3/11; MOSEK and
Clarabel agree to 8.5e-7 of the local range.

| Run (label) | Polish | Wall | Polish solve | Polish settled | L1+AB / L2 solves | Candidates |
|---|---|---|---|---|---|---|
| `census-3322-lam0.5-nowalls-4096` | ADMM FP64 | 1258 s | 932 s | 55/234 | 2870 / 417 | 6.88 % |
| `census-3322-lam0.5-walls-4096` | ADMM FP64 | 1108 s | 777 s | 40/200 | 2348 / 376 | 6.42 % |
| `census-3322-lam0.5-nowalls-ipm-4096` | MOSEK | **425 s** | 6.2 s | 115/234 | 2870 / 417 | **5.42 %** |
| `census-3322-lam0.5-walls-ipm-4096` | MOSEK | **319 s** | 4.4 s | 81/200 | 2348 / 376 | **5.42 %** |

- 3.0× (no walls) and 3.5× (walls) end to end. Walls now save 25 % of the wall time
  (12 % before); they settle 1356/4096 instances with zero SDPs and avoid 17 % of the
  L1+AB + L2 solves (3287 → 2724), mostly instances L1 would settle anyway.
- **The earlier candidate-violation fractions were inflated**: the ADMM polish left
  instances whose NPA bound equals L unsettled. With the interior-point polish both
  configurations give the same 5.42 %.
- Both IPM runs are marked dirty (the certificate was being edited during them; bounds
  change by ~1e-12, labels are unaffected). To be re-run on a clean commit for the paper.

### 2026-12-30 · PASC27 plan; Phase 0 reconnaissance · `fe86f17`

New plan in `docs/PLAN_PASC27.md` (branch `pasc27`): masked heterogeneous batching and the
I3322 moment-selection lattice, a two-sided certified census (atlas of 3322), certified
mixed precision; must-fix: a verified λ_max. Branch created from `FT-maths-edge-FHM`, not
from `FT-initial-research-FHM`, which lacks the walls code (logged in the plan).

Map of the code in `docs/recon_pasc27.md`. Findings:
- Rows are Collins–Gisin projectors; groups and the objective as in the plan's maths; the
  certificate formula agrees with the plan.
- **1+AB is a principal but not a leading submatrix of L2** (rows 0–6, 9–11, 14–16,
  19–21); the docstring of `generating_words` and open issue 14 said "leading". Corrected.
- The polynomial projection maps 0 to 0 exactly (odd composites); eigh can leak into a
  zero block, so masked runs must re-mask after the Z-step.
- No action of G on template words exists yet. The I3322 stabilizer in G has order 8;
  outcome flips act trivially on subsets that contain NPA1, so the lattice reduction is ≤ 8×.
- Masked certificate: the dual shift must be restricted to S×S, n → |S|; |y_k| ≤ 1 holds on
  S because `cls[XY,XY] == cls[Y,XY]` with NPA1 present.

### 2026-12-30 · Phase 1: verified λ_max and rigorous sums in the certificate · `b148ab8`

**Before.** λ_max(Y) + `EIG_SAFETY·n·eps·‖Y‖_F` (a LAPACK backward-error estimate, open
issue 4); the length-G sums of the bound were covered only implicitly.

**Now** (`certify/bounds.py`):
- With t = LAPACK λ_max + margin, a floating-point Cholesky of A = fl(tI − Y) that runs to
  completion gives RᵀR = A + ΔA, |ΔA| ≤ γ_{n+1}|Rᵀ||R| (Higham, *Accuracy and Stability*,
  Thm 10.3, any order of the inner products), so
  λ_max(Y) ≤ t + γ_{n+1}‖R‖_F² + eps·max|A_ii| (`_verified_lam_max_ub`). This is the argument
  behind Rump's `isspd` (BIT 46, 2006); the paper's text was not accessible, so the
  constants are derived from Higham directly. The Cholesky is a batched NumPy loop, so the
  theorem applies regardless of LAPACK's blocking. On failure the margin grows 16× (8
  tries), then Gershgorin.
- Sums (`_assemble`): r_g errors ≤ n² eps Σ|D| (|v_g| ≤ 1); dual value and Σ|r_k| errors
  ≤ γ_{G+1}(|offset| + Σ|v_g r_g| + Σ|r_k|); assembly γ_4; slack terms inflated by
  (1 + 1e-6); the result rounded up by two ulps.
- `shifted_dual()` returns the exact floating-point Y that is certified.

**Tests** (`tests/test_certificate_verified.py`): mpmath at 50 digits on random, PSD-boundary
(scales 1e-6 to 1e6) and real CHSH L1 / I3322 1+AB duals; the bound is ≥ the exact value
every time and within 1e-9 of it; CHSH bounds ≥ 2√2.

| Case | n | Bound change (median / max) | Certify time per instance (old → new, 1 thread) |
|---|---|---|---|
| CHSH 1 | 5 | 1.5e-13 / 1.5e-13 | 5.7 → 11.6 µs |
| I3322 1+AB | 16 | 7.0e-13 / 2.0e-12 | 38 → 79 µs |
| I3322 2 | 28 | 4.9e-13 / 5.1e-12 | 179 → 390 µs |

Certification runs on CPU threads overlapped with the solve, so the 2× matters only where
it is exposed (`cert_every` checks, the census tail).

### 2026-12-30 · Phase 2: masked heterogeneous batching · `e42091b`

`BatchedADMM(ms, st, masked=True).solve(C, off, mask=(B, n) bool)`: instance b solves the
relaxation in which only X_SS is PSD (S = its rows; the level-1 rows are required, checked).
- The mask rides in an extra row of each slot's objective array ((n+1)×n), so compaction,
  refill, tail repacking and the eigh rescue move it with its instance without new code
  paths. `masked=False` is the old solver bit for bit. The IPM rescue is refused for masked
  solvers (one CVXPY model per row set).
- Z = M∘Π(M∘V) + (1−M)∘V with M = m mᵀ: the exact projection onto {Z : Z_SS ⪰ 0}; the
  re-mask also removes eigh leakage. Residuals r, s are measured on the S×S block. The
  X-step is unchanged (global group averaging): Bell coefficients live on level-1 moments,
  which are always in S×S, so this is exactly the subset relaxation.
- Certificate (`certify_batch(..., mask=)`): Y set to 0 outside S×S, free-group shift
  spread over the group's S entries, trace multiplier |S|; λ_max⁺ of the masked n×n Y equals
  λ_max⁺(Y_SS). Proof in the `_certify_chunk` docstring.
- `builder.masks`: `level_mask`, `mask_from_words`, `check_masks`, `restrict` (stand-alone
  structure of a row subset, via the new `build_from_words`).

Tests (`tests/test_masked.py`, 5): `restrict(L2, 1+AB rows)` equals the 1+AB structure;
all-ones mask = unmasked (same iterations, X to 1e-12); 1+AB mask inside L2, in a batch
mixed with full-L2 instances, matches the 1+AB solver and the L2 solver within 2e-5;
masked certificates ≥ Clarabel on the restricted SDP; masks survive compaction and forced
eviction (poly → eigh rescue). Full suite: 90 passed.

### 2026-12-30 · Phase 3: validation against MOSEK · run `99b5aae8385b` (commit `eb1e82e`)

`python -m batchnpa.bench.pasc27_validate --tol 1e-8 --max-iter 30000 --cpu-devices 6
--devices all --log --label pasc27-validation-cpu`. 1600 instances: 1000 random row subsets
for I3322 and 200 for each of 3 random 3322 expressions (correlators + 0.5 × marginals),
stratified over k = 0..21, NPA1 always in. Reference: MOSEK (tol 1e-9) on the stand-alone
subset SDP. BatchNPA: one masked FP64 eigh batch on the L2 template, laptop CPU (6 devices).

| Metric | Value |
|---|---|
| certified U − β_MOSEK, median / max | 3.3e-7 / 2.3e-4 |
| \|primal − β_MOSEK\|, median / max | 6.2e-8 / 5.8e-5 |
| U ≥ β_MOSEK − 1e-9·max(1,\|β\|) (plan's rule) | 1577/1600 |
| U ≥ objective of MOSEK's point made exactly feasible (sound rule) | **1600/1600** (min margin 1.5e-8) |
| converged to tol 1e-8 within 30 000 iterations | 71.6 % (607 evicted to the eigh rescue) |
| throughput | batch 1.27 instances/s (1255 s); MOSEK 37 instances/s on 6 processes |

**Gate.** The median error passes (< 1e-6). The plan's tolerance rule fails on 23 instances
(22 of one expression with β ≈ 9.380), by ≤ 2e-8 (≤ 2.1e-9 relative). Diagnosis: MOSEK's
value overshoots, not the certificate. (i) For that expression β equals the local bound L
(computed exactly) at large k, our U is L + 5e-11 at every k, while MOSEK's values for
subsets with the same β scatter by 1e-8. (ii) In 5 of the 23, MOSEK's reported value
exceeds the rigorous upper bound obtained by certifying MOSEK's own dual. (iii) MOSEK's
primal point is infeasible by ~8e-10 (affine) and λ_min ≈ −1.5e-9; made exactly feasible
(group means, then mixing with Γ₀ under a Cholesky-proven λ_min bound) its objective is
below U for all 1600 instances. The script now reports both rules (`sound`, `gate_pass_sound`).

Speed: FP64 eigh at tol 1e-8 on a laptop CPU is ~30× slower than MOSEK on the same 6
cores for n = 28; this validates correctness, not speed (GPU and FP32 are the speed layer).
Outputs (git-ignored): `results/pasc27/validation/{validation.csv, summary.json,
error_vs_k.png}`.

### 2026-12-30 · Phase 4 premise does not hold (paused)

Flora et al., arXiv:2607.14755 v2 ("Moment Optimization in the Navascués-Pironio-Acín
Hierarchy"), already ran an exhaustive search over all 2^21 I3322 subsets ("ground-truth
optimal solutions at every budget k"); the optimum reaches NPA2 at k = 8. Their (4,4,2,2)
study (40 candidates, 171 inequalities) has no ground truth. They report NPA2 = 0.25102173
for I3322 (correlator form) against our L2 = 0.2509398: conventions to reconcile. Waiting for
a decision on the Phase 4 target (see `docs/PLAN_PASC27.md`).

### 2026-12-31 · Phase 5: in-place escalation is slower and settles less · `2cd5fa7` (runs on `c2a115b`)

`--escalate inplace`: the 1+AB stage runs as a mask on the 28-row L2 template; its
undecided instances flip to the full mask and keep their iterate (new X/Z entries from the
equality groups or Gamma0 = I, new U = 0; rho reset with the dual kept, or kept). Census
3322, mixed λ = 0.5, N = 4096, levels 1, 1+AB, 2, 8 CPU devices, MOSEK polish, no walls.

| Run (logged id) | Wall | L1+AB settled / ran | L2 ran (settled) | L1+AB iters | L2 iters | Polish ran | Candidates |
|---|---|---|---|---|---|---|---|
| staged (`c299e3413d8b`) | **314 s** | 2439 / 2878 | 439 (91) | 3.02 M | 1.27 M | 245 | **5.42 %** |
| inplace, rho reset (`f30191f80e75`) | 407 s | 1914 / 2878 | 964 (296) | 4.22 M | 2.17 M | 546 | 5.91 % |
| inplace, rho kept (`853415a73113`) | 744 s | 1914 / 2878 | 964 (290) | 4.22 M | 2.17 M | 551 | 5.93 % |

- **Labels are not identical**: 20 instances settled by the staged run stay undecided
  in place (none the other way). No wrong labels: every settled instance carries a
  rigorous certificate in both runs; the in-place run simply decides less.
- Cause: the masked 1+AB solve (FP32, poly-single projection) gives looser certified
  bounds than the native 16-row solve of the same relaxation: (masked − native)/range
  median 1.2e-5, p90 1.3e-4 (above delta_rel = 1e-4), and needs more iterations (median
  800 vs 550). 525 fewer instances settle at 1+AB, so L2 and polish run on 2.2× more.
- The warm start itself helps little: L2 iterations per instance 2253 (in place) vs 2891
  (staged, cold), but on 2.2× the instances. Keeping rho is worse than resetting (744 s).
- In the FP64 eigh unit test (8 instances) warm L2 needed 19,250 iterations vs 19,300 cold.
- **Decision: staged stays the default.** Open question (not pursued): why masked FP32
  duals are looser than native ones on the same relaxation (Phase 2 validated masked
  FP64 eigh duals only).
- The staged run is also the clean-commit rerun of the IPM-polish census without walls
  (5.42 % candidates as before; 314 s on 8 CPU devices vs 425 s on 6 in the dirty run).

### 2026-12-31 · Phase 4(i): certified I3322 lattice (timing benchmark) · `c8ca84d`

`batchnpa/bench/lattice.py`: the stabilizer of I3322 in the relabelling group has order 8
(input permutations × party swap × outcome flips, checked exactly on CG vectors; flips act
trivially on subsets because level 1 is always present). It permutes the 21 candidate
words faithfully, giving **271,632 orbits** of the 2^21 subsets (enumerated in 1.6 s).
Every representative is solved on its restricted structure (MOSEK, tol 1e-9, one thread,
6 processes) and certified with `certify_batch` on Y = −S. Symmetric images agree to
≤ 1e-8 (test).

- **All 271,632 bounds finite and certified**; certified bound − MOSEK value: median
  8.3e-9, max 2.3e-7.
- **Wall 10,654 s (2.96 h)**: 39 ms per certified orbit bound, 5.1 ms per subset of the
  full lattice; solver time 56,262 s (summed over processes), certification 499 s (0.9 %).
- Chunk 49 was recomputed: the machine was suspended for ~17 h during it (six in-flight
  solves each "took" 61,800 s), which polluted only its wall time.

Best certified bound per budget k (min over subsets of size k):

| k | orbits | subsets | best bound |
|---|---|---|---|
| 0 | 1 | 1 | 0.3750000 |
| 1 | 6 | 21 | 0.3750000 |
| 2 | 41 | 210 | 0.3711088 |
| 3 | 209 | 1330 | 0.3702302 |
| 4 | 860 | 5985 | 0.3523170 |
| 5 | 2771 | 20349 | 0.3321068 |
| 6 | 7196 | 54264 | 0.3162741 |
| 7 | 15180 | 116280 | 0.2948179 |
| 8 | 26344 | 203490 | 0.2514709 |
| 9 | 37866 | 293930 | 0.2514709 |
| 10 | 45342 | 352716 | 0.2514699 |
| 11 | 45342 | 352716 | 0.2513542 |
| 12 | 37866 | 293930 | 0.2509804 |
| 13 | 26344 | 203490 | 0.2509804 |
| 14 | 15180 | 116280 | 0.2509606 |
| 15 | 7196 | 54264 | 0.2509606 |
| 16 | 2771 | 20349 | 0.2509398 |
| 17 | 860 | 5985 | 0.2509397 |
| 18 | 209 | 1330 | 0.2509397 |
| 19 | 41 | 210 | 0.2509397 |
| 20 | 6 | 21 | 0.2509397 |
| 21 | 1 | 1 | 0.2509398 |

The optimum reaches the 1+AB value (0.2514709) at k = 8 and the L2 value (0.2509397) only
at k = 16. **This conflicts with Flora et al.**, whose Fig. 1 says the brute-force optimum
"reaches the NPA2 bound already at k=8"; their NPA2 value 0.25102173 lies between our
k = 11 (0.2513542) and k = 12 (0.2509804) optima, so with their stated value no subset of
ours matches either. Branch and bound at k = 3 (separate check) returned 0.3702302, equal
to the lattice optimum.

### 2026-12-31 · Flora et al. cross-check: their code run in isolation

Time-boxed (2 h) per the user. Their repository (commit 5258006) was cloned into an empty
folder and imported read-only; drivers in `scripts/flora_crosscheck/`.

**1. I3322 at NPA2, as published.** Their code has no I3322 operator, so eq. (18) was built
with their own `probability_word`/projector constructors (their CHSH builder uses the same
⟨A_xB_y⟩ = p(00|xy) reading; NPA1 = 0.375 confirms it).

| | Value |
|---|---|
| their code, NPA1, tol 1e-6 / 1e-9 | 0.3750001 / 0.3750000 |
| their code, NPA2, tol 1e-6 (their default) / 1e-9 | **0.2509425** / **0.2509397** |
| ours, L2 (MOSEK, Clarabel) | 0.2509397 |
| published by them | 0.25102173 |

Word list actually used: starting set I, B0–B2, A0–A2; adding set the 21 words
`B0 B1, B0 B2, B1 B0, B1 B2, B2 B0, B2 B1, A0 B0, …, A2 A1` — the same set as our L2 rows
7–27, and the reading of `_word_sort_key` from the previous entry was right. Their NPA2
label matrix (154 labels) induces exactly our moment partition. Expanded objective: exactly
eq. (18). Further hypotheses ruled out: all 2^11 sign patterns of eq. (18) (none gives
0.25102173; the published signs give the closest value), and NPA2 with any one or two
candidate words dropped (closest 0.2509804, −4.1e-5). **Unexplained** — their published
number is not produced by their own code on their stated inequality. Recorded as such in
the paper.

**2. (4,4,2,2), NPA1 and NPA2, their code vs ours.** The paper does not list the 171
inequalities; it cites Cruzeiro & Gisin (2019), whose coefficient file is a separate
supplement (not in the arXiv source). The three I3422 liftings, which are entries of that
list, are printed in the arXiv TeX, so those were used (Alice's 4th setting unused).

| Inequality | local bound (ours / paper) | NPA1 ours − theirs | NPA2 ours − theirs | NPA1, NPA2 |
|---|---|---|---|---|
| I3422^(1) | 2 / 2 | −1.5e-10 | +1.9e-9 | 2.5000000, 2.4142136 |
| I3422^(2) | 1 / 1 | −1.5e-9 | +3.1e-9 | 1.4843135, 1.3062648 |
| I3422^(3) | 2 / 2 | +1.9e-9 | +6.4e-11 | 2.5412415, 2.4364917 |

Same 49-word NPA2 basis (40 candidates), identical moment partition (505 labels), values
equal to solver tolerance (MOSEK, 1e-9). The branch-and-bound comparison is therefore safe
on the formulation side. Limitation: the 169 genuine four-setting inequalities are not
available to us (paywalled supplement), so the B&B test uses these three liftings.

### 2026-12-30 · I3322 level-2 value: ours 0.2509397 vs Flora et al. 0.25102173

Decision (user): Phase 3 passed on the sound rule; the headline is the two-sided atlas
(Phases 6–7) with masked batching as the enabling method. First, reconcile the I3322 NPA2
values. Findings:

| Check | Result |
|---|---|
| Our values, MOSEK tol 1e-10 | L1 0.3750000, 1+AB 0.2514709, **L2 0.2509397**, L3 0.2508756 |
| L2 with Clarabel tol 1e-10 | 0.2509397 (agrees to 2e-10) |
| Published (Pál & Vértesi 2010, arXiv:1006.3032, verbatim) | level 3: 0.25087556; level 4: 0.25087538 — our L3 agrees to 3e-8 |
| Flora et al. NPA1 (verbatim) | 0.37500001 — agrees with ours |
| Their eq. (18) objective built in our code | identical values at every level (it is our I3322 with A0↔A1, B0↔B1) |
| Their construction (code read: `bell/bell_logic.py`, `bell_sdp.py`) | projectors, idempotence, orthogonality, Alice–Bob commutation, real symmetric, w ~ w† identified: the same SDP as ours; 21 candidate words = ours |
| Their formulation (one variable per moment, M = reshape(A y)) with MOSEK at their default tol 1e-6 | 0.2509425 (tol 1e-8: 0.2509398) |
| Our L2 with MOSEK tol 1e-6 | 0.2509538 |
| L2 without the reversed AA/BB words (22 rows) | 0.2513864 |
| L2 without identifying ⟨w⟩ and ⟨w†⟩ | 0.2606297 |

**Conclusion.** Our L2 value is right: two solvers agree, L1 matches theirs, and L3 matches
the published level-3 value. Flora et al.'s 0.25102173 is 8.2e-5 above it. It is not
explained by the word set, the projector/commutation identities, the CG↔correlator mapping,
their formulation, or their default MOSEK tolerance (1e-6 gives at most 1.4e-5). No
published level-2 value was obtained verbatim (the NPA 2008 table came back only as a
model summary, 0.25091, unconfirmed). The remaining candidates are in their actual run
(a different word list than the one derived by reading `_word_sort_key`, a different
objective than eq. 18, or a misprint), which only running their code can settle.

---

## Open issues

1. ~~Stragglers~~: compaction and eigh fallback done (`8e1890a`); GPU confirmation pending.
2. ~~Certification cost~~: batched (`8e1890a`).
3. **The `gap` metric in `bench.run`** is measured against the ADMM primal,
   which can overshoot slightly and give a negative gap. Report bound − MOSEK
   instead.
4. ~~λ_max error term~~: verified by a Cholesky test (Higham Thm 10.3), sums made
   rigorous (`b148ab8`).
5. ~~No GPU numbers yet~~: Modal T4/L4 and Kaggle T4 `quick` done; V100/A100/H100 pending.
6. **Census prerequisites:** local bound by enumerating deterministic
   strategies (64 for 3322, 81 for CGLMP₃); running several levels on the
   same instances; compaction for random batches (stragglers).
7. **Literature review** to confirm that no batched NPA solver or census exists
   (user has done a first pass; Boghiu & Simonov to be cited).
8. **Screening pipeline for the census:** FP16 certified bound, then compare
   with the local bound, then refine only borderline instances in FP32.
   Measure how many instances are settled at each precision.
9. **Tensor-core shapes:** n = 5–41 is not a multiple of 8/16. Test padding to
   16 or 32 on GPU.
10. ~~Census FP64 polish stage~~ and 11. ~~λ family~~: done (`8e1890a`); λ sweep running.
12. **Projection crossover on tensor-core GPUs** (A100/H100, n = 41).
13. **Resolve L1AB vs L2 gaps** below the FP32 noise floor: FP64 tight re-solves of
    the candidate instances at both levels.
14. **Higher levels converge slowly** (n = 52–88 did not reach tol 1e-7 in
    50 000 iterations): consider Anderson acceleration or warm starts from the
    previous level (lower levels are principal submatrices; *not* leading ones for
    1+AB → 2, see `docs/recon_pasc27.md`).
15. **CUDA Graphs** (XLA command buffers) A/B test; **symmetry reduction**.
16. ~~Stagnation-based fallback~~ (`d1add46`); still ≈5 % evicted at L2, B = 4096.
17. **Fused polynomial-projection kernel** (Pallas/Triton): one kernel per
    matrix, intermediates on-chip; expected to lift the T4 numbers from ~20 %
    of bandwidth toward the compute roof.
18. ~~Tail re-packing~~ (`acd19ba`); GPU measurement pending (preset `tail`).
19. **A100/H100 stress runs** (TF32 and FP16 tensor cores).
20. **Certified early stop on GPU**: measure the census speed-up from
    `--cert-every` (target = L + δ) on a T4/L4 census run.
21. **A rigorous gap stop** needs a valid *lower* bound (a feasible quantum
    point, e.g. from a see-saw or a PSD-and-affine repair of X); the current
    `cert_gap` rule is a heuristic.
22. **Non-finite iterates** at TF32 / fused n = 52, B = 1024 on the L4: find the
    cause (scaling? FP32 accumulation?), now that they no longer crash the run.
