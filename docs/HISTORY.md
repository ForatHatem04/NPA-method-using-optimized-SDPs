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
| m4 | Apple M4 | 4 performance + 6 efficiency cores | none used | 16 GB RAM, macOS; NumPy with Accelerate |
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
commit `73e4187` reproduces the convergence and excess columns; its logged ADMM
times are 3.9 / 31.6 / 4.1 / 20.1 s, and the figures in the ADMM column below
(3.7 / 42 / 3.9 / 22 s) come from an earlier unlogged run, so laptop timing noise
is up to ~25 %. The paper table uses the logged run.)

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

---

### 2026-12-07 · Paper pass: safety table, fused kernel, cross-device, same-hardware baseline

Edits to `docs/paper/batchnpa_results.tex` only (no code change):
- New §5.3 *Safety of raw solver outputs* (Table 4, label `safety-laptop`):
  fraction of 256 instances per case whose raw value is below the MOSEK truth
  (tol 1e-9): SCS 16.8 / 21.9 / 18.0 / 23.0 %, SCS@1e-6 5.1 / 8.6 / 6.3 / 9.0 %,
  BatchNPA FP32 38.3 / 48.0 / 44.5 / 43.4 %, MOSEK 0, CLARABEL 0 / 0 / 0 / 0.4 %.
  No certified bound is below the truth in any case; worst certified shortfall
  6.0e-9 (CHSH); raw BatchNPA shortfalls up to 5.1e-4.
- New §5.8 *Same-hardware baseline against MOSEK* (Table 13) from
  `cpu-baseline-modal-cpu8/16` and `cpu-pinned-modal-cpu8/16`, plus the laptop
  eviction/rescue numbers above.
- New §5.9 *Cross-device: T4, L4 and A100* (Table 14, B = 4096, compaction):
  FP32 eigh 12874/15354 (CHSH), 457/2118 (I3322 1+AB), 157/895 (CGLMP₃ 1+AB),
  54/303 (I3322 L2) for T4/L4; FP64 eigh on A100 15301/1460/703/293, i.e. 2.7–15×
  the L4 FP64 and equal to the L4's FP32 at n = 28.
- `\paragraph{Fused kernel}` + Table 11 (label `fusedcheck-l4-stress`): fused
  0.46–1.46 ms/iter against 0.79–3.02 (`eigh`) and 0.57–3.30 (poly), 1.3–1.7× the
  unfused filter, 2.6–4.6× `eigh`.
- Rewrote Limitations and Next steps to match what now exists (fused path,
  compaction, rescue, census polish, λ family).
- `refs.bib`: `jansson2008` had a `%` comment after the entry-type comma, which
  plain BibTeX reads as a field name — the entry was silently dropped. Moved to a
  line comment. Added `rump2006`.
- Build: `tectonic -X compile docs/paper/batchnpa_results.tex` (12 pages, no
  overfull boxes, no undefined references).

### 2026-12-31 · Branch `shacker-combined`: proven intervals, interior point, lattice, atlas

**Merged** `FT-maths-edge-FHM` (eaf5ff5) with `maths-edge-audit`, `feature-audit`, `shacker-recheck`,
`shacker-hierarchy` and `shacker-fix`. The merge showed that the length-sorted word order had
broken the nesting 1+AB in 2 (the docstring promised leading principal blocks). Two-party words now
come first within a length, so named levels are leading blocks again and the stored exact
certificates apply unchanged (with the other order they verify to 29.2 instead of 0.2509).

**Built** (details and findings in [PASC27.md](PASC27.md))
- `certify/verified.py`, `certify/inner.py`: verified lambda_max, proven lower bounds.
- `solvers/ipm.py`, `solvers/ipm_jax.py`: batched interior point from a common strictly feasible start.
- `builder/masks.py`, `solve(mask=...)`, `lift_state`: relaxations of different size in one batch.
- `lattice/`: symmetry reduction, all 2^21 I3322 subsets, exact rational checks.
- `screen/seesaw.py`, `screen.geometry.static_walls`, `screen.library.settle`.
- `bench/`: `atlas`, `solvers`, `validate_masks`, `escalate`, `open_cases`, `figures`.

**Fixed**
- *Early stop lost its own proof.* An instance stopped because a certified bound met its target, but the
  bound reported came from a state up to two chunks later. In a test batch 16 of 59 stopped instances
  ended above their target. The best certificate seen is now kept (`BatchedADMM._cert_best`).
- *Interior point lost centrality* on about 2 % of the I3322 row sets with a fixed 0.98 step (worst interval
  3e-3); SDPT3's adaptive rule fixes it (2e-8).
- *Gamma0 was singular at level 3*: qubit strategies satisfy polynomial identities. Strategies of
  dimension 3 are used when qubits do not suffice.
- SCS 3.4 stalls at 1e-7 on I3322 level 2; `hierarchy.solve_family` falls back to Clarabel, and the exact
  bound decides whether the proposal is good enough.

**Same machine, same 4096 instances** (lambda = 0.5, delta = 1e-4, Apple M4, 8 cores): ADMM census 92.8 s
before and 82.3 s after the early-stop fix, 273 and 222 undecided; the atlas pipeline 3.1 s with quantum
values certified. True count: 219 with an advantage, 3874 without, 3 open. So 51 of the 273 were wrong.

### 2026-12-31 (later) · Native kernels, shared primal-dual start, one million instances

- `native/ipm.c` (+ `ipm_kernel.h`, templated on precision) and `native/seesaw.c`, compiled on first use, with a
  NumPy/JAX fallback. `solvers/ipm_native.py` computes the analytic center once per template.
- Why native: with all cores busy each NumPy solve took 1.4 instead of 0.6 ms (1+AB), 10.3 instead of 3.8 ms
  (level 2) and 224 instead of 54 ms (n = 52), because Accelerate's matrix products share one unit per core cluster.
- Subset lattice 35 s (174 s before, 485 s with Clarabel); 4,096 census instances 0.60 s (3.1 s before, 82 s with ADMM);
  1,000,000 instances 77, 32 and 29 s.
- JAX version: same start, Schur matrix without scatter operations, Lanczos step lengths. A truncated Lanczos run
  missed the smallest eigenvalue on about 1 % of the instances; it now runs all n steps for n <= 32 and
  backtracks when an iterate leaves the cone. 5 times faster than before at level 2 on a CPU; not timed on a GPU.
- MOSEK adapter in `bench/solvers.py` had never run and read the dual with the wrong sign (valid but useless
  bounds, 45.9 for I3322). Fixed and checked on MOSEK's public server: 62 instances agree.
- The atlas label check compared level-3 results with level 2; 43 "wrong labels" were instances where level 2
  itself is misleading. The check now separates the two.

### 2026-12-31 (evening) · MOSEK with a licence, first GPU timing, faster kernels

- **MOSEK, timed fairly.** First run, moment form: ours 5 to 29 times faster. That was a weak baseline. In the dual form, with
  one equation per free moment and the model reused, MOSEK is 1.1 to 33 times faster than in the moment form, and at n = 88 it
  was level with our kernel (58.8 against 55.4 bounds/s). `bench/solvers.py` now uses the dual form (`mosek`) and keeps the other as `mosek-moment`.
- **Native kernel** 1.2 times faster at n = 16 and 28, 1.4 at 52, 1.4 to 1.5 at 88: only the trailing block of X^-1 F_l Z that later groups read is
  computed (row order chosen for it, `row_order`), the inner loops keep their sums in registers, and the solves read the factor where
  LAPACK leaves it. Now 3.8, 3.5, 2.2, 2.1 and 1.2 times MOSEK. Tried and dropped: sorting groups by size, a smallest-size-first row order.
- Checked: all 271,632 lattice intervals agree between the old and the new kernel (32.4 s against 34.9 s); the three
  atlas runs of 1,000,000 settle the same fractions and are 6 to 10 % faster. The stored files are the earlier runs.
- **MOSEK values**: 1,020 instances at tolerance 1e-9, none below our proven lower bounds, largest excess 1.4e-8.
- **T4** (`regime/gpu_tesla_t4.json`, `precision/gpu_tesla_t4.json`): 13,634, 3,839, 701 and 47.5 certified bounds/s at n = 7, 16, 28, 52; the first
  version gave 7,644, 1,612, 345 and 36.4 (commit 2ee4676). What helped: step lengths from an FP32 eigenvalue (46 ms against 4 ms per batch of
  4,096 at n = 16), groups padded in size classes, the last quarter of a batch regrouped, FP32 start for n <= 32. The T4 stays 5 to 12 times slower than the M4 kernel.
- A bug found on the way: after the FP32 phase the dual residual can be 1e-3, and the stop test at a target counted it once although the
  certificate may lose it in every direction. 2 of 300 instances stopped without a proof (the certificate rejected them). The test now counts it fully.

### 2026-12-31 (night) · Round 2: no open instance, exact proofs, 1.4 to 2.3 times the first kernel

Started from an external review of `03ade91`; every claim was reproduced before use, and the ones that did not survive are in the last table.

- **Atlas**: 25.7, 6.4 and 1.8 s per million (70.3, 29.0 and 25.8 s for the first version in the same session), 0 open instead of 83, 3 and 2.
  Closed-form duals, `n = 52` before larger strategies, chain strategies, `3+AABB` as the last level. Random starts now follow the seed of the instance; before, they
  depended on its position in the batch, so another chunk size gave other strategies. `--schedule round1` keeps the old order of stages.
- **Kernel**, certified bounds/s against the first version, three paired rounds: 2.3, 1.5, 1.4, 1.6 and 2.0 times at n = 7, 16, 28, 52 and 88.
  Against MOSEK 7.6, 4.7, 2.9, 3.1 and 2.5. At n = 88 a pilot also gave MOSEK 2 and 10 threads per task; one was fastest.
- **Why n = 88 scaled badly**: LAPACK runs on matrix units that the threads share. Ten threads factor 3,030 FP64 matrices of order 867 per second, one thread 1,533. In FP32 it is
  10,753, so an FP32 phase up to a gap of 0.1 pays with all cores busy.
- **Fixed**: the rounding constant of `strategy_points` counted too few additions for local dimension above about 10 (never used there before; it holds for every dimension now);
  `open_cases` reported the best bound so far as "level2"; "1+AB exact" in the first atlas files means "not separated from level 2", now `compare` says equal,
  apart or undecided; certificates refuse row sets that lack the identity or a parent word.
- **Checked on the new kernel**: 271,632 lattice intervals (30 s, 0 contradictions with the stored ones), 3,000,000 atlas intervals (0), 1,200 masked instances (100 % valid),
  1,040 instances against MOSEK at tolerance 1e-9 (0 below our lower bounds).
- Not done: the third-order start in the JAX version and a new T4 run; a server CPU; A100 and H100.

**Tried and dropped** (measured, all on the M4):

| Idea | Result |
|---|---|
| Quadratic start from a stored bank of 135 matrices | works, but order 3 computed with H⁻¹ saves more and needs no bank |
| Orders 4 and 6 of the same series | worse than order 3 at n = 16 to 52 |
| FP32 to a smaller gap when a target is given | more iterations at every size, and 17 to 33 stops of 12,540 that the certificate rejects at n = 16 |
| Spreading the FP32 dual residual over each group before FP64 | 14.5 instead of 9.9 iterations at n = 88: the correction is larger than the smallest eigenvalue of Z |
| Nesterov-Todd in FP64 at n = 16 | 7 % slower than HKM: the eigendecomposition costs more than the half matrix saves |
| Certificate without an eigenvalue, in NumPy | no gain at n = 16, slower at 28; the native certificate replaced it |
| Chain strategies with a diagonal state only | close 15 of 184 hard rows where the moving basis closes 69 |

### 2027-01-01 · Round 3: when qubits are not enough, an exact efficiency limit, predicted duals

Started from an external work order; its claims were reproduced with an independent checker before use. The 3/7 theorem, the exact sums of squares on a face and the symmetry step of the predictor are not in it.

- **Theorem** (`proofs/verify_threshold.py`): I3322 with one detector of efficiency eta is violated by two-qubit states if and only if eta > 3/7.
- **Census**: 358 of 3,000,000 need more than qubits at a tolerance of 1e-4 of the range, 94 of them with a qubit value that is exactly classical, 0 open. Two more samples of a million at 0.25 marginals: 302 and
  293. The first had 2 open cases in its first run and was then used to extend the strategy search, so it is no blind test; the second was run once with the frozen method and has 1 open.
- **Atlas**: 18.5, 4.0 and 1.2 s instead of 26.7, 6.2 and 1.7 s, paired, median ratios 1.44, 1.55 and 1.38. `--schedule round2` is the old order, `--against round2` runs both.
- **Cones**: strict inclusions between levels, in integers.

**Problems met, and what they changed**

| Problem | Effect |
|---|---|
| The qubit search stopped at a target slightly below the decision threshold | some YES cases looked open; the target is now above it |
| The integer certificate at 3/7 is singular on every optimal strategy | plain rounding can never work; facial reduction with a rational kernel does |
| Output names were built with `with_suffix`, which cuts "mixed0.25" at the dot | three runs overwrote one file; fixed and rerun, with a test |

**Tried and dropped**

| Idea | Result |
|---|---|
| Alternating projections to repair predictions that are not positive definite | +4 to 8 % hits after 12 steps with an eigendecomposition each; a second model is cheaper |
| 24 clusters instead of 8 | 2 to 4 points more hits for 3 times the file |
| Random see-saw in dimension 3 to settle the last open case | slow and no better than the chain |
| Looser solver tolerance for the remaining 1+AB programs | at most 7 % |

### 2027-01-01 · Review of the combined branch by Forat

- **Walls at level 1.** `Library.empty` added the no-signalling rows by default. They need the rows A_x B_y, so with `census --levels 1 --walls` or `replay --level 1` the screen could return bounds below
  the level-1 value: 147 of 401 test objectives, 33 of them settled wrongly. They were still bounds on the quantum value, which obeys no-signalling. The library now takes the level; without one it uses only
  the Tsirelson rows. No stored result used that configuration: the atlas starts at 1+AB and the logged census with walls goes to level 2.
- **NumPy 1.** `popcount` used `np.bitwise_count` (NumPy 2); it now counts with `np.unpackbits`.

### 2027-01-01 · Round 4: exact detector limits for two qubits

Started from an external work order with a proof for I_NN22 and two more inequalities. Every step was checked by hand, in floating point and with new exact programs before use.

- **Trees** (`proofs/verify_trees.py`): one function of a 2x2 charge matrix replaces the separate arguments for lists of 2, 3, 4 and at least 5 columns, and proves the limit 3/7 for every binary tree instead of two shapes. The earlier argument for I_NN22 stays as a test.
- **Triangle** (`proofs/verify_triangle.py`): the work order's proof, with sign certificates of our own.
- **Every inequality** (`proofs/verify_floor.py`): the sphere model at 3/7 for r <= 1 - 1/sqrt(2) (the work order had 1/4), and the limit 2/5 for weak entanglement, which is not in the work order.
- **Fixed settings**: the three efficiencies of the work order were reproduced to 12 digits from the rays alone, with the same numbers of deterministic points.

**Problems met, and what they changed**

| Problem | Effect |
|---|---|
| Columns that run to 1e8 gave "values" up to 4.3 in doubles | the searches bound the columns; exact checks use integers |
| Two stop rules of the numerical test fired | both were rounding, confirmed with 60 digits |
| The search at fixed t missed the known 4x4 strategy | it now starts from solutions of the limit t -> 0 and finds it |

**Not done from the work order**

| Item | Reason |
|---|---|
| A generator for multipliers of the I_NN22 proof | the tree theorem needs none |
| New speed comparisons | no solver was changed |

---

## Open issues

1. ~~Stragglers~~: compaction and eigh fallback done (`8e1890a`); GPU confirmation pending.
2. ~~Certification cost~~: batched (`8e1890a`).
3. **The `gap` metric in `bench.run`** is measured against the ADMM primal,
   which can overshoot slightly and give a negative gap. Report bound − MOSEK
   instead.
4. ~~λ_max error term~~: proven by default (`certify/verified.py`, 2026-12-31).
5. ~~No GPU numbers yet~~: T4, L4 and A100 (FP64) done; V100, H100 and A100
   FP32/TF32 pending.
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
    previous level (lower levels are leading principal submatrices).
15. **CUDA Graphs** (XLA command buffers) A/B test; **symmetry reduction**.
16. ~~Stagnation-based fallback~~ (`d1add46`); still ≈5 % evicted at L2, B = 4096.
17. ~~Fused polynomial-projection kernel~~ (`poly-fused`, `screen16-fused`):
    1.3–1.7× the unfused filter and 2.6–4.6× `eigh` on the L4 at n = 28–52. Open:
    a 128 tile (n = 137 pads past the 64 limit and silently falls back), and the
    non-finite iterates at n = 52, B = 1024 (issue 22).
18. ~~Tail re-packing~~ (`acd19ba`); GPU measurement pending (preset `tail`).
19. **A100/H100 stress runs** (TF32 and FP16 tensor cores).
20. **Certified early stop on GPU**: measure the census speed-up from
    `--cert-every` (target = L + δ) on a T4/L4 census run.
21. **A rigorous gap stop** needs a valid *lower* bound (a feasible quantum
    point, e.g. from a see-saw or a PSD-and-affine repair of X); the current
    `cert_gap` rule is a heuristic.
22. **Non-finite iterates** at TF32 / fused n = 52, B = 1024 on the L4: find the
    cause (scaling? FP32 accumulation?), now that they no longer crash the run.
