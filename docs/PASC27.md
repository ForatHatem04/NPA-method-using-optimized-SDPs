# PASC27 plan: status and results

Branch `shacker-combined`: Forat's `FT-maths-edge-FHM` plus all five `AS2812` branches
(`maths-edge-audit`, `feature-audit`, `shacker-recheck`, `shacker-hierarchy`, `shacker-fix`), and the
work below. Data: `results/pasc27/`. All runs: one Apple M4 laptop, 31 December 2026.

| Phase | State | Result |
|---|---|---|
| 1 Verified λ_max | done | Rump's Cholesky test and Higham sums; tighter than the old unproven rule, +0.5 to 4.5 µs per instance |
| 2 Masked batching | done | `solve(mask=...)`, `builder/masks.py`; a mask reproduces the standalone solver's iterates |
| 3 Validation | gate passed | 1,200 masked instances, 100 % valid, median error 4.4e-08 (interior point), 2.6e-7 (ADMM) |
| 4 I3322 lattice | done | all 2,097,152 subsets certified in 35 s; best subset for every k |
| 5 Escalation | done, small gain | warm start from the 1+AB state saves 21 to 24 % of the ADMM iterations; switching masks in place is slower |
| 6 Two-sided reuse | done | proven strategies in dimension 2 to 4, 108 fixed walls, warm-started transfer LP |
| 7 Atlas | done | 3 x 1,000,000 random inequalities, quantum value certified for 99.992 to 99.9998 % in 77, 32 and 29 s |
| 8 Mixed precision | done, small gain | FP32 then FP64 on the M4: +2 % at n = 7, +13 % at 16, +7 % at 28, +20 % at 52, nothing at 88; on a T4 +28 %, +26 %, +17 % at n = 7, 16, 28 and slower at 52 |
| 9 Regime map | done | n = 7 to 88 against MOSEK and Clarabel on the M4, and on a T4 GPU |

## The solver

Not in the plan, and the largest gain: a batched interior-point method. Certified bounds per second,
all cores of an Apple M4, certificate included:

| n | native | MOSEK | NumPy | Clarabel | ADMM (FP32, 1e-5) | native / MOSEK |
|---|---|---|---|---|---|---|
| 7 | 73,108 | 19,189 | 22,610 | 19,740 | 7,452 | 3.8 |
| 16 | 24,338 | 6,932 | 5,020 | 2,068 | 600 | 3.5 |
| 28 | 4,452 | 1,997 | 653 | 191 | 113 | 2.2 |
| 52 | 591 | 283 | 28.3 | 9.7 | 19.8 | 2.1 |
| 88 | 77.2 | 66.3 | 3.5 | 0.4 | 5.9 | 1.2 |

MOSEK runs in the dual form (one equation per free moment), with its model built once per process. In the moment form,
the obvious first choice, it is 1.1 to 33 times slower. Quote the dual form: anything else flatters us. At n = 88 the two
are nearly level. Median excess is about 1e-9 for both; the 99th percentile is 2 to 15 times lower for ours.

On a Tesla T4 (Colab, 31 December 2026; JAX version, certificate on the 2-core host included):

| n | interior point | first version, same day | ADMM (FP32, 1e-5) | M4 native / T4 |
|---|---|---|---|---|
| 7 | 13,634 | 7,644 | 6,571 | 5.4 |
| 16 | 3,839 | 1,612 | 1,414 | 6.3 |
| 28 | 701 | 345 | 149 | 6.4 |
| 52 | 47.5 | 36.4 | 17.7 | 12.4 |

A T4 runs FP64 at 1/32 of its FP32 rate, and an interior-point method needs FP64 for its last steps. On an A100 or H100 the
ratio is 1/2, so do not generalise from the T4: that measurement is still open and is the one a PASC reviewer will ask for.

Three ideas carry it:

- **One start for the whole batch.** The instances share a feasible set, so they share its analytic center
  X_c. There <F_k, X_c⁻¹> = 0, which makes X_c and t X_c⁻¹ − C strictly feasible for the primal and dual of every
  objective. Each iterate is a two-sided bound, and an instance stops as soon as its target is proven.
- **Sparse Schur matrix.** n⁴ operations instead of m²n², and only 0.6 to 0.7 of those: M is symmetric, so later groups
  need only a trailing block of each product, and the row order is chosen to make those blocks small.
- **One instance per thread,** without the matrix unit that the cores of an M4 cluster share. That unit made the
  NumPy version 2 to 4 times slower per solve when all cores were busy.

The kernel is never trusted: every bound is proven afterwards in FP64 (`certify/`).

## Findings to act on

1. **The saturation claim of arXiv:2607.14755 does not hold.** Their best 8-subset reaches the 1+AB value
   0.2514709, not level 2 (0.2509397). Level 2 needs k = 16. Their quoted level-2 value 0.25102173 is
   8e-5 too high. Proven for every subset with verified floating-point bounds, and for the decisive
   subsets in exact rational arithmetic (`tests/test_lattice.py`). Their 5 % and 1 % thresholds
   (k = 8) are confirmed.
2. **The interior-point method should be the headline.** On the same 4,096 inequalities and the same machine it
   takes 0.60 s where the ADMM census takes 82 s, and it certifies quantum values, not only upper bounds.
   On a free T4 GPU it beats our ADMM 2 to 5 times, but the laptop CPU is 5 to 12 times faster than that T4 (table below).
3. **Certificate reuse saves SDPs but not time at this size.** Walls settle 64 to 96 % of the instances,
   but an SDP is now far cheaper than the wall LP. Use it for larger levels.
4. **The ADMM census discarded some of its own proofs** (fixed). On 4,096 instances at λ = 0.5 it left 51
   instances undecided although a certificate had already settled them. Fractions published from it are
   slightly too high: 5.4 % instead of 6.4 to 6.9 % there.
5. **Level 2 can suggest an advantage that does not exist.** In 43 of 100,000 instances at λ = 0.25 the level-2 value exceeds
   the local bound, and level 3 proves that no quantum value does. After level 3, 88 of 3,000,000
   instances stay open, I3322-like. They are candidates for a closer look (`atlas/open_cases.json`).
6. **The violation fraction at λ = 1 is 0.99 %, not 2.5 %.** The published figure comes from the first 512
   seeds, an unlucky sample; the other five rows agree with the certified truth.

## Notes on the plan's assumptions

- *Diagonal.* The plan assumes ±1 observables with a unit diagonal. This code uses projectors, so
  Γ_ii ≤ 1. The certificate is the same (tr Γ_SS ≤ |S|); the proof that |y_k| ≤ 1 holds for the
  relaxation itself is in `certify/bounds.py`.
- *Observables and projectors.* Because the level-1 rows are always present, adding A_xA_x' or
  P_xP_x' gives the same row space, so subsets correspond word by word (`lattice/symmetry.py`). The
  inequality printed in arXiv:2607.14755 is ours after swapping inputs 0 and 1 of both parties
  (tested).
- *X-step under masks.* The plan averages each group over the whole template. That is available
  (`mask_average="all"`), but the default averages over S x S only: same optimum, and the iterates are
  those of the standalone problem.
- *In-place escalation.* Running 1+AB as a mask of the 28-row template makes that stage about
  1.6x slower than its own shape, and it is where 99 % of the instances finish. `lift_state` keeps separate shapes and
  carries the state over.
- *Pruning.* Not needed. Monotonicity would still leave 174,846 of 271,632 orbits to solve.

## Reproduce

```bash
pip install -e ".[jax,reference,test,figures]"
pytest -n auto
python -m batchnpa.lattice.run                        # 35 s
python -m batchnpa.lattice.analyze results/pasc27/lattice
python -m batchnpa.bench.validate_masks --solver native --tol 1e-9
python -m batchnpa.bench.atlas --family mixed --lam 0.25 --n 1000000 --chunk 16384 --no-walls
python -m batchnpa.bench.solvers --solvers native,mosek,mosek-moment,ipm,admm,clarabel --label cpu_m4   # MOSEK needs a licence
python -m batchnpa.bench.precision
python -m batchnpa.bench.mosek_check --cases 1:400,1+AB:400,2:200,1+AB+AAB+ABB:20      # values; --server works without a licence
python -m batchnpa.bench.figures
# on a GPU machine (or notebooks/ipm_gpu.ipynb):
python -m batchnpa.bench.solvers --solvers ipm-jax,admm --label <gpu>
```
