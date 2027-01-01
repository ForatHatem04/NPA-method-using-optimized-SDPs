# PASC27 plan: status and results

Branch `shacker-combined`: Forat's `FT-maths-edge-FHM` plus all five `AS2812` branches
(`maths-edge-audit`, `feature-audit`, `shacker-recheck`, `shacker-hierarchy`, `shacker-fix`), and the
work below. Data: `results/pasc27/`. All runs: one Apple M4 laptop, 31 December 2026.

**Round 4** (branch `shacker-round4`, data in `results/pasc27/round4/`): exact detector limits for two qubits. All proofs are in [detector_limits.md](detector_limits.md).

1. **Every tree inequality has the limit 3/7.** A rooted binary tree with N leaves gives a Bell inequality with N settings per side; I3322, all I_NN22 and I4422^3 are special cases. Two qubits violate it if and only if eta > 3/7
   (`proofs/verify_trees.py`, 0.2 s). Round 3 had this for I3322 only.
2. **The same limit for I4322^2**, which is not a tree (`proofs/verify_triangle.py`).
3. **Two bounds for every Bell inequality**, by explicit local models (`proofs/verify_floor.py`): none is violated at 3/7 if Alice's reduced Bloch vector is shorter than 1 - 1/sqrt(2), and none at 2/5 in the weak-entanglement
   limit in which the trees reach 3/7.
4. **Fixed measurements with both sides exact** at t = 1/10: 0.44497 (3x3), 0.43561 (4x3), 0.43371 (4x4) (`proofs/verify_fixed_settings.py`).
5. **Open:** 3/7 for every two-qubit state and every inequality. 13,617 searches over all inequalities found nothing better (`bench/detector.py`).

The solvers, the atlas and the census are unchanged, so there are no new speed figures.

**Round 3** (branch `shacker-round3`, data in `results/pasc27/round3/`) adds the question of dimension and a faster atlas.

1. **A theorem.** With one perfect detector and one of efficiency eta, two-qubit states violate I3322 if and only if eta > 3/7. Above: an explicit family of strategies. Below: 13 exact sums of squares
   (`bench/threshold.py`, `proofs/verify_threshold.py`). Earlier work that we found has numerical evidence near 0.43 and no exact value.
2. **A census of qubit insufficiency.** "More than qubits" means a gap above 1e-4 of the range; every line has integer certificates (`bench/dimension.py`). For the others in each million the atlas itself is the proof:
   the interval is narrow and its lower end is a strategy of dimension at most two.

| sample (1,000,000 each) | more than qubits | qubits suffice, after a search | open | qubits exactly classical | dimension 3 suffices |
|---|---|---|---|---|---|
| correlators + 0.25 marginals | 323 | 32 | 0 | 77 | 206 |
| correlators + marginals | 29 | 6 | 0 | 14 | 25 |
| full table | 6 | 3 | 0 | 3 | 4 |
| 0.25, seeds from 20,000,000 | 302 | 42 | 0 | 69 | 178 |
| 0.25, seeds from 30,000,000, method frozen before | 293 | 23 | 1 | 67 | 170 |

3. **Small inequalities that qubits cannot violate at all**, exactly, in an open set around them: coefficients up to 5 (`proofs/qubit_examples.json.gz`), and I3322 at eta = 3/7 with coefficients 3 and 7.
4. **Predicted duals** (`screen/dual_predict.py`): 18.5, 4.0 and 1.2 s per million instead of 26.7, 6.2 and 1.7 s in three paired rounds, 1.44, 1.55 and 1.38 times faster; 474,112, 141,570 and 32,849 instances need no program any more.
   No decision, strategy dimension or advantage label changes. On a fresh million (seeds from 40,000,000): 1.41 times, 0 open.
5. **Level 1+AB is not the whole story**: strict inclusions between the cones of levels 1, 1+AB, 2 and 3, each on an open set (`proofs/verify_cones.py`).

A "larger strategy won the search" in the atlas is not a statement about dimension: in 41 of 399 such cases qubits do suffice.

**Round 2** (branch `shacker-round2`, data in `results/pasc27/round2/`); the first tables below it are kept
because the later text refers to them.

| | first version | round 2 |
|---|---|---|
| 1,000,000 values, correlators + 0.25 marginals | 70.3 s, 83 open | 25.7 s, 0 open |
| 1,000,000 values, correlators + marginals | 29.0 s, 3 open | 6.4 s, 0 open |
| 1,000,000 values, full table | 25.8 s, 2 open | 1.8 s, 0 open |
| certified bounds/s, n = 7, 16, 28, 52, 88 | 71,681 / 23,018 / 4,077 / 556 / 83 | 161,746 / 34,129 / 5,476 / 912 / 160 |
| MOSEK, same rounds | | 21,245 / 7,252 / 1,828 / 291 / 64 |
| ratio to MOSEK, 10 threads / 1 thread | | 7.6, 4.7, 2.9, 3.1, 2.5 / 7.7, 6.1, 3.0, 3.4, 2.5 |

Medians of three (old atlas: four) alternating runs in one session. One clock for all: from coefficients in memory to certified bounds in memory
(`bench/duel.py`). The first version ran from its own checkout. All 3,000,000 old and new intervals intersect.

What changed:

1. **No SDP where none is needed** (`screen/flow.py`). If no no-signalling box beats the local bound, the dual is a combination of 33 projectors, found by a
   3 x 3 transport problem and proven by one linear identity: 23, 77 and 93 % of the three families, 0.014 us each.
2. **Third-order start.** The central path near the shared analytic center needs one matrix, the same for all instances. Its cubic expansion is exactly
   feasible and saves 1.1 (n = 16) to 2.6 (n = 52) iterations for a fifth of one.
3. **Nesterov-Todd direction** at n >= 28: half the Schur matrix and one to two iterations less. FP32 now pays at n = 88 too.
4. **Strategies of dimension 8 to 40** from the I3322 chain (`screen/chain.py`). They close what random starts in dimension 3 and 4 leave open. The 88 old cases have integer
   certificates (`proofs/`), checked by a program that does not use this package.
5. **The I3322 row theorem** (`lattice/deletion.py`): a subset reaches level 2 within 1e-7 if and only if it contains 16 given words. 24 programs, checked in integer
   arithmetic. Such a set is rare: 33 of 1,314 random objectives have one, and I3322 has none at level 3.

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

## The solver (first version)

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
   the local bound, and level 3 proves that no quantum value does. The first runs left 88 of 3,000,000
   instances open, I3322-like. All 88 are now settled (`round2/open_cases.json`, `proofs/atlas_tail.npz`).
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
python -m batchnpa.bench.atlas --family mixed --lam 0.25 --n 1000000 --chunk 16384 --no-walls --out results/pasc27/round2/atlas
python -m batchnpa.bench.solvers --solvers native,mosek,mosek-moment,ipm,admm,clarabel --label cpu_m4   # MOSEK needs a licence
python -m batchnpa.bench.duel --baseline <older checkout>          # paired with MOSEK; leave --baseline out if there is none
python -m batchnpa.bench.open_cases results/pasc27/atlas/*_n1000000_nowalls.npz --proof proofs/atlas_tail.npz
python -m batchnpa.lattice.deletion --proof proofs/i3322_core.json
python proofs/verify_core.py && python proofs/verify_tail.py
python -m batchnpa.bench.train_dual                                # 20 s; the weights are in the repository
python -m batchnpa.bench.atlas --family mixed --lam 0.25 --n 1000000 --chunk 16384 --no-walls --against round2 --repeats 3 --out results/pasc27/round3/speed
python -m batchnpa.bench.atlas --family mixed --lam 0.25 --n 1000000 --chunk 16384 --no-walls --schedule round2 --out results/pasc27/round3/atlas   # input of the census
python -m batchnpa.bench.dimension results/pasc27/round3/atlas/{mixed0.25,mixed1.0,full}_n1000000_nowalls.npz --out results/pasc27/round3/dimension/main --proof proofs/qubit_census.json.gz
python -m batchnpa.bench.threshold && python proofs/verify_threshold.py
python proofs/verify_dimension.py proofs/qubit_examples.json.gz proofs/qubit_census.json.gz && python proofs/verify_cones.py
python -m batchnpa.bench.precision
python -m batchnpa.bench.mosek_check --cases 1:400,1+AB:400,2:200,1+AB+AAB+ABB:20      # values; --server works without a licence
python -m batchnpa.bench.figures
# on a GPU machine (or notebooks/ipm_gpu.ipynb):
python -m batchnpa.bench.solvers --solvers ipm-jax,admm --label <gpu>
```
