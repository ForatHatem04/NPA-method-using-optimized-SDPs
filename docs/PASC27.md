# PASC27 plan: status and results

Branch `shacker-combined`: Forat's `FT-maths-edge-FHM` plus all five `AS2812` branches
(`maths-edge-audit`, `feature-audit`, `shacker-recheck`, `shacker-hierarchy`, `shacker-fix`), and the
work below. Data: `results/pasc27/`. All runs: one Apple M4 laptop, 8 processes, 31 December 2026.

| Phase | State | Result |
|---|---|---|
| 1 Verified λ_max | done | Rump's Cholesky test and Higham sums; tighter than the old unproven rule, +0.5 to 4.5 µs per instance |
| 2 Masked batching | done | `solve(mask=...)`, `builder/masks.py`; a mask reproduces the standalone solver's iterates |
| 3 Validation | gate passed | 1,200 masked instances, 100 % valid, median error 4.4e-8 (interior point), 2.6e-7 (ADMM) |
| 4 I3322 lattice | done | all 2,097,152 subsets certified in 174 s; best subset for every k |
| 5 Escalation | done, small gain | warm start from the 1+AB state saves 21 to 24 % of the iterations; switching masks in place is slower |
| 6 Two-sided reuse | done | proven qubit/qutrit points, 108 fixed walls, warm-started transfer LP |
| 7 Atlas | done | 3 x 100,000 random inequalities: quantum value certified for 99.8 to 99.99 %, 0 wrong labels |
| 8 Mixed precision | not done | needs a GPU: on this CPU, FP32 and FP64 eigendecompositions cost the same |
| 9 Regime map | done on CPU | n = 7 to 88 against Clarabel; no MOSEK licence on this machine |

Not in the plan, and the largest gain: a **batched interior-point solver**
(`solvers/ipm.py`, `solvers/ipm_jax.py`). It starts from the strictly feasible Γ₀ the screening
code already had, so it returns a proven lower bound as well as the upper bound.

## Findings to act on

1. **The saturation claim of arXiv:2607.14755 does not hold.** Their best 8-subset reaches the 1+AB value
   0.2514709, not level 2 (0.2509397). Level 2 needs k = 16. Their quoted level-2 value 0.25102173 is
   8e-5 too high. Proven for every subset in floating point with verified bounds, for the decisive
   subsets in exact rational arithmetic (`tests/test_lattice.py`). Their 5 % and 1 % thresholds
   (k = 8) are confirmed.
2. **ADMM is not the right headline on CPU.** The interior-point method gives 10x more bounds per second at
   1+AB, 4 orders of magnitude tighter, with no slow tail. First-order iterations only catch up near
   n = 88, and at much lower accuracy. The GPU comparison is open: run `ipm-jax` there first.
3. **Certificate reuse saves SDPs but not time at this size.** Walls settle 64 to 96 % of the instances,
   but an SDP is now cheaper than the wall LP. Use it for larger levels.
4. **The ADMM census discarded some of its own proofs** (fixed). On 4,096 instances at λ = 0.5 it left 51
   instances undecided although a certificate had already settled them. Fractions published from it are
   slightly too high: 5.4 % instead of 6.4 to 6.9 % there. The new pipeline does the same instances in
   3.1 s instead of 82 s on the same machine.
5. **Level 2 is not tight for some random inequalities.** Of the 56 largest gaps, 50 close at level 3 with an
   explicit strategy (`results/pasc27/atlas/open_cases.json`). Five random ones stay open, like I3322 itself, and are
   candidates for a closer look.
6. **The violation fraction at λ = 1 is 0.96 %, not 2.5 %.** The published figure comes from the first 512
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
python -m batchnpa.lattice.run --workers 8            # 3 minutes
python -m batchnpa.lattice.analyze results/pasc27/lattice
python -m batchnpa.bench.validate_masks --solver ipm --tol 1e-9
python -m batchnpa.bench.atlas --family mixed --lam 0.25 --n 100000 --chunk 4096 --no-walls --truth
python -m batchnpa.bench.solvers --cores 8 --solvers ipm,admm,clarabel --label cpu_m4
python -m batchnpa.bench.figures
# on a GPU machine:
python -m batchnpa.bench.solvers --solvers ipm-jax,admm --label <gpu>
```
