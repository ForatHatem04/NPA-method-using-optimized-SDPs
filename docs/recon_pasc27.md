# PASC27 reconnaissance (Phase 0)

Map of the code relevant to `docs/PLAN_PASC27.md`, 2026-12-30, branch `pasc27`. Line numbers
are as of commit `b148ab8`. Facts marked **[verified]** were checked by running code.

## 1. Template builder (`batchnpa/builder/`)

- **Rows are Collins–Gisin projectors**, not ±1 observables: `Scenario.ops()`
  (`operators.py:21-25`) gives one projector per input for binary outcomes (A0, A1, A2, B0,
  B1, B2 for 3322).
- Words: `generating_words` (`operators.py:58-80`) builds the identity, then k-products of
  ops, plus pattern words (`_pattern_words` `:52-55`); sorted stably by unreduced length,
  reduced, zero words and duplicates dropped. `normalize_level` `:40-49` accepts 1, 1+AB, 2,
  1+AB+AAB+ABB, 3.
- Reduction (`reduce.py`): idempotence and orthogonality `:24-34`; Alice before Bob
  `:37-44`; `dagger` `:47-49`; `canonical` `:52-61` identifies w and w† (real symmetric
  moment matrix).
- Groups (`moment.py:46-70`): `cls[i,j] = canonical(reduce(dagger(w_i) w_j))`; `counts`
  counts both triangles; `fixed_mask` = identity or zero word; `fixed_vals` ∈ {0, 1}.
  For 3322 the only fixed group is the identity (count 1, entry (0,0)) **[verified]**.
- Sizes (3322) **[verified]**: L1 n=7 G=22; 1+AB 16/58; L2 28/154 (max group count 14);
  1+AB+AAB+ABB 52/490; L3 88/868.
- Objective (`objectives.py:93-101`): `g = cg @ M`, `C = (g / counts)[cls]`, offset = CG
  constant. C is spread evenly over every entry of the group in the full n×n matrix.
  Bell coefficients touch only level-1 moments (⟨A⟩, ⟨B⟩, ⟨AB⟩), all present in the NPA1
  block. `i3322()` `:119-131`, local bound 0.
- **Prefix property [verified]:** L1 ⊂ 1+AB, L1 ⊂ L2, L2 ⊂ L3, 1+AB ⊂ 1+AB+AAB+ABB are
  leading blocks. **1+AB is not a leading block of L2**: its rows are L2 rows
  `[0..6, 9,10,11, 14,15,16, 19,20,21]` (AA words are interleaved). The same holds for
  1+AB+AAB+ABB inside L3. Restricting L2's `cls` to those rows gives exactly the 1+AB
  partition. `operators.py:61-62` and HISTORY open issue 14 claim "leading principal
  submatrices": wrong for these two pairs.
- L2 rows **[verified]**: 0–6 `I A0 A1 A2 B0 B1 B2`; then 7 A0A1, 8 A0A2, 9–11 A0B0..A0B2,
  12 A1A0, 13 A1A2, 14–16 A1B0..A1B2, 17 A2A0, 18 A2A1, 19–21 A2B0..A2B2, 22 B0B1, 23 B0B2,
  24 B1B0, 25 B1B2, 26 B2B0, 27 B2B1 (6 AA + 9 AB + 6 BB = 21 extra words).
- For every length-2 row XY, `cls[XY,XY] == cls[Y,XY]` (both reduce to YXY). With NPA1
  rows present, PSD therefore gives X_ii ≤ ⟨Y⟩ ≤ 1 and |X_ij| ≤ 1 **[verified]**.

## 2. ADMM

- `solvers/common.py`: X ← Π_A(Z − U + C/ρ), Z ← Π_PSD(X + U), U ← U + X − Z; Y = ρU.
  `ADMMSettings` `:23-95`; `ADMMResult.dual_matrix` `:130-136` = scale·ρ·U (FP64).
- `solvers/admm_numpy.py` (oracle): `proj_affine` `:16-24`, `proj_psd` `:27-31`,
  `objective_scale` `:34-39` (‖C‖_F), `solve` `:46-104`. Residuals (`:82-83`):
  r = ‖X−Z‖_F / max(1, ‖X‖_F, ‖Z‖_F), s = ρ‖Z−Z_prev‖_F / max(1, ρ‖U‖_F), full n×n.
  ρ adaptation `:89-96` (×/÷ τ when r > μs or s > μr, interval doubling).
- `solvers/admm_jax.py`: structure baked in as constants (`:109-112`); X-step
  `proj_affine` `:117-121` (segment_sum over `cls_flat`, global `counts`); Z-step
  `make_proj` `:123-137`; chunk body `:146-159`; convergence and ρ adaptation `:161-171`.
  State is the 8-tuple (X, Z, U, rho, done, iters, r, s) plus `Cd`; shard_map specs
  hard-code 8 members (`:177`). Refill `:187-195`, gather `:199-203`, `_compile_P`
  `:316-340`, `_run` `:343-520` (fill `:388`, harvest `:399`, cert check `:439-459`, stall
  `:460-470`, repack `:478-493`, refill `:494-507`), `_run_repacking` `:522-546`, `solve`
  `:554-701` (emit `:569-574`, IPM rescue `:585-643`, eigh rescue `:644-668`),
  `_make_cert_check` `:703-719`, `solve_certify` `:721-753`.
- **Where a per-instance mask must be threaded** (it is constant per instance, like C):
  refill + its lowering signature + warmup call; `fill`; `Cd` init; the Z-step (re-mask);
  repack `sub_init`/`Cs[pend]`; eigh rescue `Cs[ev]`; IPM rescue (one CVXPY model per `ms`,
  so masked runs must use `rescue="eigh"` or per-subset models); emit / `_make_cert_check` /
  `solve_certify` (certificate needs the mask); shard_map spec count; census padding
  (copies instance 0: copy its mask too); the NumPy oracle.

## 3. PSD projections

- eigh: `admm_jax.py:124-129`, `admm_numpy.py:27-31` (symmetrized).
- Polynomial (`solvers/polyproj.py`): odd quintic composites `SINGLE` `:35-46` (T=10),
  `HALF` `:47-55` (T=7); NumPy `:70-88`, JAX `:91-124`; scale by s = ‖V‖_F; Π = ½(X0 +
  X0·sign).
- Fused Pallas/Triton: `make_proj_psd_poly_fused` `:145-220`, padded to a power of two
  ≥ 16, `max_pad=64` (n = 88 falls back), compute capability ≥ 8 (T4 unfused).
- **p(0) = 0 exactly**: every factor is odd with no constant term, so zero rows/columns stay
  exactly zero through every GEMM; ‖V‖_F is unchanged by zero padding (the fused kernel
  already relies on this, tested). Exceptions: non-finite iterates (0·inf).
- **eigh is not guaranteed to keep a zero block exactly zero** with near-degenerate
  eigenvalues; the plan's re-mask after the Z-step is needed (and exact).

## 4. Certificate (`batchnpa/certify/bounds.py`)

- Formula (docstring): ⟨C,X⟩ ≤ g0 + Σ_fixed v_g r_g + Σ_free |r_k| + n·max(0, λ_max(Y)),
  r_g = Σ_{(i,j)∈g} (C − Y)_ij, valid for any symmetric Y, using |y_k| ≤ 1, X_ii ≤ 1, X PSD.
  **Agrees with the plan.**
- Sign convention: Y = scale·ρ·U, NSD at a fixed point (λ_max ≈ 0⁻); IPM path Y = −S.
- n = `ms.n` (template rows); X_00 = 1 fixed; X_ii ≤ 1 for projector words.
- Pipeline (`_certify_chunk`): symmetrize Y0; `shifted_dual` shifts Y on each free group
  (global counts) so r_k ≈ 0; D = C − Y; group sums; λ_max; `_assemble`.
- Phase 1 (commit `b148ab8`): λ_max is verified by a NumPy Cholesky (`_cholesky_ok`,
  `_verified_lam_max_ub`, Higham Thm 10.3); sums carry explicit γ bounds (`_assemble`).
  Before: LAPACK backward-error term `EIG_SAFETY·n·eps·‖Y‖_F`, and the length-G sums were
  covered only implicitly.
- Duplicate verified routine: `screen/rigor.py` `lam_min_lower` / `lam_max_upper` (LAPACK
  `np.linalg.cholesky`, |L||Lᵀ| row-sum form). Same theorem, different constants.

## 5. Inner-point repair

- Γ₀ = `geometry.interior_point` (`:241-270`): mean of the moment matrices of all
  deterministic strategies and 16 random qubit strategies, projected to the affine set;
  strict feasibility proven by `rigor.lam_min_lower(Γ₀) > 0` (Cholesky, Higham 10.3) and
  a bitwise affine check (`affine_feasible` `:108-121`).
- `library.repair_points` (`:71-98`): group-mean projection, λ_min lower bound, mixing
  t = −λ/(μ−λ) (rounded up), mixture formed in correlator coordinates with error bound e.
  These are points of Q_k (lower bounds on β_k), **not quantum strategies**.

## 6. Walls / transfer LP (`screen/library.py`)

- Correlator coordinates y = (⟨A_x⟩, ⟨B_y⟩, ⟨A_xB_y⟩) ∈ [−1,1]^15 (`geometry.cg_to_corr`
  `:47-71`, with rounding error bound).
- Cuts `add_cuts` `:304-315`; upper `upper` `:388-412`; LP dispatch `_lp_alpha`
  `:468-485` → dense dual simplex `_dual_simplex_alpha` `:488-532` (default), MOSEK
  `:538-565`, HiGHS via `scipy.linprog`; rigorous U `_rigorous_U` `:456-462`:
  U = bᵀα + ‖c − Cᵀα‖₁ + rounding (any α ≥ 0 valid). The ‖·‖₁ term is the box |y_j| ≤ 1.
- Lower `lower` `:414-433` (best orbit image of inner points). `screen()` `:588-639`:
  rule 1 upper ≤ L + ε; rule 2 lower > L + ε.
- Orbits: `_signed_perms` `:102-106`, `orbit_t` `:288-292` (query-side P_gᵀc),
  `_OrbitIndex` `:109-194` (≈180 near-chamber images per cut, ≤128 per point),
  `rank_batch` `:336-358`.

## 7. Baseline builders (`solvers/reference.py`)

- `solve_one` `:14-35` (CVXPY, PSD + group equalities), pool `_pool_init` `:73-95`,
  `_pool_solve` `:104-127` (returns X and Y = −S), `process_pool` `:130-151`.
- Arbitrary row subsets: everything takes a `MomentStructure`, so add a restricted builder
  (`build_from_words` / `restrict(ms, rows)`) that reruns the `cls` loop on the subset.
  Do not slice the template's C or counts. IPM pools need one model per subset.
- Environment: cvxpy 1.10 with MOSEK, Clarabel, SCS, HiGHS; mpmath 1.3.

## 8. Group G

- `geometry.relabelling_group` `:144-181`: signed permutations of the 15 correlator
  coordinates (input permutations per party, outcome flips per observable, party swap);
  |G| = 4608 **[verified]**.
- **No action of G on template rows/words exists anywhere.** Phase 4 must write one.
- **Stabilizer of I3322 [computed]**: order 8 (A0↔A1 with B2 flipped; B0↔B1 with A2
  flipped; party swap with flips). Outcome flips P → I − P send XY to Y − XY: with NPA1
  rows present the row span is unchanged, so **flips act trivially on subsets** and only
  the permutation part acts on the 21 words. Reduction ≤ 8× (C(21,10) → ≥ 44,090 orbits).

## 9. Census and benchmarks

- `bench/census.py`: `StageRunner.run` `:127-151` (pads by copying instance 0),
  `run_ipm` `:81-114` (interior-point polish, commit `15fb2ff`), stage loop `:330-374`.
- Small benchmarks: `python -m batchnpa.bench.run --family chsh --level 1 --batch 1000`;
  `python -m batchnpa.bench.run --family i3322 --level 1+AB --batch 256`;
  `python -m batchnpa.bench.compare --batch 50 --cases chsh:1,i3322:1+AB,i3322:2`.

## 10. Tests

conftest (BLAS threads = 1); test_builder (reduction, sizes, objectives); test_solvers
(projections, known values, certificate safety); test_admm_jax (JAX vs NumPy);
test_compaction (compaction, eviction, repack, rescue); test_polyproj (coefficients,
accuracy, fused); test_robustness (non-finite, Gershgorin fallback, cert stop, verified
λ_max); test_certificate_verified (mpmath, Phase 1); test_screen (G, Γ₀, rigor, walls,
dual simplex, orbit index); test_census (resume, IPM polish); test_reference (MOSEK,
needs a licence); test_cpu_baseline; test_sharding; test_pilot_chsh.

## Risks for Phases 1–4

**P1 (done in `b148ab8`)**
- Cholesky loop cost at n = 88 and on every `cert_every` check: measured 0.39 ms/instance
  at n = 28 (2× before); n = 88 still to measure in the regime map.
- Two verified eigenvalue routines (`rigor.py` vs `bounds.py`): cross-test or unify later.

**P2 (masked batching)**
- Masked certificate: the dual shift must be restricted to S×S entries (per-instance group
  counts over S), λ_max over Y_SS, n → |S|, slack with |S|². Certifying the full n×n Y
  after an unrestricted shift would certify the full-template relaxation instead.
- With the plan's formulation (global group averaging, entries outside S free), the
  objective is unchanged (Bell coefficients live in the NPA1 block) and the relaxation is
  exactly the subset SDP. Groups entirely outside S have r_k = 0 (C is zero there).
- eigh leakage outside S: re-mask after every Z-step.
- Mask threading through compaction, repack, eviction, rescue, census padding (§2).
  IPM rescue cannot serve heterogeneous subsets: restrict masked runs to eigh rescue.
- Norms: compute r, s on the S×S block (outside entries are free and need not agree).

**P3 (validation)**
- Needs the restricted MomentStructure builder for the reference solver.
- X_ii ≤ 1 and |y_k| ≤ 1 are implied only when NPA1 ⊆ S (always true in the plan).
- MOSEK licence comes from the environment (no `mosek.lic` in the repo); Clarabel fallback.

**P4 (lattice)**
- Word-level action of G must be written and tested (solve S and g·S, compare values).
- Flora et al.'s conventions (±1 observables, word list, whether A0A1 and A1A0 are both
  rows) must be matched: our 21 words (6 AA + 9 AB + 6 BB) match their count.
- Orbit reduction only ≤ 8×; every subset costs an n = 28 solve regardless of k.
