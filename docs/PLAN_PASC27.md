# PASC27 plan

Written 2026-12-30 from the user's specification (verbatim in substance). Branch: `pasc27`.
Progress and deviations are recorded at the bottom and in `docs/HISTORY.md`.

## 0. Context

BatchNPA solves many NPA SDPs in one batch. They share one moment-matrix template and
differ only in the Bell coefficients. Batched ADMM in JAX:

- X-step: averaging over equality groups.
- Z-step: PSD projection, by `eigh` or by the polynomial projection (Kang et al.,
  arXiv:2507.09165); there is also a fused Triton/Pallas kernel.
- U-step: the dual update.

Each instance gets an FP64 weak-duality certificate

    bound <= g0 + sum_fixed v_g r_g + sum_free |r_k| + n * max(0, lambda_max(Y)) + slack

valid for any dual iterate Y, so iteration precision affects only tightness, never validity.

Also in the pipeline: census stages (screen -> L1 -> L1+AB -> L2 -> higher); walls / transfer
LP (reuse earlier certificates for new objectives, with orbits under the scenario group G,
|G| = 4608); inner points (primal iterates repaired by mixing with a strictly feasible
Gamma0); compaction, eviction, interior-point tail rescue (`ADMMSettings.rescue`); baselines
MOSEK / Clarabel / SCS. See `docs/HISTORY.md` (open issue #21: a rigorous gap stop needs a
valid lower bound).

Template sizes in (3,3,2,2): L1 = 7, L1+AB = 16, L2 = 28, L1+AB+AAB+ABB = 52, L3 = 88.

**Paper story**
1. *Masked heterogeneous batching.* One template with a per-instance row mask gives a
   different relaxation per instance. Use it to compute the exact moment-selection
   landscape of I3322: all subsets of the 21 level-2 words added to NPA1. Ground truth for
   Flora et al., arXiv:2607.14755 (their I3322 k = 10 brute force needs C(21,10) = 352,716
   SDPs; they solve it heuristically).
2. *Two-sided certified census.* Walls (outer) plus explicit quantum strategies (inner),
   both reused across instances, with a tighter residual set (NS ∩ Tsirelson cuts).
   Output: a certified atlas of (3,3,2,2).
3. *Certified mixed precision.* Iterate in FP16/BF16; move an instance to higher precision
   only when needed; certificates always FP64.

Must-fix: the lambda_max term must be verified, not estimated.

Framing (agreed earlier): the census claim is "certified cost per bound falls as N grows,
with any solver underneath"; the fair baseline is MOSEK + walls. Drop the GPU-vs-CPU
headline, ML predictors and CGLMP.

## 1. Ground rules (every phase)

- Branch `pasc27`. Commit after each sub-step with clear messages. Do not push unless asked.
- Don't break existing behaviour: every new feature behind a flag or a new function;
  existing defaults and results unchanged. Re-run the existing tests and the small
  CHSH/I3322 benchmarks after each phase.
- Explore before editing; put a short map of the relevant files/functions in the phase report.
- Test locally first (JAX CPU, small batches). GPU runs (Kaggle T4, Modal, L4/A100) only
  after CPU tests pass.
- Every phase ends with: unit tests added and passing; a short report (what changed, files,
  test results, numbers); a dated `docs/HISTORY.md` entry in the existing style. Then stop
  and wait for the go-ahead.
- If the maths here disagrees with the code (sign conventions, Collins–Gisin vs correlator
  form, how the trace bound enters the certificate), stop and explain. Don't silently fix
  either side.
- Never weaken a certificate to make a test pass. A bound may be loose, never invalid.

## Phase 0: Reconnaissance (no code changes)

Map, with file:line references: the template builder (rows per level, equality groups,
objective C from Bell coefficients); the ADMM step (X, Z, U updates, rho schedule,
scaling, compaction, eviction); both PSD projections plus the fused kernel (does the
polynomial map eigenvalue 0 exactly to 0?); the certificate (exact formula, sign of Y,
where n comes from, how lambda_max and its error term are computed); inner-point repair
(Gamma0, strict-feasibility check); walls / transfer LP (dense dual simplex, HiGHS, how
||r||_1 enters, orbit generation); MOSEK/Clarabel baseline builders (arbitrary row subset?);
the group G (action on correlator coordinates and on template rows).
Deliverable: `docs/recon_pasc27.md` with the map and a list of risks for Phases 1–4.

## Phase 1: Verified lambda_max in the certificate (must-fix)

- Replace the lambda_max error term with a verified mu >= lambda_max(Y) (sign convention as
  in the code): candidate mu = FP64 lambda_max + margin; verify mu I - Y PSD by a
  floating-point Cholesky test (Rump, "Verification of positive definiteness", BIT 46
  (2006)); on failure increase the margin, bounded retries. NumPy FP64, CPU, batched.
  Document the exact constants and theorem in a docstring.
- Make the other sums rigorous (Higham gamma_n bound, or math.fsum plus an upward margin);
  document which.
- Tests: mpmath 50 digits on random small matrices and real Y from CHSH/I3322 runs
  (verified bound >= exact lambda_max every time); CHSH L1 bound >= 2 sqrt 2 and within the
  previous slack. Report the loosening (~1e-13 relative expected) and the per-instance
  overhead; throughput tables must not degrade materially.

## Phase 2: Masked heterogeneous batching

One template of size n (e.g. 28 for L2), per-instance row mask m in {0,1}^n; instance i
solves the relaxation restricted to its row set S_i.

- Cone K_S = { Z : Z_SS PSD }, entries outside S×S free. Projection with M = m m^T:
  W = M ⊙ V; Z = M ⊙ Pi_PSD(W) + (1 - M) ⊙ V. (Exact for eigh; the re-mask makes the
  polynomial safe even if p(0) != 0. Keep the re-mask in either case.)
- Dual cone K_S* = { Y : Y_SS PSD, Y = 0 outside S×S }. Before certifying, Y <- M ⊙ Y.
- X-step unchanged.
- Certificate: same formula with Y masked, n -> |S_i| (check the normalisation), lambda_max
  over Y_SS only, with the Phase 1 verified test on the |S|×|S| block (extract, or pad with
  a proven-harmless -large diagonal; document which).
- Moment bounds |y_k| <= 1: one-paragraph proof in the docstring.
- rho scaling and stopping use masked norms (S×S block only).
- Implementation: optional [B, n] boolean `mask` in the batched solver (None = current
  behaviour, bit-for-bit); masks survive compaction and eviction; helpers
  `mask_from_words(template, base="L1", extra=[...])` and named-level masks (L1, L1+AB
  inside L2).
- Tests: all-ones mask identical to current solver and certificates; L1+AB mask inside L2
  matches the L1+AB solver; certificates hold under masking (U_i >= reference optimum minus
  the reference tolerance).

## Phase 3: Validation against MOSEK (gate)

1,000 random subsets S of the 21 level-2 words (stratified over k = 0..21, NPA1 rows always
in), objective I3322, plus 200 subsets for 3 random 3322 expressions. Solve each with MOSEK
as a standalone SDP on rows S (Clarabel if needed) and all in one masked BatchNPA batch.
Report max/median |beta_batch - beta_mosek|, the fraction with certified U >=
beta_mosek - tol (must be 100 %), throughput. CSV + plot (error vs k) in
`results/pasc27/validation/`.
**Gate:** continue only if all certificates are valid and the median error < 1e-6;
otherwise diagnose and report.

## Phase 4: The I3322 moment-selection lattice

- Match Flora et al.'s candidate list (arXiv:2607.14755, NPA1 -> NPA2 for I3322). If it
  can't be accessed: stop and ask. Document the CG-projector vs ±1-observable equivalence
  (NPA1 rows incl. 1 always present: same span, congruent PSD condition) and the word map.
- Symmetry: stabilizer H = { g in G : g·c_I3322 = c_I3322 } (exact); induced action on the
  21 rows (signed permutations, signs irrelevant for membership); canonical representative
  = minimum bitmask over the H-orbit. Report |H|, orbits per k (Burnside check), reduction.
- Enumeration: canonical uint32 bitmasks in batches grouped by k; store bitmask, k,
  certified U, inner-point lower bound L (repair restricted to S), iterations, status
  (Parquet/npz, `results/pasc27/lattice/`); resumable per chunk.
- Pruning (optional): beta_NPA2 is a lower bound for every subset; once some S of size k
  has U_S <= beta_full + eps, every k' >= k is settled at the floor (record k*). One-line
  proof per rule (S ⊆ T => beta_T <= beta_S).
- Outputs: best subsets per k with [L, U] ("certified best" only if its U is below every
  other subset's L, or ties within eps); min-bound vs k curve; 1 % / 5 % convergence points
  relative to the NPA1–NPA2 gap (Flora et al.'s metric); wall-clock and SDPs/s per device.
- Run order: k = 10 on a small CPU slice for a time estimate, then GPU, then the full lattice.

## Phase 5: In-place escalation in the census

Instances move L1+AB -> L2 inside one L2-shaped batch by flipping mask bits, keeping their
iterate: new rows/cols of X and Z from current values where the equality groups determine
them, else from Gamma0 = I; new dual entries U = 0; reset or keep rho (test both). Don't
mask down to L1 in a 28-row template. Compare with the staged pipeline on the 4096 census:
total time, iterations saved, identical labels.

## Phase 6: Two-sided reuse

- Batched see-saw (JAX), qubits and qutrits, (3,3,2,2) correlator objectives: alternate
  A_x = sign(O_x), then B, then psi = top eigenvector of the Bell operator; batch over
  instances × restarts; store strategies and y_j (15 numbers).
- Rigour: recompute y_j in FP64 from the stored re-normalised strategy; anything reported
  or used to settle recomputed in mpmath (50 digits); lower bound = c·y_j minus a documented
  rounding margin.
- Inner-point reuse: max_j c·y_j as one GEMM over the strategy library, orbits under G
  query-side (no library × 4608).
- Tighter transfer LP: max c^T y over walls ∩ NS ∩ Tsirelson cuts. NS: (1 + a<A_x> +
  b<B_y> + ab<A_xB_y>)/4 >= 0 (36). Tsirelson: each 2×2 block of settings and each CHSH sign
  pattern <= 2 sqrt 2 rounded up (72; valid at every NPA level >= 1, cite the level-1
  proof). Rigorous U = b^T alpha + h^T mu + ||c - C^T alpha - N^T mu||_1, alpha, mu >= 0
  clipped (valid for any multipliers).
- Settle with zero SDPs if U_walls(c) - max_j c·y_j <= eps; track settled-as-NPA-value and
  settled-as-quantum-value separately.
- Tests: CHSH see-saw and walls reach 2 sqrt 2; I3322 must not settle at eps = 1e-4
  (qubits 0.25, L2 ≈ 0.2509); no wrong labels on the 4096 census.

## Phase 7: The (3,3,2,2) atlas census

Families: 3322 random (lambda = 0.25, 1, full-probability Gaussian), N = 1k, 4k, 16k
(100k if time). Always seed I3322 and several G-images, CHSH liftings, known-value
inequalities. Per family: quantum-advantage fraction (Clopper–Pearson 95 % CI); qubits
reach NPA within eps; L1+AB exact (L1+AB − L2 <= eps); zero-SDP settled fraction vs N;
fraction of L1+AB/L2 solves avoided; end-to-end s per certified bound incl. screening;
wrong labels (0). Ranked list of unsettled I3322-like directions (I3322 must appear).
Go/no-go: if walls + inner points avoid < ~20 % of L1+AB/L2 solves at N = 16k, report it
and the masked lattice (Phase 4) becomes the headline.

## Phase 8: Certified mixed precision (if time)

Per-instance ladder BF16/FP16 -> FP32 -> FP64 driven by FP64 certificates at checkpoints;
masks and compaction carry the tier. Low-precision wall/inner-point ranking GEMMs, final
bound recomputed in FP64. Report per precision and device: certified bounds/s, tightness
distribution, fraction escalated, energy if measurable.

## Phase 9: Regime map (supporting)

Template sizes 7, 16, 28, 52, 88; BatchNPA (best config per device) vs MOSEK on 8 and 16
cores, same instances and tolerance; instances/s vs n; a regime map, not a speed-up headline.

## Deliverables

- [x] docs/recon_pasc27.md (fe86f17, e228226)
- [x] Verified certificate + tests (Phase 1, b148ab8)
- [x] Masked solver + tests (Phase 2, e42091b)
- [x] results/pasc27/validation/ CSV and plot (Phase 3, run 99b5aae8385b; gate: see HISTORY)
- [ ] results/pasc27/lattice/ data, best-subset table, convergence curve (Phase 4)
- [x] Escalation comparison (Phase 5): negative, staged stays default
- [ ] See-saw, inner-point GEMM, NS + Tsirelson transfer LP + tests (Phase 6)
- [ ] Atlas tables and scaling curve (Phase 7)
- [ ] Precision ladder results (Phase 8)
- [ ] Regime map (Phase 9)
- [ ] docs/HISTORY.md entries for each phase; paper (docs/live.main.tex) updated

## Deviations and decisions log

- 2026-12-30: branch `pasc27` created from `FT-maths-edge-FHM` (15fb2ff), not from
  `FT-initial-research-FHM` (373d61e). The latter is a strict ancestor and lacks the
  walls/screen library (8421445, eaf5ff5) that Phase 6 builds on, and the interior-point
  polish (15fb2ff).
- 2026-12-30: **Phase 4 premise does not hold (stopped, question to the user).** Flora et
  al. (arXiv:2607.14755 v2, "Moment Optimization in the Navascués-Pironio-Acín
  Hierarchy", Flora, Matos, Heightman, Kriváchy, Garriga, Acín) state that for I3322 they
  ran an exhaustive search over all 2^21 subsets, "giving ground-truth optimal solutions at
  every budget k". Their heuristics are benchmarked against it; the optimum reaches NPA2 at
  k = 8. The I3322 lattice is therefore not new ground truth. Their (4,4,2,2) study
  (N = 40 candidates, 171 inequalities, C(40,20) ≈ 1.4e11 "entirely out of reach", RBM
  heuristic only) has no ground truth. Their text does not list the 21 moments (code:
  github.com/Ciscone7/OptimalMomentsNPA). They report NPA1 = 0.37500001 and NPA2 =
  0.25102173 for I3322 in correlator form; our L2 value is 0.2509398 (Clarabel), so the
  conventions must be reconciled before any comparison.
- 2026-12-30: Phase 3 smoke (66 instances) passes the gate: certified U − β_MOSEK median
  4.8e-8, all valid; FP64 eigh at tol 1e-9 is slow (24 % hit 100k iterations).
- 2026-12-30 (user decisions): Phase 3 passed on the sound rule (both rules reported);
  summary committed under results/pasc27/summary/. Headline = two-sided atlas (Phases 6–7),
  masked batching the enabling method. Phase 4 becomes: (i) certified I3322 lattice rerun
  as a timing benchmark only; (ii) one-day branch-and-bound test on (4,4,2,2), 3
  inequalities at k = 20 (prune a branch (In, Free) when its bound beta_{In ∪ Free} >= the
  best certified upper bound so far). First step: reconcile I3322 NPA2 (ours 0.2509397 vs
  Flora 0.25102173) — done, see HISTORY; cause not in the SDP definition; then stop.
- 2026-12-31: Flora cross-check (2 h box): I3322 0.25102173 unexplained (their own code gives
  0.2509397/0.2509425); (4,4,2,2) formulation matches theirs (3 I3422 liftings, 3e-9) -> B&B
  comparison safe, but run on the 3 liftings since the 169 genuine inequalities are paywalled.
