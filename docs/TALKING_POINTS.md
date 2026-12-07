# Notes to send Forat

Hi Forat — I went through the whole repo (all six branches, PRs #1–#7, the code,
the paper, HISTORY and the 805-line run log). There is no auth/RBAC surface worth
auditing here, so the audit is about correctness, certification soundness and the
report. Everything below is either fixed on `maths-edge-audit` (PR #5, open and
mergeable into `FT-maths-edge-FHM`) or listed as a decision for you.

## The one thing to decide

`main` contains none of the real work, and the work is spread over six branches
whose fixes never merged into each other. Take `FT-maths-edge-FHM` as the
superset, merge PR #5 into it, then merge that into `main` and delete the rest.
Until then every fix has to be replayed by hand on each branch, which is how
`test_random_batch_is_split_invariant` ended up failing everywhere.

## What was wrong, and is now fixed

1. **`test_random_batch_is_split_invariant` failed on every feature branch.**
   `full_to_cg_batch` used one big matmul whose last bit depends on batch size
   (BLAS blocking), which breaks the seed-base+i guarantee the census relies on.
   Fixed in `batchnpa/builder/objectives.py`; PR #3 and #4 carry the same fix but
   target the wrong branches.
2. **Certification proof (Proposition 1).** Quantum moment matrices are Hermitian
   and ⟨w⟩ ≠ ⟨w†⟩ above level 1; the argument needs Re Γ = (Γ+Γᵀ)/2, which is
   PSD, has the same trace and is constant on each group. Two sentences added.
3. **λ_max was only a backward-error bound.** Your `screen/rigor.py` (Higham
   Thm 10.3 / Rump Cholesky test) had no caller. It is now
   `certify_batch(..., rigorous=True)`, covered by a test, one Cholesky per
   instance, ~1e-9 looser. Still opt-in, not in the benchmark CLI.
4. **`refs.bib` was silently dropping references.** `jansson2008` had a `%`
   comment after the entry-type comma, which plain BibTeX parses as a field name
   and aborts the entry; the paper was citing nothing there. Moved to a line
   comment. `boghiu` was "Boghiu, ? … TODO" and is now Boghiu & Simonov,
   arXiv:2606.20519. Added Rump 2006 for the Cholesky test.
5. **Stale numbers in the paper:** I3322 L2 ADMM time 42 s → 31.6 s (run
   `7fe7818ce74d`); λ-table header δ = 1e-4, not 1e-3; "No GPU was used" removed;
   Modal reproduction command missing `::main`; the compaction range in the
   abstract ("3.4–14×") was really compaction *plus* the fallback, now stated as
   1.5–4.3× (3.7–11.8× end to end); "masking wins only on CHSH" contradicted
   Table 12 (compaction wins there too, 12874 against 9280). README status table
   and `environment.yml` (Python 3.12) updated.

## The three results you did not have in the paper

**Safety of raw solver outputs** (new §5.3, Table 4, 256 instances per case,
truth = MOSEK at tol 1e-9). Fraction of instances whose *raw* value sits below
the true optimum:

| Case | SCS | SCS 1e-6 | BatchNPA FP32 | MOSEK | CLARABEL | Certified |
|---|---|---|---|---|---|---|
| CHSH L1 | 16.8 % | 5.1 % | 38.3 % | 0 | 0 | 0 |
| I3322 1+AB | 21.9 % | 8.6 % | 48.0 % | 0 | 0 | 0 |
| CGLMP₃ 1+AB | 18.0 % | 6.3 % | 44.5 % | 0 | 0 | 0 |
| I3322 L2 | 23.0 % | 9.0 % | 43.4 % | 0 | 0.4 % | 0 |

No certified bound is below the truth in any case; worst shortfall 6.0e-9. Raw
BatchNPA shortfalls reach 5.1e-4. That is the strongest single argument for the
certificate: it is not decoration, it removes a 40 %-of-instances error.

**Cross-device** (new §5.9, Table 14, B = 4096, compaction, bounds/s): the L4 is
1.2–5.7× the T4 in FP32; the A100 in FP64 is 2.7–15× the L4 in FP64 and at
n = 28 reaches 293 bounds/s, i.e. the tight FP64 certificate costs the same as
FP32 on the L4. On an A100 the two-stage FP32-find/FP64-certify pattern stops
being necessary.

**Same-hardware CPU baseline** (new §5.8, Table 13). MOSEK in one process per
core against BatchNPA on the same cores: MOSEK scales linearly, BatchNPA did not
scale at all, and on the hard cases it was 4–16× behind. The cause is the tail
(iterations p50 500, p99 3400, max 7250; the last instances run on a near-empty
batch, up to 70 % of wall). Eviction with an interior-point rescue fixes it:
on 4 laptop cores, 8.4 s → 7.1 s → 6.6 s against a no-tail ideal of 4.7 s, i.e.
1.04–1.14× MOSEK, with median certified excess improving 2.6e-4 → 8e-5. The
honest reading is in the paper: on CPU we are comparable to MOSEK at best
(ceiling ≈ 1.3–1.5×), and the speed case is the GPU. It also means the old
`bench.compare` MOSEK numbers (single thread, CVXPY model rebuilt per instance,
15 bounds/s on I3322 1+AB) were measuring CVXPY overhead, not MOSEK.

Also now reported: the fused Pallas/Triton projection (1.3–1.7× the unfused
filter, 2.6–4.6× `eigh`, 0.46–1.46 ms/iter on the L4 at n = 28–52), the
eviction-parity fix (the Kaggle polynomial-vs-eigh confound is gone), and the
FP64 `polish` stage plus `--cert-every` early stop in the census.

## Still open, in priority order

1. **GPU matrix is uneven.** No V100, no H100, A100 only in FP64, fused kernel
   only on L4, one logged configuration per cell. The A100 FP32/TF32 run is the
   cheapest missing number and it is the one the tensor-core claim needs.
2. **Fused kernel at the padding boundary.** n = 52 pads to 64; CGLMP₃ level 3
   (n = 137) pads past the 64 tile limit and silently falls back to the unfused
   path. A 128 tile plus a `fused_active` assertion would close it. Also
   non-finite iterates at n = 52, B = 1024 on the L4 (no longer crashes, cause
   unknown).
3. **Census scale.** 3322 is done to level 2; 2222/2233 stop at screening, and
   level 1+AB+AAB+ABB (n = 52/89) and level 3 are implemented but never run at
   scale. So no hierarchy gap above level 2 is reported.
4. **Rigorous by default.** Expose `rigorous=True` in the CLI and use it in one
   table; that removes the λ_max caveat entirely.
5. **A verified lower bound.** A rigorous gap stop needs a feasible quantum
   point (see-saw, or PSD-and-affine repair of X); `cert_gap` is a heuristic and
   is now labelled as one.
6. **Related work is thin.** I added a short §1.1 that cites only what was
   already verified in the repo (NPA, MOSEK, Clarabel, ADMM, Kang et al.,
   Boghiu & Simonov, Jansson, Rump) and says explicitly that no systematic
   search was completed, so the combination claim is not staked on it. Still
   worth adding, after you verify each one: cuADMM, cuLoRADS, CuClarabel,
   `ncpol2sdpa`, SymDPoly/RepLAB and the rigorous-SOS line. Cite them from the
   source, not from memory.
7. **Exploratory tables** (`tab:mosek`, `tab:violation`, `tab:sharding`) are not
   in the run log and should be re-run through the logged harness.

## Questions for you

1. Is `FT-maths-edge-FHM` the canonical line, and do I merge PR #5 into it?
2. Should the A100 FP32/TF32 run be the next GPU job, or the census at scale?
3. Do you want the fused kernel behind a flag by default on Ampere, given the
   n = 137 fallback?
