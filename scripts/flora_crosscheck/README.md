# Cross-check against Flora et al. (arXiv:2607.14755)

Their code: github.com/Ciscone7/OptimalMomentsNPA at commit 5258006, cloned into its
own empty folder and imported read-only (never modified, no installs). Run with
`python -E -P <driver> <path-to-their-repo> ...` from a folder outside both repos.

* `run_i3322.py REPO OUT.json` — I3322 as their eq. (18), through their
  `BellOptimizationObjective`, at NPA1 and NPA2 (tol 1e-6 and 1e-9); dumps the word list,
  the expanded objective and the NPA2 label matrix.
* `run_4422_theirs.py REPO ineq4422.json OUT.json` — the three I3422 liftings of the
  Cruzeiro–Gisin (4,4,2,2) list (coefficients from the arXiv TeX source of 1811.11820), at NPA1/NPA2.
* `i3322_sign_scan.py`, `i3322_drop_scan.py` (ours) — all 2^11 sign patterns of eq. (18), and
  NPA2 with one or two candidate words dropped, looking for 0.25102173.

Results: docs/HISTORY.md, entry of 2026-12-31.
