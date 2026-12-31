# Proofs that can be checked without this package

```bash
python proofs/verify_core.py      # standard library only
python proofs/verify_tail.py      # needs NumPy to read the file; all arithmetic is in Python integers
```

| File | Statement | Contents |
|---|---|---|
| `i3322_core.json` | A subset of the 21 extra rows of NPA level 2 reaches the level-2 value of I3322 within delta if and only if it contains 16 listed words, for every delta from 1.1e-9 to 2.084e-5 | one dual matrix, 17 feasible moment matrices |
| `atlas_tail.npz` | The quantum values of 88 random (3,3,2,2) inequalities, each known to 1e-4 of its local range | for each: the coefficients (doubles, as exact fractions), a strategy of local dimension 8 to 36, a dual matrix at level 3 (86) or 3+AABB (2) |

The 88 are the instances that the first 3 x 1,000,000 atlas runs left open; `mixed0.25_598813` means seed 598813 of
`correlator_marginal_batch(lam=0.25)`. Both checkers re-derive the word algebra themselves. They stop with an
assertion if any check fails, so do not run them with `-O`.

What is not claimed: equality of two optima (the first statement has a tolerance), the least dimension that a strategy needs, or
that level 3+AABB is necessary for the two instances that use it.

The files are written by `python -m batchnpa.lattice.deletion --proof ...` and
`python -m batchnpa.bench.open_cases results/pasc27/atlas/*_n1000000_nowalls.npz --proof ...`.
