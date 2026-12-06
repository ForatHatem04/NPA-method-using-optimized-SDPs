# Benchmark results, by device

Every benchmark run so far, one file per run label, grouped by device type.
File names are `<date>_<label>.jsonl` (date of the first run, UTC).

- The `*.jsonl` files under `cpu/`, `t4/`, `l4/` and `a100/` are copies of the
  records in [`docs/runs/runs.jsonl`](../../docs/runs/runs.jsonl), split by label. The
  combined log is still the master copy: the benchmark tools append to it, and
  `modal run bench_remote/modal_app.py::fetch` adds Modal results to it. This
  folder is a snapshot as of 2026-12-06 (798 records) and does not update itself.
- `t4/2026-11-30_kaggle-quick.jsonl` is the Kaggle T4 sweep: the notebook's
  full run log (label `kaggle-quick`), downloaded from Kaggle on 2026-12-06 and
  merged into the master log. Use this one.
- `t4/2026-11-30_kaggle-t4-quick.console.jsonl` is the same sweep recovered
  earlier from the notebook's console output, before the log was found. It
  matches the full log, except that `converged_fraction` is rounded to two
  decimals. Kept for provenance only.
- `raw-modal/` holds the plain per-configuration files fetched from the Modal
  Volume `batchnpa-results` (one file per Modal job).
- The CPU pilot results are one level up, in `benchmarks/cpu-pilot*.json*`.

Load any file (or the combined log) as one table:

```python
import json, pandas as pd
rows = []
for line in open("benchmarks/runs/l4/2026-12-02_v1-fp32-l4-quick.jsonl"):
    r = json.loads(line)
    res = r["results"] if isinstance(r["results"], list) else [r["results"]]
    rows += [{"label": r["label"], **x} for x in res]
df = pd.DataFrame(rows)
```

## Index

"Records" are lines in the file; "configs" are result rows (a sweep record can
hold several). Commits marked † are not in this clone (made on another machine
or an unpushed branch).

| Device | File | Records | Configs | Hardware | Commit | Source |
|---|---|---:|---:|---|---|---|
| CPU | `cpu/2026-11-30_baseline-laptop-cpu.jsonl` | 3 | 3 | laptop CPU | `73e4187` | run log |
| CPU | `cpu/2026-11-30_mosek-check-after-rho-fix.jsonl` | 1 | 1 | laptop CPU | `73e4187` | run log |
| CPU | `cpu/2026-11-30_census-3322-mixed-lam{0,0.25,0.5,1,2,4}-cpu.jsonl` | 6 | 6 | CPU, 6 devices | `441f966` | run log |
| T4 | `t4/2026-11-30_modal-t4-quick-prefix.jsonl` | 1 | 62 | Modal T4 (pre-fix, stopped) | `caac9ef` | streamed stdout |
| T4 | `t4/2026-11-30_modal-t4-fixes.jsonl` | 48 | 48 | Modal T4 | `441f966` | run log |
| T4 | `t4/2026-11-30_stress-t4-stress.jsonl` | 72 | 72 | Modal T4 | `5ebb55f` | run log |
| T4 | `t4/2026-11-30_fusedcheck-t4-stress.jsonl` | 18 | 18 | Modal T4 | `99d9462` | run log |
| T4 | `t4/2026-11-30_kaggle-quick.jsonl` | 192 | 192 | Kaggle T4 (1 of 2 used) | `d1add46` | run log |
| T4 | `t4/2026-11-30_kaggle-t4-quick.console.jsonl` | 192 | 192 | Kaggle T4 (1 of 2 used) | `d1add46` | console output (superseded) |
| L4 | `l4/2026-11-30_fusedcheck-l4-stress.jsonl` | 36 | 36 | Modal L4 | `d1add46` | run log |
| L4 | `l4/2026-12-02_sweep-l4-quick.jsonl` | 102 | 102 | Modal L4 | `804468e` | run log |
| L4 | `l4/2026-12-02_fixcheck-l4-quick.jsonl` | 4 | 4 | Modal L4 | `029c069`† | run log |
| L4 | `l4/2026-12-02_l4-vs-t4-l4-quick.jsonl` | 91 | 91 | Modal L4 | `603fedd`† | run log |
| L4 | `l4/2026-12-02_v1-fp32-l4-quick.jsonl` | 160 | 160 | Modal L4 | `603fedd`† | run log |
| L4 | `l4/2026-12-02_v1-fp64-l4-quick.jsonl` | 32 | 32 | Modal L4 | `603fedd`† | run log |
| A100 | `a100/2026-12-02_v1-fp64-a100-quick.jsonl` | 32 | 32 | Modal A100-SXM4 40 GB | `603fedd`† | run log |
