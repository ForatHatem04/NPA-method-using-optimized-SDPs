"""Roofline analysis of sweep results.

For each logged configuration, the chunk kernel's FLOPs and bytes per ADMM
iteration (XLA cost analysis, all slots) and the number of executed iterations
(chunks x check_every, counting frozen slots too) give achieved GFLOP/s, GB/s and
arithmetic intensity, compared with the GPU's nominal peaks:

    python -m batchnpa.bench.roofline docs/runs/runs.jsonl [--label modal-t4] [--csv out.csv]

FLOPs and bytes are ANALYTIC. XLA's cost analysis is unusable on GPU: matrix
products and eigh become cuBLAS/cuSOLVER custom calls, which it does not count
(on CPU it does; there it matched the analytic count within ~20 %). XLA's
numbers are kept in the output as a cross-check only.

Analytic model per slot and iteration:
  eigh:        9 n^3 (eigendecomposition) + 2 n^3 (reconstruction) FLOPs
  polynomial:  (3T + 1) GEMMs of 2 n^3 FLOPs (T = 10 single, 7 half);
               bytes = (3T + 1) * 3 n^2 * element size (each GEMM reads 2, writes 1)
  other steps: ~12 n^2 elements of traffic (averaging, updates, residuals)
Peaks are nominal datasheet values (dense, boost clock), not measured.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys

# Nominal peaks: TFLOP/s by precision path, memory bandwidth GB/s. Dense tensor-core
# numbers (no sparsity). Check against the vendor datasheet of the exact SKU.
PEAKS = {
    "Tesla T4":         {"fp32": 8.1,  "tf32": None,  "fp16_tc": 65.0,  "fp64": 0.25, "bw": 320},
    "Tesla P100":       {"fp32": 9.3,  "tf32": None,  "fp16_tc": None,  "fp64": 4.7,  "bw": 732},
    "Tesla V100":       {"fp32": 15.7, "tf32": None,  "fp16_tc": 125.0, "fp64": 7.8,  "bw": 900},
    "NVIDIA A100":      {"fp32": 19.5, "tf32": 156.0, "fp16_tc": 312.0, "fp64": 9.7,  "bw": 1555},
    "NVIDIA A100 80GB": {"fp32": 19.5, "tf32": 156.0, "fp16_tc": 312.0, "fp64": 9.7,  "bw": 2039},
    "NVIDIA H100":      {"fp32": 67.0, "tf32": 495.0, "fp16_tc": 990.0, "fp64": 34.0, "bw": 3350},
    "NVIDIA L4":        {"fp32": 30.3, "tf32": 60.0,  "fp16_tc": 121.0, "fp64": 0.47, "bw": 300},
    "NVIDIA A10G":      {"fp32": 31.2, "tf32": 62.5,  "fp16_tc": 125.0, "fp64": 0.98, "bw": 600},
    "NVIDIA L40S":      {"fp32": 91.6, "tf32": 183.0, "fp16_tc": 362.0, "fp64": 1.4,  "bw": 864},
}


def peaks_for(device: str) -> dict | None:
    """Match a JAX/NVML device name (e.g. 'NVIDIA A100-SXM4-80GB', 'Tesla T4')."""
    if not device:
        return None
    d = device.replace("-", " ")
    models = [("A100", "NVIDIA A100"), ("H100", "NVIDIA H100"), ("V100", "Tesla V100"),
              ("P100", "Tesla P100"), ("T4", "Tesla T4"), ("L40S", "NVIDIA L40S"),
              ("A10G", "NVIDIA A10G"), ("L4", "NVIDIA L4")]
    for tag, key in models:
        if tag in d.split() or f" {tag} " in f" {d} ":
            if tag == "A100" and "80GB" in d.replace(" ", ""):
                key = "NVIDIA A100 80GB"
            return PEAKS[key]
    return None


def peak_for_row(row: dict, pk: dict) -> tuple[str, float | None]:
    proj, dtype, prec = row.get("projection"), row.get("dtype"), (row.get("admm") or {}).get("matmul_precision")
    if dtype == "float64":
        return "fp64", pk["fp64"]
    if proj == "screen16":
        return "fp16_tc", pk["fp16_tc"]
    if proj == "poly-single-tf32" or (proj and proj.startswith("poly") and prec in (None, "default")):
        return "tf32", pk["tf32"] or pk["fp32"]
    return "fp32", pk["fp32"]


def _poly_T(proj):
    return 10 if proj in ("poly-single", "poly-single-tf32", "warm16") else 7


def analytic_per_iter(row: dict) -> tuple[float, float | None]:
    """(FLOPs, bytes) per batch iteration, all slots. Bytes only for the polynomial
    projection (cuSOLVER eigh traffic is not modelled)."""
    n, P = row["n"], row.get("slots") or row["batch"]
    proj = row.get("projection")
    if proj in (None, "eigh"):
        return float((9 + 2) * n**3 * P), None
    T = _poly_T(proj)
    elem = 2 if proj == "screen16" else (8 if row.get("dtype") == "float64" else 4)
    flops = (3 * T + 1) * 2 * n**3
    by = ((3 * T + 1) * 3 * n**2 * elem) + 12 * n**2 * 4
    return float(flops * P), float(by * P)


def analyse(row: dict) -> dict | None:
    if "error" in row or not row.get("chunks") or not row.get("solve_s_median"):
        return None
    pk = peaks_for(row.get("device", ""))
    it = row["chunks"] * (row.get("admm") or {}).get("check_every", 50)
    flops, by = analytic_per_iter(row)
    t = row["solve_s_median"] - (row.get("rescue_s") or 0.0)
    out = {"case": row["case"], "level": row["level"], "n": row["n"], "B": row["batch"],
           "mode": row.get("mode"), "projection": row.get("projection"), "dtype": row.get("dtype"),
           "device": row.get("device"), "iterations_executed": it,
           "gflops": flops * it / t / 1e9, "gbps": by * it / t / 1e9 if by else None,
           "intensity_flop_per_byte": flops / by if by else None,
           "xla_flops_per_iter": row.get("xla_flops_per_iter"),
           "xla_vs_analytic_flops": (row.get("xla_flops_per_iter") or 0) / flops}
    if pk:
        path, peak = peak_for_row(row, pk)
        out.update(peak_path=path, peak_tflops=peak, bw_gbps=pk["bw"],
                   frac_of_peak_compute=(out["gflops"] / 1e3 / peak) if peak else None,
                   frac_of_peak_bw=(out["gbps"] / pk["bw"]) if out["gbps"] else None,
                   ridge_flop_per_byte=(peak * 1e3 / pk["bw"]) if peak else None)
        if out["intensity_flop_per_byte"] and peak:
            out["bound_by"] = "memory" if out["intensity_flop_per_byte"] < out["ridge_flop_per_byte"] else "compute"
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log")
    p.add_argument("--label", default=None, help="only records whose label contains this")
    p.add_argument("--csv", default=None)
    a = p.parse_args(argv)
    rows = []
    for line in open(a.log):
        rec = json.loads(line)
        if rec.get("kind") != "sweep" or (a.label and a.label not in rec.get("label", "")):
            continue
        for row in rec["results"]:
            r = analyse(row)
            if r:
                rows.append(r)
    if not rows:
        print("no sweep rows with chunk counts found (needs sweeps from this version)", file=sys.stderr)
        return []
    keys = list(rows[0].keys() | set().union(*[r.keys() for r in rows]))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted(keys))
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        fp = r.get("frac_of_peak_compute")
        print(f"{r['device'] or '?':14s} {r['case']:7s} {r['level']:5s} n={r['n']:2d} {r['dtype']:7s} "
              f"{r['projection']:16s} {r['mode'] or '':7s} B={r['B']:6d} {r['gflops']:9.1f} GFLOP/s "
              f"({'%.1f%%' % (100 * fp) if fp else '  n/a'} of {r.get('peak_path', '?')}) "
              f"AI={r['intensity_flop_per_byte'] or float('nan'):.1f} {r.get('bound_by', '')} "
              f"(XLA/analytic FLOPs {r['xla_vs_analytic_flops']:.2f})")
    return rows


if __name__ == "__main__":
    main()
