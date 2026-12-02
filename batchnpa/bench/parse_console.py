"""Recover sweep rows from the *console output* of a run whose runs.jsonl was lost
(e.g. a Colab/Kaggle notebook whose download was never fetched).

    python -m batchnpa.bench.parse_console bench_remote/gpu_benchmark.ipynb \\
        --commit d1add46 --platform kaggle:T4 --out docs/runs/kaggle-t4-quick.console.jsonl

Input: a .ipynb (all cell outputs are scanned) or a plain text log. Only the
fields printed per configuration are recovered (no settings, environment,
memory, roofline or certified-excess data), so the records go to their own
file, never into docs/runs/runs.jsonl. Every record carries
``"source": "console"`` and the provenance given on the command line.
"""
from __future__ import annotations

import argparse
import json
import re

LINE = re.compile(
    r"(?P<case>\S+)\s+(?P<level>\S+)\s+n=\s*(?P<n>\d+) (?P<dtype>\S+)\s+(?P<projection>\S+)\s+"
    r"(?P<mode>\S+)\s+B=\s*(?P<batch>\d+) solve=\s*(?P<solve_s_median>[\d.]+)s "
    r"cert=\s*(?P<certify_s>[\d.]+)s bounds/s=\s*(?P<certified_bounds_per_s>[\d.]+) "
    r"J/bound=(?P<gpu_joules_per_bound>\S+) it=(?P<iters_median>\d+)/(?P<iters_max>\d+) "
    r"conv=(?P<converged_fraction>[\d.]+) refills=(?P<refills>\d+) evicted=(?P<evicted>\d+)")
SWEEP = re.compile(r"sweep_id (\w+)")
DEVICES = re.compile(r"# devices: (.*)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
INTS = {"n", "batch", "iters_max", "refills", "evicted"}
STRS = {"case", "level", "dtype", "projection", "mode"}


def text_of(path: str) -> str:
    if path.endswith(".ipynb"):
        nb = json.load(open(path))
        parts = []
        for c in nb["cells"]:
            for o in c.get("outputs", []):
                t = o.get("text") or o.get("data", {}).get("text/plain", "")
                parts.append("".join(t) if isinstance(t, list) else t)
        return "\n".join(parts)
    return open(path).read()


def parse(text: str, provenance: dict) -> list[dict]:
    text = ANSI.sub("", text)
    sweep = SWEEP.search(text)
    dev = DEVICES.search(text)
    rows = []
    for m in LINE.finditer(text):
        row = {}
        for k, v in m.groupdict().items():
            if k in STRS:
                row[k] = v
            elif k in INTS:
                row[k] = int(v)
            else:
                f = float(v)
                row[k] = None if f != f else f  # "nan" (no energy counter) -> None
        row["solve_bounds_per_s"] = row["batch"] / row["solve_s_median"]
        row.update(source="console", sweep_id=sweep.group(1) if sweep else None,
                   devices=dev.group(1).strip() if dev else None, **provenance)
        rows.append(row)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path")
    p.add_argument("--out", required=True)
    p.add_argument("--commit", default=None, help="git commit the run used")
    p.add_argument("--platform", default=None, help="e.g. kaggle:T4")
    p.add_argument("--label", default=None)
    p.add_argument("--note", default=None)
    a = p.parse_args(argv)
    prov = {k: v for k, v in dict(commit=a.commit, platform=a.platform, label=a.label,
                                  note=a.note).items() if v is not None}
    rows = parse(text_of(a.path), prov)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} configuration(s) -> {a.out}")


if __name__ == "__main__":
    main()
