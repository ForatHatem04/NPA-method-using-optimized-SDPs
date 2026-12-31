"""Paired timing of the native kernel against MOSEK and against an older checkout of this repository.

    python -m batchnpa.bench.duel --baseline ../npa-combined --out results/pasc27/round2/duel_cpu_m4.json

Every backend gets the same distinct random objectives (seeds from 8,000,000), repeated by the same factor so
that the fastest run lasts about two seconds, and runs in a process of its own (bench/duel_worker.py). After
one untimed round, the rounds are timed one backend at a time in rotating order. Reported: the median rate,
every single run, the ratio of each round, and the quality of the bounds against one set of proven lower
bounds computed beforehand. MOSEK solves the dual form with one persistent task per process; at n = 88 a pilot
on other seeds also tries fewer processes with more threads each and keeps the fastest setting.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

CASES = {"1": 4096, "1+AB": 4096, "2": 1024, "1+AB+AAB+ABB": 256, "3": 128}


class Backend:
    def __init__(self, name, kind, root, extra=()):
        self.name, self.kind, self.root, self.extra = name, kind, Path(root).resolve(), list(extra)
        env = {**os.environ, "PYTHONPATH": str(self.root)}
        self.p = subprocess.Popen([sys.executable, str(Path(__file__).with_name("duel_worker.py"))], env=env, text=True,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=self.root)
        self.answer()

    def answer(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.name}: the worker stopped")
        return json.loads(line)

    def __call__(self, **c):
        self.p.stdin.write(json.dumps(c) + "\n")
        self.p.stdin.flush()
        return self.answer()

    def stop(self):
        try:
            self.p.stdin.write('{"do": "stop"}\n')
            self.p.stdin.close()
            self.p.wait(30)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()


def machine():
    run = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()
    out = {"platform": platform.platform(), "python": platform.python_version(), "load": os.getloadavg()}
    if sys.platform == "darwin":
        out["chip"] = run("sysctl", "-n", "machdep.cpu.brand_string")
        out["power"] = run("pmset", "-g", "batt").splitlines()[0]
    return out


def quality(up, lo):
    e = (up - lo) / (1 + np.abs(lo))
    return {"p50": float(np.median(e)), "p90": float(np.percentile(e, 90)), "p99": float(np.percentile(e, 99)),
            "max": float(e.max()), "within": {f"{t:g}": int((e <= t).sum()) for t in (1e-5, 1e-7, 1e-8)},
            "not_finite": int((~np.isfinite(up)).sum()), "below_proven_lower": int((up < lo).sum())}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", default="1,1+AB,2,1+AB+AAB+ABB,3")
    p.add_argument("--cores", default=str(os.cpu_count() or 1), help="worker counts, comma separated")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seconds", type=float, default=2.0, help="length of the fastest run")
    p.add_argument("--tol", type=float, default=1e-8)
    p.add_argument("--seed", type=int, default=8_000_000)
    p.add_argument("--baseline", type=Path, help="an older checkout to time in the same rounds")
    p.add_argument("--no-mosek", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/pasc27/round2/duel.json"))
    args = p.parse_args(argv)
    from ..builder import I3322_SCENARIO, random_batch
    from .solvers import _mosek_available, proven_lower
    here = Path(__file__).resolve().parents[2]
    sha = lambda d: subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=d, capture_output=True, text=True).stdout.strip()
    mosek = not args.no_mosek and _mosek_available()
    out = {"settings": {k: str(v) for k, v in vars(args).items() if k not in ("out", "baseline")}, "machine": machine(),
           "native": sha(here), "baseline": sha(args.baseline) if args.baseline else None, "rows": []}
    if mosek:
        import mosek as mk
        out["mosek"] = ".".join(map(str, mk.Env.getversion()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for cores in map(int, args.cores.split(",")):
        for level in args.levels.split(","):
            with tempfile.TemporaryDirectory() as tmp:
                cg = random_batch(I3322_SCENARIO, CASES[level], args.seed)
                f = str(Path(tmp) / "cg.npy")
                np.save(f, cg)
                lo = proven_lower(level, cg)
                B = [Backend("native", "native", here)]
                if args.baseline:
                    B.append(Backend("baseline", "native", args.baseline))
                if mosek:
                    extra = ()
                    if level == "3" and cores >= 4:                               # pilot on other seeds
                        g = str(Path(tmp) / "pilot.npy")
                        np.save(g, random_batch(I3322_SCENARIO, 4 * cores, args.seed - 10_000))
                        rate = {}
                        for th in (1, 2, cores):
                            q = Backend("mosek", "mosek", here, (th,))
                            q(do="load", kind="mosek", level=level, cores=cores, tol=args.tol, cg=g, repeat=1, extra=[th])
                            rate[th] = 4 * cores / min(q(do="run")["wall_s"] for _ in range(2))
                            q.stop()
                        extra = (max(rate, key=rate.get),)
                        out.setdefault("mosek_pilot_n88", {})[str(cores)] = rate
                    B.append(Backend("mosek", "mosek", here, extra))
                load = dict(do="load", level=level, cores=cores, tol=args.tol, cg=f)
                B[0](**load, kind="native", repeat=1)
                B[0](do="run")
                rep = max(1, int(np.ceil(args.seconds / B[0](do="run")["wall_s"])))
                cold = {b.name: b(**load, kind=b.kind, repeat=rep, extra=b.extra)["cold_start_s"] for b in B}
                bounds = {}
                for b in B:                                                        # the untimed round
                    g = str(Path(tmp) / f"{b.name}.npy")
                    b(do="run", save=g)
                    bounds[b.name] = np.load(g)[:len(cg)]
                T = {b.name: [] for b in B}
                for r in range(args.rounds):
                    for b in B[r % len(B):] + B[:r % len(B)]:
                        T[b.name].append(b(do="run")["wall_s"])
                        time.sleep(0.3)
                for b in B:
                    b.stop()
                N = rep * len(cg)
                row = {"level": level, "cores": cores, "instances": len(cg), "repeated": rep, "cold_start_s": cold,
                       "bounds_per_s": {k: N / float(np.median(t)) for k, t in T.items()},
                       "runs_s": T, "native_over": {k: [a / b for a, b in zip(T[k], T["native"])] for k in T if k != "native"},
                       "quality": {k: quality(u, lo) for k, u in bounds.items()},
                       "disjoint": int(sum((u < lo).sum() for u in bounds.values()))}
                out["rows"].append(row)
                args.out.write_text(json.dumps(out, indent=1) + "\n")
                print(f"{level:14s} {cores:2d} cores", " ".join(f"{k} {v:.1f}/s" for k, v in row["bounds_per_s"].items()),
                      "| native over", {k: [round(x, 2) for x in v] for k, v in row["native_over"].items()},
                      "| p99 excess", {k: f"{q['p99']:.1e}" for k, q in row["quality"].items()}, flush=True)
    return out


if __name__ == "__main__":
    main()
