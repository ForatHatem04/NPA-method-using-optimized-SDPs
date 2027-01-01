"""Poster figures from results/pasc27 (light surface, print).

    python -m batchnpa.bench.figures

Colours are the first slots of one validated categorical order; every series is also named
by a legend or a direct label, so identity never rests on colour alone."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("results/pasc27")
BLUE, ORANGE, AQUA, INK3 = "#257de0", "#f47230", "#00b894", "#4a4a4a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#dbe9fa", "#a9cbf3"]


def _style(plt):
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10,
        "font.family": "sans-serif", "axes.edgecolor": "#c9c9c9", "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
        "savefig.bbox": "tight", "savefig.dpi": 200})


def _save(fig, name):
    out = ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")


def lattice(plt):
    d = json.loads((ROOT / "lattice/analysis.json").read_text())
    k = np.arange(22)
    q = np.array(d["quantiles_per_k"])
    best = np.array([r["upper"] for r in d["best_per_k"]])
    v2 = d["level2"][1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"wspace": 0.28})
    a.fill_between(k, q[:, 0], q[:, 4], color=SEQ[0], lw=0, label="all subsets")
    a.fill_between(k, q[:, 1], q[:, 3], color=SEQ[1], lw=0, label="middle half")
    a.plot(k, best, "-o", color=BLUE, ms=5, mec="white", mew=1, label="certified best subset")
    a.axhline(v2, color=INK2, lw=1.5, ls=(0, (6, 4)))
    a.annotate(f"level 2: {v2:.6f}", (0, v2), xytext=(0, -13), textcoords="offset points",
               color=INK2, fontsize=9)
    a.set(xlabel="extra moments k added to level 1", ylabel="certified bound on I3322",
          title="All 2,097,152 subsets, certified", xticks=range(0, 22, 3), ylim=(0.236, 0.381))
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9)
    gap = np.maximum(best - d["level2"][0], 1e-9)
    b.semilogy(k, gap, "-o", color=BLUE, ms=5, mec="white", mew=1)
    b.set(xlabel="extra moments k added to level 1", ylabel="best bound minus level-2 value",
          title="Level 2 is reached at k = 16, not k = 8", xticks=range(0, 22, 3))
    for kk, dx, dy, ha in ((8, 2, 12, "left"), (15, 4, 12, "left"), (16, -8, -4, "right")):
        b.annotate(f"k = {kk}: {gap[kk]:.1e}", (kk, gap[kk]), xytext=(dx, dy), textcoords="offset points",
                   fontsize=9, color=INK, ha=ha)
    _save(fig, "lattice")


def regime(plt):
    f = ROOT / "regime/cpu_m4.json"
    rows = json.loads(f.read_text())["rows"]
    names = {"native": ("BatchNPA interior point", BLUE), "clarabel": ("Clarabel (direct API)", ORANGE),
             "admm": ("BatchNPA ADMM", AQUA), "mosek": ("MOSEK (dual form)", INK3)}
    marks = {"native": "o", "clarabel": "s", "admm": "^", "mosek": "D"}          # not by colour alone
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"wspace": 0.28})
    for key, (label, c) in names.items():
        r = [x for x in rows if x["solver"] == key]
        n = [x["n"] for x in r]
        a.loglog(n, [x["bounds_per_s"] for x in r], "-" + marks[key], color=c, ms=6, mec="white", mew=1, label=label)
        b.loglog(n, [x["excess_median"] for x in r], "-" + marks[key], color=c, ms=6, mec="white", mew=1, label=label)
    for ax in (a, b):
        t = sorted({x["n"] for x in rows})
        ax.set_xticks(t, [str(v) for v in t])
        ax.minorticks_off()
        ax.set_xlabel("moment-matrix size n (3322, levels 1 to 3)")
    a.set(ylabel="certified bounds per second", title="Throughput, all cores of an Apple M4")
    b.set(ylabel="median certified excess (relative)", title="Tightness of the certified bound")
    a.legend(loc="lower left", fontsize=9)
    _save(fig, "regime")


def round2(plt):
    """Paired throughput (bench.duel) and time per million certified quantum values (bench.atlas)."""
    rows = json.loads((ROOT / "round2/duel_cpu_m4.json").read_text())["rows"]
    rounds = json.loads((ROOT / "round2/atlas_rounds.json").read_text())
    n = [{"1": 7, "1+AB": 16, "2": 28, "1+AB+AAB+ABB": 52, "3": 88}[r["level"]] for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"wspace": 0.42})
    for key, label, c, m in (("native", "BatchNPA", BLUE, "o"), ("baseline", "BatchNPA, first kernel", SEQ[1], "s"),
                             ("mosek", "MOSEK (dual form)", INK3, "D")):
        a.loglog(n, [r["bounds_per_s"][key] for r in rows], "-" + m, color=c, ms=6, mec="white", mew=1, label=label)
    for x, r in zip(n, rows):
        a.annotate(f"{np.median(r['native_over']['mosek']):.1f}x", (x, r["bounds_per_s"]["native"]), xytext=(3, 6),
                   textcoords="offset points", fontsize=9)
    a.set_xticks(n, [str(v) for v in n])
    a.minorticks_off()
    a.set(xlabel="moment-matrix size n", ylabel="certified bounds per second",
          title="Throughput, and factor over MOSEK", ylim=(40, 4e5))
    a.legend(loc="lower left", fontsize=9)
    fam = [("mixed0.25", "correlators +\n0.25 marginals"), ("mixed1.0", "correlators +\nmarginals"), ("full", "full table")]
    for i, (k, _) in enumerate(fam):
        for key, dy, c, left in (("round1_schedule_and_kernel_s", -0.19, SEQ[1], "open_round1"), ("round2_s", 0.19, BLUE, "open_round2")):
            t = float(np.median(rounds[k][key]))
            b.barh(i + dy, t, 0.34, color=c, label={-0.19: "first version", 0.19: "now"}[dy] if i == 0 else None)
            b.annotate(f"{t:.1f} s, {int(np.median(rounds[k][left]))} open", (t, i + dy), xytext=(4, 0), textcoords="offset points",
                       va="center", fontsize=9)
    b.set_yticks(range(3), [x for _, x in fam])
    b.invert_yaxis()
    b.grid(axis="y", visible=False)
    b.set(xlabel="seconds", xlim=(0, 92), title="One million certified quantum values")
    b.legend(loc="lower right", fontsize=9)
    _save(fig, "round2")


def qubits(plt):
    """I3322 against the efficiency of one detector (bench.threshold --curve) and the census of bench.dimension."""
    r = json.loads((ROOT / "round3/threshold/curve.json").read_text())["rows"]
    eta = np.array([x["eta"] for x in r])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"wspace": 0.3})
    for key, label, c in (("dimension_3", "qutrits", ORANGE), ("dimension_2", "qubits", BLUE)):
        v = np.array([x[key] for x in r])
        k = v > 1e-9
        a.semilogy(eta[k], v[k], "-", color=c, label=label)
    a.axvline(3 / 7, color=INK2, lw=1.5, ls=(0, (6, 4)))
    a.annotate("3/7: proven\nlimit for qubits", (3 / 7, 1e-6), xytext=(-6, 0), textcoords="offset points", ha="right", color=INK2, fontsize=9)
    a.set(xlabel="efficiency of Bob's detector", ylabel="best violation of I3322 found", ylim=(1e-9, 0.3), xlim=(1 / 3, 0.65),
          title="Qubits need more than 3/7")
    a.legend(loc="lower right", fontsize=9)
    d = list(csv.DictReader(open(ROOT / "round3/dimension/main.csv")))
    lo = np.array([(float(x["quantum_lower"]) - float(x["qubit_upper"])) / float(x["range"]) for x in d])
    yes, tie = np.array([x["claim"] == "YES" for x in d]), np.array([x["qubits_exactly_classical"] == "1" for x in d])
    edge = np.logspace(-4, -2, 17)
    b.hist([100 * lo[yes & tie], 100 * lo[yes & ~tie]], bins=100 * edge, stacked=True, color=[ORANGE, BLUE], ec="white", lw=1,
           label=["qubits reach exactly the classical value", "qubits beat it, but not enough"])
    b.set_xscale("log")
    b.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    b.set(xlabel="certified gap to the best two-qubit value, % of the range", ylabel="inequalities", title=f"{int(yes.sum())} of 3,000,000 need more than qubits")
    b.legend(loc="upper right", fontsize=9)
    b.set_ylim(0, 1.35 * b.get_ylim()[1])
    _save(fig, "qubits")


def detector(plt):
    """Best efficiencies found by bench.detector against what docs/detector_limits.md proves, and the tree shapes."""
    rows = [json.loads(x) for x in (ROOT / "round4/detector/curve.jsonl").read_text().splitlines()]
    best = {}
    for r in rows:
        best[r["t"]] = max(best.get(r["t"], 0), r["best"])
    t = np.array(sorted(best))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.1), gridspec_kw={"wspace": 0.28, "width_ratios": [1.25, 1]})
    x = np.linspace(1e-4, 1, 600)
    r = (1 - x * x) / (1 + x * x)
    with np.errstate(divide="ignore", invalid="ignore"):
        full = np.where(r > 1e-6, 1 + (1 - r * r) / r * np.arctanh(r), 2)
    proven = (1 - r) / (full - r)
    a.fill_between(x, 0, proven, color=SEQ[0], lw=0)
    a.plot(x, proven, color=BLUE, label="proven: nothing is violated below")
    a.plot(t, [1 / best[q] for q in t], "-o", color=ORANGE, ms=5, mec="white", mew=1, label="best violation found, up to 5 x 5 settings")
    a.axhline(3 / 7, color=INK2, lw=1.5, ls=(0, (6, 4)))
    a.annotate("3/7", (1, 3 / 7), xytext=(4, 0), textcoords="offset points", va="center", color=INK2, fontsize=9)
    a.plot([0], [2 / 5], "s", color=AQUA, ms=8, mec="white", mew=1, clip_on=False, zorder=5)
    a.annotate("2/5: proven for\nall inequalities as t \u2192 0", (0, 2 / 5), xytext=(9, -4), textcoords="offset points", va="top", color=INK2, fontsize=9)
    a.set(xlabel="entanglement t of the state |00> + t|11>", ylabel="efficiency of Bob's detector", xlim=(0, 1), ylim=(0, 0.8), title="Every Bell inequality, two qubits")
    a.legend(loc="upper left", fontsize=9)
    last = {}
    for q in map(json.loads, (ROOT / "round4/detector/trees.jsonl").read_text().splitlines()):
        if q["dimension"] == 2 and not q["complex"]:
            last[q["settings"]] = [w["value"] for w in q["rows"]]
    for n, v in sorted(last.items()):
        v = np.sort(v)
        b.plot(n + 0.33 * np.linspace(-1, 1, len(v)) * (len(v) > 1), v, "o", color=BLUE, ms=6, mec="white", mew=1)
        b.annotate(str(len(v)), (n, 0.56), ha="center", color=INK2, fontsize=9)
    b.axhline(7 / 3, color=INK2, lw=1.5, ls=(0, (6, 4)))
    b.annotate("7/3: proven for every tree", (8.4, 7 / 3), xytext=(0, 5), textcoords="offset points", ha="right", color=INK2, fontsize=9)
    b.annotate("number of shapes:", (2.45, 0.68), ha="left", color=INK2, fontsize=9)
    b.set(xlabel="settings N (leaves of the tree)", ylabel="largest 1/efficiency found", ylim=(0.5, 2.6), xlim=(2.4, 8.6), xticks=range(3, 9), title="Tree inequalities with all settings in use")
    _save(fig, "detector")


def validation(plt):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, key, title in ((axes[0], "native", "Interior point"), (axes[1], "admm", "ADMM")):
        r = list(csv.DictReader(open(ROOT / f"validation/instances_{key}.csv")))
        k = np.array([int(x["k"]) for x in r])
        e = np.maximum(np.array([float(x["error"]) for x in r]), 1e-11)
        j = np.random.default_rng(0).uniform(-0.3, 0.3, len(k))
        ax.semilogy(k + j, e, "o", color=BLUE, ms=3.5, alpha=0.45, mew=0)
        med = [np.median(e[k == q]) for q in range(22)]
        ax.semilogy(range(22), med, "-", color=INK, lw=1.5, label="median")
        ax.axhline(1e-6, color=INK2, lw=1.5, ls=(0, (6, 4)))
        ax.set(xlabel="extra moments k", title=title, xticks=range(0, 22, 3))
    axes[0].set_ylabel("worst-case error against\nthe standalone solve")
    axes[0].plot([], [], color=INK2, lw=1.5, ls=(0, (6, 4)), label="gate for the overall median, 1e-6")
    axes[0].plot([], [], "o", color=BLUE, ms=5, label="one of 1,200 masked instances")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, -0.1))
    _save(fig, "validation")


def atlas(plt):
    fam = [("mixed0.25", "correlators + 0.25 marginals", BLUE), ("mixed1.0", "correlators + 1.0 marginals", ORANGE),
           ("full", "full probability table", AQUA)]
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for key, label, c in fam:
        d = json.loads((ROOT / f"atlas/{key}_n16384.json").read_text())
        full = [r for r in d["curve"] if r["n"] == d["curve"][0]["n"]]      # drop the remainder chunk
        x = [r["start"] + r["n"] for r in full]
        ax.plot(x, [100 * r["walls"] / r["n"] for r in full], "-o", color=c, ms=5, mec="white",
                mew=1, label=label)
    ax.axhline(20, color=INK2, lw=1.5, ls=(0, (6, 4)))
    ax.annotate("go / no-go line: 20 %", (16384, 20), xytext=(0, -13), ha="right", textcoords="offset points",
                fontsize=9, color=INK2)
    ax.annotate("first chunk: no-signalling and\nTsirelson walls only", (1034, 26), xytext=(14, -2),
                textcoords="offset points", fontsize=9, color=INK2, va="center")
    ax.set(xlabel="instances processed", ylabel="settled without any SDP (%)", ylim=(0, 100),
           title="Certificate reuse in the 3322 atlas")
    ax.legend(loc="center right", fontsize=9, bbox_to_anchor=(1, 0.42))
    _save(fig, "atlas_reuse")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    for f in (lattice, regime, round2, qubits, detector, validation, atlas):
        try:
            f(plt)
            print("ok", f.__name__)
        except FileNotFoundError as e:
            print("skipped", f.__name__, "-", e.filename)


if __name__ == "__main__":
    main()
