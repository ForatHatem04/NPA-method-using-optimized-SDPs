"""Flora et al.'s code (unmodified, read-only import): (4,4,2,2) I3422 liftings at NPA1/NPA2."""
import json, sys, warnings
REPO, INQ, OUT = sys.argv[1:4]
sys.path.insert(0, REPO); sys.stdout.reconfigure(encoding="utf-8"); warnings.filterwarnings("ignore")
import numpy as np
from bell.bell_logic import BellScenario, probability_word, compile_moment_matrix_rep
from bell.bell_optimize import build_bell_basis_sets, BellOptimizationObjective, _bell_basis_from_words
sc = BellScenario.symmetric(m=4, d=2)
start, adding, final = build_bell_basis_sets(sc, 1, 2)
fmt = sc.format_word
res = {"starting_set": [fmt(w) for w in start], "adding_set": [fmt(w) for w in adding]}
rep = compile_moment_matrix_rep(_bell_basis_from_words(sc, start + adding))
res["NPA2_basis_order"] = [fmt(w) for w in rep.basis]; res["NPA2_label_idx"] = rep.label_idx.tolist()
for name, q in json.load(open(INQ)).items():
    if name == "source": continue
    op = {}
    for x, row in enumerate(q["d"]):
        for y, v in enumerate(row):
            if v: op[probability_word(sc, x, 0, y, 0)] = float(v)
    for x, v in enumerate(q["c"]):
        if v: op[sc.alice_projector(x, 0)] = float(v)
    for y, v in enumerate(q["e"]):
        if v: op[sc.bob_projector(y, 0)] = float(v)
    for tol in (1e-6, 1e-9):
        o = BellOptimizationObjective(sc, start, adding, op, sense="max", mosek_tol=tol)
        res[f"{name}_NPA1_tol{tol:g}"] = -o(np.zeros(len(adding), int))
        res[f"{name}_NPA2_tol{tol:g}"] = -o(np.ones(len(adding), int))
json.dump(res, open(OUT, "w"), indent=1)
print("adding set size", len(adding), "| basis", len(rep.basis), "| labels", len(rep.labels))
for k, v in res.items():
    if "NPA" in k and "basis" not in k and "label" not in k: print(k, f"{v:.10f}")
