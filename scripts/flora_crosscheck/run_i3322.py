"""Driver for Flora et al.'s code (read-only use): I3322 per their eq. (18) at NPA1 / NPA2."""
import json, sys, warnings
REPO, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, REPO)
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
import numpy as np
from bell.bell_logic import BellScenario, probability_word, compile_moment_matrix_rep, expand_bell_operator
from bell.bell_optimize import build_bell_basis_sets, BellOptimizationObjective, _bell_basis_from_words

sc = BellScenario.symmetric(m=3, d=2)
op = {}
for (x, y), c in {(0,0):1,(0,1):1,(1,0):1,(1,1):1,(0,2):-1,(1,2):1,(2,0):-1,(2,1):1}.items():
    op[probability_word(sc, x, 0, y, 0)] = float(c)
op[sc.alice_projector(1, 0)] = -1.0
op[sc.bob_projector(0, 0)] = -1.0
op[sc.bob_projector(1, 0)] = -2.0

start, adding, final = build_bell_basis_sets(sc, 1, 2)
fmt = sc.format_word
res = {"starting_set": [fmt(w) for w in start], "adding_set": [fmt(w) for w in adding],
       "objective_expanded": {fmt(w): c for w, c in expand_bell_operator(op, sc).items()}}
for tol in (1e-6, 1e-9):
    obj = BellOptimizationObjective(sc, start, adding, op, sense="max", mosek_tol=tol)
    res[f"NPA1_tol{tol:g}"] = -obj(np.zeros(len(adding), int))
    res[f"NPA2_tol{tol:g}"] = -obj(np.ones(len(adding), int))
# the NPA2 moment matrix as their code builds it: basis order and label count
rep = compile_moment_matrix_rep(_bell_basis_from_words(sc, start + adding))
res["NPA2_basis_order"] = [fmt(w) for w in rep.basis]
res["NPA2_n_labels"] = len(rep.labels)
res["NPA2_label_idx"] = rep.label_idx.tolist()
json.dump(res, open(OUT, "w"), indent=1)
for k, v in res.items():
    if not k.endswith("label_idx"):
        print(k, v)
