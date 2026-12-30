import numpy as np, warnings, itertools; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
from batchnpa.builder import I3322_SCENARIO as sc, build_moment_structure, objective_matrices
from batchnpa.builder.objectives import i3322
from batchnpa.builder.masks import restrict
from batchnpa.solvers.reference import solve_one, solver_kwargs
L2=None
def job(drop):
    global L2
    if L2 is None: L2=build_moment_structure(sc,"2")
    rows=np.array([i for i in range(28) if i not in drop]); ms=restrict(L2,rows)
    C,off=objective_matrices(ms,i3322()[None])
    return drop, solve_one(ms,C[0],float(off[0]),"MOSEK",**solver_kwargs("MOSEK",1,1e-9))[0]
if __name__=="__main__":
    drops=[(i,) for i in range(7,28)]+list(itertools.combinations(range(7,28),2))
    with ProcessPoolExecutor(6) as ex: res=list(ex.map(job,drops,chunksize=8))
    L2=build_moment_structure(sc,"2"); nm=lambda w:" ".join(("A" if p==0 else "B")+str(x) for p,x,a in w)
    for d,v in sorted(res,key=lambda r:abs(r[1]-0.25102173))[:6]:
        print([nm(L2.words[i]) for i in d], f"{v:.8f}", f"diff {v-0.25102173:+.1e}")
