import numpy as np, warnings, itertools, sys; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
from batchnpa.builder import I3322_SCENARIO as sc, build_moment_structure, objective_matrices, deterministic_points
from batchnpa.builder.objectives import _cg_index
from batchnpa.solvers.reference import solve_one, solver_kwargs
TERMS=[("AB",0,0,1),("AB",0,1,1),("AB",1,0,1),("AB",1,1,1),("AB",0,2,-1),("AB",1,2,1),("AB",2,0,-1),("AB",2,1,1),("A",1,None,-1),("B",0,None,-1),("B",1,None,-2)]
def vec(signs):
    iA,iB,iAB=_cg_index(sc); g=np.zeros(sc.n_cg)
    for (k,x,y,c),s in zip(TERMS,signs):
        c=c*s
        if k=="AB": g[iAB(x,y,0,0)]+=c
        elif k=="A": g[iA(x,0)]+=c
        else: g[iB(x,0)]+=c
    return g
L2=None
def job(signs):
    global L2
    if L2 is None: L2=build_moment_structure(sc,"2")
    g=vec(signs); C,off=objective_matrices(L2,g[None])
    return signs, solve_one(L2,C[0],float(off[0]),"MOSEK",**solver_kwargs("MOSEK",1,1e-9))[0], (deterministic_points(sc)@g).max()
if __name__=="__main__":
    pats=list(itertools.product([1,-1],repeat=11))
    with ProcessPoolExecutor(6) as ex: res=list(ex.map(job,pats,chunksize=32))
    hits=[r for r in res if abs(r[1]-0.25102173)<5e-6]
    print("patterns",len(res),"hits",len(hits))
    for s,v,lb in hits: print(s,f"{v:.8f}","local",lb)
    near=sorted(res,key=lambda r:abs(r[1]-0.25102173))[:5]
    for s,v,lb in near: print("near",s,f"{v:.8f}","local",lb)
