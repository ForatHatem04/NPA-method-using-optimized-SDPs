"""One backend of bench.duel in a process of its own.

Runs as a plain script with PYTHONPATH set to the checkout under test, so the same file times the current
kernel and an older one. Commands arrive as JSON lines on stdin, answers leave as JSON lines on stdout. The
clock of a run starts with the CG coefficients in memory and stops with the certified bounds in memory: the
conversion of the objectives, dispatch, solving, retries and certificates are inside, for every backend.
"""
import json
import os
import sys
import time


def structure(level):
    from batchnpa.builder import I3322_SCENARIO, build_moment_structure
    return build_moment_structure(I3322_SCENARIO, level)


def bounds(ms, C, off, Y, workers):
    try:
        from batchnpa.certify import certified_upper
    except ImportError:                                    # checkouts before the native certificate
        from batchnpa.certify import certify_batch
        return certify_batch(ms, C, off, Y, workers=workers, chunk=64)["bound"]
    return certified_upper(ms, C, off, Y, workers=workers)


class Native:
    def __init__(self, level, cores, tol):
        from batchnpa.solvers.ipm_native import NativeIPM
        self.ms, self.cores = structure(level), cores
        self.s = NativeIPM(self.ms, tol, threads=cores)

    def run(self, cg):
        import numpy as np
        from batchnpa.builder import objective_matrices
        out, size = np.empty(len(cg)), max(self.cores, 2 ** 26 // self.ms.n ** 2)      # at most 0.5 GB per array
        for s in range(0, len(cg), size):
            C, off = objective_matrices(self.ms, cg[s:s + size])
            out[s:s + size] = bounds(self.ms, C, off, self.s.solve(C, off).Y, self.cores)
        return out


_P = {}


def pool_init(level, tol, threads):
    from batchnpa.bench import solvers
    solvers._init("mosek", level, tol)
    _P["ms"], _P["f"], _P["B"] = solvers._B["ms"], solvers._mosek, solvers._B
    if threads != 1:
        import mosek

        def more(ms, w, f=solvers._mosek):
            if "task" in solvers._B:
                solvers._B["task"].putintparam(mosek.iparam.num_threads, threads)
            return f(ms, w)
        _P["f"] = more


def pool_work(cg):
    import numpy as np
    from batchnpa.builder import objective_matrices
    from batchnpa.builder.objectives import cg_group_map
    ms = _P["ms"]
    if "map" not in _P:
        _P["map"] = cg_group_map(ms)
    C, off = objective_matrices(ms, cg)
    Y = np.stack([_P["f"](ms, w) for w in cg @ _P["map"]])
    return bounds(ms, C, off, Y, 1)


class Mosek:
    """Dual form, one persistent task per process; ``threads`` solver threads in each of them."""

    def __init__(self, level, cores, tol, threads=1):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        self.procs = max(1, cores // threads)
        self.ex = ProcessPoolExecutor(self.procs, mp_context=mp.get_context("spawn"), initializer=pool_init,
                                      initargs=(level, tol, threads))

    def run(self, cg):
        import numpy as np
        size = max(1, min(256, len(cg) // (12 * self.procs)))
        return np.concatenate(list(self.ex.map(pool_work, [cg[s:s + size] for s in range(0, len(cg), size)])))


def main():
    import numpy as np
    solver, data = {}, {}
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        c = json.loads(line)
        if c["do"] == "stop":
            break
        if c["do"] == "load":
            t = time.perf_counter()
            solver = {"native": Native, "mosek": Mosek}[c["kind"]](c["level"], c["cores"], c["tol"], *c.get("extra", []))
            data["cg"] = np.tile(np.load(c["cg"]), (c["repeat"], 1))
            solver.run(data["cg"][:max(64, 4 * c["cores"])])                  # models built, code loaded
            print(json.dumps({"cold_start_s": time.perf_counter() - t}), flush=True)
        else:
            t = time.perf_counter()
            up = solver.run(data["cg"])
            t = time.perf_counter() - t
            if c.get("save"):
                np.save(c["save"], up)
            print(json.dumps({"wall_s": t}), flush=True)


if __name__ == "__main__":
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    main()
