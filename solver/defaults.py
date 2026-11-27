"""Every user-adjustable default. Edit here to change a default for every call; pass the argument to change it
for one call (as in d-rum's solver/defaults.py)."""
import os

# numba compiles the CPU kernels on their first use in each process (about 6 s here, again in every worker
# process). With the cache on, the machine code is saved next to the sources (__pycache__/*.nbi, *.nbc) and later
# processes load it instead. numba compiles again when a kernel's source file changes, when numba is upgraded, or
# on another CPU; no kernel calls a kernel of another file or reads another file's globals, so that check covers
# every kernel. SARP_RUM_NUMBA_CACHE=0 in the environment turns the cache off. (The GPU kernels are CuPy's.)
NUMBA_CACHE = os.environ.get("SARP_RUM_NUMBA_CACHE", "1") != "0"

ABS_TOL = 1e-5          # stop when ub - lb <= ABS_TOL ...
REL_TOL = 1e-4          # ... or when (ub - lb) / lb <= REL_TOL
MAX_TIME = 3600.0       # seconds, setup included
SEED = 0
MASTER = "simplex"      # "simplex" (the KS polytope, the note's unit flow), "cone" (KS's J_N)

# the settings each method accepts (method_args); any other name is an error
METHOD_ARGS = {
    "flow_cg": {"device": "auto",       # "gpu", "cpu", or "auto": the GPU when one is usable, except where the CPU
                                        # prices faster (AUTO["sparse_gpu_min_arcs"], AUTO["dense_gpu_min_J"])
                "layout": "auto",       # "sparse" (reachable nodes, stored arcs), "dense" (all 2^J subsets), "fly"
                                        # (reachable nodes and edges, arcs found on the fly), "auto"
                "max_iters": 100_000,   # columns
                "zero_tol": None,       # when LB is zero, require UB strictly below this tolerance
                "enter_only": False,    # True: only the priced type enters the master (no scan of the stored
                                        # columns); same certificate (flow_cg/engine.py)
                "init_types": None,     # rational types (rows, one patch per budget, KS order) to start the master
                                        # from, e.g. the columns of a stopped run (since 0.1.5); checked as rational
                },
    "ks_qp": {"max_types": 10_000_000,  # refuse to list more rational types than this
              "qp_backend": "native",   # "native" (active set over all types) or "gurobi" (one Gurobi QP)
              "max_iters": 100_000},
    "ip_cg": {"max_iters": 100_000},
    "flow_qp": {"threads": None,        # Gurobi's Threads parameter
                "max_iters": 1_000},    # columns of the final polish
}

AUTO = {
    "dense_max_J": 30,                  # the dense layout holds V for all 2^J subsets
    "sparse_max_nodes": 5_000_000,      # above this many reachable nodes, or ...
    "sparse_max_arcs": 200_000_000,     # ... this many arcs, the graph is too large to store: dense layout
    "fly_max_nodes": 200_000_000,       # the fly layout: 36 bytes per node on the GPU ...
    "fly_max_edges": 2_000_000_000,     # ... and 5 per edge (at both caps 17.2 GB); beyond them it refuses
    # layout="auto": stored arcs only for sparse graphs; dense ones (many arcs per edge) find them on the fly
    "fly_min_arcs_per_edge": 24,        # every KS data block (10-22 arcs per edge) keeps its stored arcs
    "fly_gpu_min_edges": 1_500_000,     # the fly layout prices on the CPU below this many edges (even at J = 24,
                                        # 1.35M edges; 11x slower than the GPU at 115M and 207M edges)
    # device="auto": where the GPU's pricing call beats one CPU core (analysis/device_rule.py at commit 5ea6c7d)
    "sparse_gpu_min_arcs": 2_000_000,   # stored graphs with fewer arcs price on the CPU: a GPU sweep is one kernel per
                                        # layer, and FES graphs (at most 317,133 arcs) price 5-26x faster on the CPU;
                                        # the GPU is 1.3x slower at 0.9M arcs and 1.3-2.9x faster from 3.7M
    "dense_gpu_min_J": 13,              # dense layouts with fewer budgets price on the CPU (the GPU is 1.5x slower at
                                        # J = 11, even at 12, and 2-21x faster from 13 to 17)
    "master_threads": 12,               # threads of the master's parallel triangular solves (master.PAR_MIN columns
                                        # and more; 0.1.6): they are bound by memory, and on the Ryzen 9 9950X (two
                                        # 8-core dies, DDR5-6000) two backward solves at 7,000 columns take 5.6 ms on
                                        # 12 threads, 6.3 on 16, 7.6 on 32 and 8.3 sequentially. None: all threads
}
