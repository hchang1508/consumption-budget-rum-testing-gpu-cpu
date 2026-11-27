# solver/: SARP-RUM distance solvers (version 0.0.0.2000)

How far are observed patch probabilities π̂ from the random-utility polytope of consumer budgets (Kitamura and
Stoye 2018)? The `SarpRUM` class answers with a certified bracket `lb ≤ dist ≤ ub` from any of four methods.
The layout, names and conventions follow d-rum-testing-gpu's `solver/`. This repository's
[`docs/solver.html`](../docs/solver.html) documents this solver in the same layout, with a profile of `flow_cg`.

**0.0.0.2000** (from sarp-rum-solver 0.1.6): the large-scale features are removed (the bound layout, swap columns, the
master's compaction, the proof cap, the fly-skip estimate), as is the `cone_le1` master; `spending` is required by
`Instance`.

## One call

```python
from solver import Instance, SarpRUM

inst = Instance(prices, pihat, spending=m)         # J x K prices, J expenditures; pihat labelled, or a KS-order vector
inst = Instance.from_csv("prices.csv", "pihat.csv")   # the prices file has a spending column
rum = SarpRUM(inst)                                # patches and the flow graph are built once per object
res = rum.calculate_distance()                     # flow_cg, simplex master, abs 1e-5 / rel 1e-4, 1 h
res = rum.calculate_distance(method="ks_qp", master="cone")
res = rum.calculate_distance(method="flow_cg", method_args={"device": "cpu"}, pihat=other)  # same prices, other π̂
res.exit_flag, res.distance, res.lb, res.ub, res.eta, res.types, res.weights
print(res)
```

## Input: `Instance(prices, pihat=None, *, spending, order="ks", budgets=None, goods=None, renormalize=False)`

| argument | meaning |
|---|---|
| `prices` | J × K positive prices, one row per budget. |
| `spending` | required: each budget's total expenditure, J positive numbers. Budget j is p_jᵀy = spending_j; the prices are divided by it, so that p_jᵀy = 1. Prices already divided by expenditure: `spending=[1] * J`. |
| `pihat` | `{(budget, label): prob}`, rows `(budget, label, prob)`, or a vector of all patches. A label has J characters: `1` below that budget (affordable at its prices), `0` above, `-` at its own budget. |
| `order` | the order of an unlabelled vector: `"ks"` (default; each budget's labels read left to right, 0 before 1, budgets in row order), `"scd_cpp"` (descending mask), `"mask"` (ascending mask), `"y1"` (two goods, numbered along each line as in the note's examples) |

The prices decide the patches (`patches.py`, the LP tree). The checks: prices positive, at most 127
budgets (a patch's mask is one 64-bit word up to 63 budgets, two from 64: `inst.masks` is I x 2 and `inst.wide`
is True; `wide=True` forces two words below 64), no two budgets with the same normalized prices, labels well formed, every label a patch of its budget, no label twice,
probabilities non-negative and summing to 1 per budget. Patches missing from a labelled input get 0 (reported
in `inst.report`). `Instance.from_shares(prices, [W1, …, WJ], spending=m)` turns household budget shares into frequencies.
Every vector the solver returns (`res.eta`) is in KS order, labelled by `inst.labels`.

## `calculate_distance(abs_tol, rel_tol, method, master, method_args, max_time, pihat, order, omega, seed, verbose)`

| argument | default | meaning |
|---|---|---|
| `abs_tol`, `rel_tol` | 1e-5, 1e-4 | stop when ub − lb ≤ abs_tol or (ub − lb)/lb ≤ rel_tol |
| `method` | `None` = `flow_cg` | one of the four below |
| `master` | `"simplex"` | the set of mixtures: `"simplex"` (weights sum to 1: the KS polytope, the note's unit flow), `"cone"` (any total: KS's J_N as their code computes it) |
| `method_args` | `None` | that method's settings (table below); an unknown name is an error |
| `max_time` | 3600 s | setup included |
| `pihat`, `order` | stored | probabilities for this call only (the patches and the graph are reused) |
| `omega` | identity | positive weights, one per patch (KS order): the diagonal of Ω in ‖η − π̂‖²_Ω |

`Result` fields: `exit_flag`, `status`, `message`, `distance` (= ub), `lb`, `ub`, `abs_gap`, `rel_gap`, `met_abs`,
`met_rel`, `method`, `auto_reason`, `master`, `method_args` (resolved), `iterations`, `iteration_unit`, `time`,
`time_setup`, `time_solve`, `seed`, `machine`, `eta` (the fitted point, KS order), `labels`, `types` (one label per
budget for each type with weight > 0), `weights`, `trace` (iteration, seconds, ub, lb), `info`.

| exit_flag | meaning |
|---|---|
| 3, 1, 2 | both tolerances met, abs_tol met, rel_tol met |
| 0 | max_time reached |
| −1 | the method's iteration limit |
| −2 | stalled: the bracket stopped closing (the message says why) |
| −3, −4, −5 | out of memory, interrupted, solver error |

Problems found before solving raise: bad input (`InputError`), a method that cannot run here (`RuntimeError`),
an unknown `method_args` name (`ValueError`).

## The four methods

| method | what it does | runs on | `method_args` |
|---|---|---|---|
| `flow_cg` | column generation over rational types; pricing is a longest path through the multi-arc graph (d-rum's CGBFQP-GPU with the sum over menus replaced by a max over a budget's patches) | pricing on the GPU (CuPy) or the CPU (numba); master on the CPU | `device` (`"auto"`, `"gpu"`, `"cpu"`), `layout` (`"auto"`, `"sparse"`, `"dense"`), `max_iters` |
| `ks_qp` | Kitamura and Stoye (2018): list every rational type, then the one QP over all of them | CPU (an active set over all types), or one Gurobi QP | `max_types`, `qp_backend` (`"native"`, `"gurobi"`), `max_iters` |
| `ip_cg` | Smeulders, Cherchye and De Rock (2021): column generation with their integer-program pricing (17)–(23) | CPU, HiGHS | `max_iters` |
| `flow_qp` | the multi-arc flow QP of the note (Theorem 2), one variable per arc, in Gurobi | CPU + Gurobi | `threads`, `max_iters` |

Layouts of `flow_cg`: `sparse` stores the nodes reachable from the empty set and their arcs (on FES, J = 25 and
3 goods: 686 nodes of 33.5 million); `dense` keeps a value for all 2^J subsets and finds arcs on the fly (J ≤ 30),
for designs where nearly every subset is reachable; `fly` (since 0.1.3) stores the reachable nodes and their edges,
as `sparse` does, and finds each edge's arcs on the fly, as `dense` does: an arc of edge (U, j) is a patch q of
budget j with `mask[q] & ~U == 0`. That needs 36 bytes per node and 5 per edge on the GPU and nothing per arc, so
graphs with billions of arcs fit. `auto` takes `dense` when every budget has a patch
above all others (and J ≤ 30); otherwise it builds the nodes and edges and measures the graph's density, its arcs
per edge (exact up to 20,000 edges, else from 20,000 sampled), and stores the arcs (`sparse`) only for a sparse
graph that fits: fewer than `AUTO["fly_min_arcs_per_edge"]` = 24 arcs per edge, at most 5,000,000 nodes and
200,000,000 arcs. A dense or large graph gets `fly` (up to `AUTO["fly_max_nodes"]` = 200,000,000 nodes and
`AUTO["fly_max_edges"]` = 2,000,000,000 edges), and beyond those `dense` if J ≤ 30; past that, `auto` refuses
before solving. `method_args={"init_types": rows}` (flow_cg, since 0.1.5)
starts the master from given rational types, e.g. a stopped run's columns. The simplex master's lower bound is the larger of Frank–Wolfe's and, since 0.1.5, ub − g/ub
(g = V_max − u′η). Since 0.1.6 the master's triangular solves run on up to `AUTO["master_threads"]` = 12 threads
from `master.PAR_MIN` = 1,024 columns in use, a column leaves the factor row by row, and the multipliers count only
the patches the stored columns use; each gives the same bits as 0.1.5.
The KS data (10–22 arcs per edge) keep their stored arcs. `device="auto"` then takes the CPU when
there is no usable GPU, when the stored graph has fewer than `AUTO["sparse_gpu_min_arcs"]` = 2,000,000 arcs
(every FES block: a GPU sweep there is mostly kernel launches), or when the dense layout has J below
`AUTO["dense_gpu_min_J"]` = 13, or when the fly layout has fewer than `AUTO["fly_gpu_min_edges"]` = 1,500,000 edges
(the CPU's threads sweep it as fast; at 115 million edges the GPU is 11× faster), and the GPU otherwise (measured by `analysis/device_rule.py`, at commit 5ea6c7d); `result.auto_reason`
says which.

## The bracket

ub is the distance of an exactly feasible mixture: the master's weights cleaned to the constraint, then
η = Σ weights · types. lb comes from the exact pricing value V_max at that point, with u = Ω(π̂ − η):
Frank–Wolfe for `simplex`, √max(ub² − 2(V_max − uᵀη), 0); for `cone`, u − (V_max/J)·1 lies in the polar cone (every type has J ones), so
lb = max(0, ⟨u − (V_max/J)1, π̂⟩) / ‖u − (V_max/J)1‖_{Ω⁻¹}. All pricing is float64. `ip_cg` uses HiGHS's dual
bound; `flow_qp` and `ks_qp` with Gurobi only seed the loop, which certifies as above.

## Files

| file | content |
|---|---|
| `instance.py` | `Instance`: input, labels, KS order, the checks, readers |
| `patches.py` | the LP tree (`lp_tree`: one HiGHS model per budget, since 0.1.4; needs SciPy >= 1.15), and `patches_of_budget` (one `linprog` per node) as its reference |
| `graph.py` | the multi-arc graph: `SparseGraph` (reachable layers, edges, arcs), `FlyGraph` (reachable layers and edges, no arcs), `minimal_masks` |
| `types.py` | every rational type (for `ks_qp`) |
| `master.py` | the masters: simplex (a primal active set with a ratio test; 0.1 used d-rum's rule, which cycled on FES 1975–1999), cone (Lawson–Hanson); `gram_times`, the multipliers from the type rows; the factor's kernels (parallel solves from `PAR_MIN` columns and row-by-row deletes since 0.1.6) |
| `flow_cg/pricing.py` | the six sweeps: sparse / dense / fly × CPU / GPU |
| `flow_cg/engine.py` | the column-generation loop every method shares (the columns' own patch numbering for the multipliers since 0.1.6) |
| `other_pricers.py` | full enumeration (`ks_qp`) and the integer program (`ip_cg`) |
| `flow_qp.py` | the arc-flow QP in Gurobi and its path decomposition |
| `sarp_rum.py` | `SarpRUM`, `Result`, planning and the runners |
| `defaults.py`, `machine.py` | tolerances, method settings, `NUMBA_CACHE`; GPU and Gurobi detection |

The CPU kernels are compiled by numba on first use and saved to `__pycache__` (`NUMBA_CACHE = True` in
`defaults.py`), so later processes load them instead of compiling again; numba recompiles when a kernel's file
changes. `SARP_RUM_NUMBA_CACHE=0` in the environment turns the cache off. The GPU kernels are CuPy's, which
keeps its own cache (`~/.cupy/kernel_cache`).

Tests: `python tests/test_cpu.py` and `python tests/test_gpu.py`.
