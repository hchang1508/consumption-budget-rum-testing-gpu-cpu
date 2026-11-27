"""SARP-RUM distance solvers: the SarpRUM class (modelled on d-rum-testing-gpu's solver/rum_solver.py).

    from solver import Instance, SarpRUM
    rum = SarpRUM(Instance(prices, pihat, spending=m))   # patches are built once, in Instance
    res = rum.calculate_distance()               # flow_cg, simplex master, abs 1e-5 / rel 1e-4, 1 h
    res = rum.calculate_distance(method="ks_qp", master="cone", rel_tol=1e-6)
    res = rum.calculate_distance(method="flow_cg", method_args={"device": "cpu"})
    res.exit_flag, res.distance, res.lb, res.ub, res.eta, res.types, res.weights
    print(res)

Every method returns a certified bracket lb <= dist <= ub, dist = min over the master's set of |eta - pihat|_W
(W = diag(omega), the identity by default). ub is the distance of an exactly feasible mixture of rational types;
lb comes from an exact pricing value (Frank-Wolfe, or the polar-cone bound for master="cone").

    method     what it does                                                       runs on
    flow_cg    column generation over rational types; pricing = longest path      GPU (CuPy) or CPU (numba);
               through the multi-arc graph (sparse, dense or fly layout)            master on the CPU
    ks_qp      Kitamura and Stoye (2018): list every rational type, then the      CPU (optional Gurobi)
               one QP over all of them
    ip_cg      Smeulders, Cherchye and De Rock (2021): column generation with     CPU (HiGHS)
               their integer-program pricing
    flow_qp    the multi-arc flow QP in Gurobi, certified by the same loop        CPU + Gurobi
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import defaults as D
from . import machine
from .flow_cg import pricing as PR
from .flow_cg.engine import Run, column_generation
from .graph import FlyGraph, SparseGraph, TooDense, all_subsets_reachable, arcs_per_edge
from .instance import Instance, InputError
from .master import MASTERS
from .other_pricers import EnumPricer, IPPricer
from .types import enumerate_types

METHODS = ("flow_cg", "ks_qp", "ip_cg", "flow_qp")
STATUS = {3: "both tolerances met", 1: "abs_tol met", 2: "rel_tol met", 0: "max_time reached",
          -1: "iteration limit", -2: "stalled", -3: "out of memory", -4: "interrupted", -5: "solver error"}


@dataclass
class Result:
    exit_flag: int
    status: str
    message: str
    distance: float
    lb: float
    ub: float
    abs_gap: float
    rel_gap: float
    met_abs: bool
    met_rel: bool
    method: str
    auto_reason: str
    master: str
    method_args: dict
    iterations: int
    iteration_unit: str
    time: float
    time_setup: float
    time_solve: float
    seed: int
    machine: str
    eta: np.ndarray = field(repr=False)
    labels: list = field(repr=False)
    types: list = field(repr=False)
    weights: np.ndarray = field(repr=False)
    trace: list = field(repr=False)
    info: dict = field(repr=False)

    def __str__(self):
        keys = ["exit_flag", "status", "message", "distance", "lb", "ub", "abs_gap", "rel_gap", "met_abs",
                "met_rel", "method", "auto_reason", "master", "method_args", "iterations", "iteration_unit", "time",
                "time_setup", "time_solve", "seed", "machine"]
        lines = [f"{k:15s} {getattr(self, k)}" for k in keys]
        lines.append(f"{'types':15s} {len(self.types)} with weight > 0")
        lines.append(f"{'info':15s} {self.info}")
        return "\n".join(lines)

    def to_dict(self):
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["eta"] = [float(v) for v in self.eta] if self.eta is not None else None
        d["weights"] = [float(v) for v in self.weights] if self.weights is not None else None
        d["trace"] = [list(map(float, r)) for r in self.trace]
        return d


class SarpRUM:
    def __init__(self, instance=None, prices=None, pihat=None, **kw):
        self.inst = instance if instance is not None else Instance(prices, pihat, **kw)
        self._sparse = None
        self._sparse_err = None
        self._fly = None
        self._fly_err = None
        self._density = None
        self._cache = {}

    # ------------------------------------------------------------------ the geometry, built once
    def sparse_graph(self):
        if self._sparse is None and self._sparse_err is None and self.inst.wide:
            self._sparse_err = "the stored layout takes one-word masks (at most 63 budgets)"
        if self._sparse is None and self._sparse_err is None:
            inst = self.inst
            try:
                self._sparse = SparseGraph(inst.masks, inst.offs, inst.J, D.AUTO["sparse_max_nodes"],
                                           D.AUTO["sparse_max_arcs"])
            except TooDense as e:
                self._sparse_err = str(e)
        return self._sparse

    def fly_graph(self):
        """The reachable nodes and their edges, no arcs (the fly layout, since 0.1.3); None if beyond its caps."""
        if self._fly is None and self._fly_err is None:
            inst = self.inst
            try:
                self._fly = FlyGraph(inst.masks, inst.offs, inst.J, D.AUTO["fly_max_nodes"], D.AUTO["fly_max_edges"])
            except TooDense as e:
                self._fly_err = str(e)
        return self._fly

    def density(self):
        """Arcs per edge of the reachable graph (exact up to 20,000 edges, else sampled); None if beyond the caps."""
        if self._density is None and self.fly_graph() is not None:
            self._density = arcs_per_edge(self.fly_graph(), self.inst.masks, self.inst.offs)
        return self._density

    def _init_types(self, types):
        """method_args["init_types"] (flow_cg, since 0.1.5): rows of patch indices, one patch per budget, each a
        rational type (its budgets can be ordered so that every chosen patch's mask lies before it)."""
        if types is None:
            return None
        inst = self.inst
        T = np.asarray(types, dtype=np.int64)
        if T.ndim != 2 or T.shape[1] != inst.J or T.shape[0] == 0:
            raise InputError(f"init_types must be rows of {inst.J} patch indices, one patch per budget")
        T = np.sort(T, axis=1)
        if not np.array_equal(np.searchsorted(inst.offs, T, side="right") - 1,
                              np.broadcast_to(np.arange(inst.J), T.shape)):
            raise InputError("init_types: every row needs exactly one patch of each budget (KS order indices)")
        words = inst.masks if inst.masks.ndim == 2 else inst.masks.reshape(-1, 1)
        for r in T:
            need = [int(words[q, 0]) | (int(words[q, 1]) << 64 if words.shape[1] > 1 else 0) for q in r]
            placed, left = 0, set(range(inst.J))
            while left:
                ready = [j for j in left if need[j] & ~placed == 0]
                if not ready:
                    raise InputError("init_types: a row is not a rational type (its revealed preferences cycle)")
                for j in ready:
                    placed |= 1 << j
                    left.discard(j)
        return [r.copy() for r in T]

    def _pricer(self, kind):
        if kind not in self._cache:
            inst = self.inst
            if kind == "sparse_cpu":
                self._cache[kind] = PR.SparseCPU(self.sparse_graph())
            elif kind == "sparse_gpu":
                self._cache[kind] = PR.SparseGPU(self.sparse_graph())
            elif kind == "fly_cpu":
                self._cache[kind] = PR.FlyCPU(self.fly_graph(), inst.masks, inst.offs)
            elif kind == "fly_gpu":
                self._cache[kind] = PR.FlyGPU(self.fly_graph(), inst.masks, inst.offs)
            elif kind == "dense_cpu":
                self._cache[kind] = PR.DenseCPU(inst.masks, inst.offs, inst.J)
            elif kind == "dense_gpu":
                self._cache[kind] = PR.DenseGPU(inst.masks, inst.offs, inst.J)
            elif kind == "enum":
                self._cache[kind] = EnumPricer(enumerate_types(inst.masks, inst.offs, inst.J,
                                                               self._args["max_types"]))
            elif kind == "ip":
                self._cache[kind] = IPPricer(inst.masks, inst.offs, inst.J)
        return self._cache[kind]

    # ------------------------------------------------------------------ planning (raises before solving)
    def _plan(self, method, args):
        inst = self.inst
        reason = ""
        if method is None:
            method = "flow_cg"
            reason = "flow_cg: the default method"
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}; got {method!r}")
        allowed = D.METHOD_ARGS[method]
        bad = [k for k in args if k not in allowed]
        if bad:
            raise ValueError(f"{method} takes method_args {sorted(allowed)}; unknown: {bad}")
        a = dict(allowed)
        a.update(args)
        if inst.wide and method in ("ks_qp", "flow_qp"):
            raise RuntimeError(f"{method} takes one-word masks (at most 63 budgets); with {inst.J} budgets use flow_cg "
                               f"or ip_cg")
        if method == "flow_cg":
            dev = a["device"]
            if dev not in ("gpu", "cpu", "auto"):
                raise ValueError('device must be "gpu", "cpu" or "auto"')
            if dev == "gpu" and not machine.gpu():
                raise RuntimeError("device='gpu' but no usable NVIDIA GPU with CuPy was found")
            lay = a["layout"]
            if lay not in ("auto", "sparse", "dense", "fly"):
                raise ValueError('layout must be "sparse", "dense", "fly" or "auto"')
            if lay == "auto":
                if (not inst.wide and inst.J <= D.AUTO["dense_max_J"]
                        and all_subsets_reachable(inst.masks, inst.offs, inst.J)):
                    lay = "dense"
                elif self.fly_graph() is not None:
                    fg, dens = self.fly_graph(), self.density()
                    small = fg.n_nodes <= D.AUTO["sparse_max_nodes"] and dens * fg.n_edges <= D.AUTO["sparse_max_arcs"]
                    if dens < D.AUTO["fly_min_arcs_per_edge"] and small and self.sparse_graph() is not None:
                        lay = "sparse"
                    else:
                        lay = "fly"
                        why_lay = (f"{dens:.0f} arcs per edge, at least {D.AUTO['fly_min_arcs_per_edge']}"
                                   if dens >= D.AUTO["fly_min_arcs_per_edge"] else
                                   f"too large to store ({self._sparse_err or 'beyond the sparse caps'})")
                        reason = (reason + "; " if reason else "") + (
                            f"the reachable graph is dense or large ({why_lay}): its nodes and edges, the arcs found "
                            f"on the fly")
                elif inst.J <= D.AUTO["dense_max_J"] and not inst.wide:
                    lay = "dense"
                else:
                    raise RuntimeError(f"the reachable graph is too large for the fly layout ({self._fly_err}) and "
                                       f"J = {inst.J} is beyond the dense layout's {D.AUTO['dense_max_J']}")
            if lay == "sparse" and self.sparse_graph() is None:
                raise RuntimeError(f"layout='sparse': {self._sparse_err}")
            if lay == "fly" and self.fly_graph() is None:
                raise RuntimeError(f"layout='fly': {self._fly_err}")
            if lay == "dense" and inst.J > D.AUTO["dense_max_J"]:
                raise RuntimeError(f"layout='dense' holds at most J = {D.AUTO['dense_max_J']}")
            if lay == "dense" and inst.wide:
                raise RuntimeError("layout='dense' takes one-word masks (wide=None below 64 budgets)")
            why = ""
            if dev == "auto":                  # measured: the Solvers page, section 4
                if not machine.gpu():
                    dev, why = "cpu", " (no usable GPU)"
                elif lay == "sparse" and self.sparse_graph().n_arcs < D.AUTO["sparse_gpu_min_arcs"]:
                    dev = "cpu"
                    why = (f" ({self.sparse_graph().n_arcs:,} stored arcs, fewer than "
                           f"{D.AUTO['sparse_gpu_min_arcs']:,}: a GPU sweep there costs more in kernel launches than "
                           f"a CPU sweep in all)")
                elif lay == "fly" and self.fly_graph().n_edges < D.AUTO["fly_gpu_min_edges"]:
                    dev = "cpu"
                    why = (f" ({self.fly_graph().n_edges:,} edges, fewer than {D.AUTO['fly_gpu_min_edges']:,}: the "
                           f"CPU's threads sweep it as fast)")
                elif lay == "dense" and inst.J < D.AUTO["dense_gpu_min_J"]:
                    dev = "cpu"
                    why = (f" (J = {inst.J}, below {D.AUTO['dense_gpu_min_J']}: at this size the dense sweep is faster "
                           f"on one CPU core)")
                else:
                    dev = "gpu"
            a["device"], a["layout"] = dev, lay
            reason = (reason + "; " if reason else "") + f"{lay} layout on the {dev.upper()}{why}"
        elif method == "flow_qp":
            if not machine.gurobi():
                raise RuntimeError("flow_qp needs Gurobi (gurobipy with a licence); use flow_cg or ks_qp")
            if self.sparse_graph() is None:
                raise RuntimeError(f"flow_qp needs the stored graph: {self._sparse_err}")
        elif method == "ks_qp":
            if a["qp_backend"] not in ("native", "gurobi"):
                raise ValueError('qp_backend must be "native" or "gurobi"')
            if a["qp_backend"] == "gurobi" and not machine.gurobi():
                raise RuntimeError("qp_backend='gurobi' needs Gurobi")
        return method, a, reason

    # ------------------------------------------------------------------ the call
    def calculate_distance(self, abs_tol=None, rel_tol=None, method=None, master=None, method_args=None,
                           max_time=None, pihat=None, order="ks", omega=None, seed=None, verbose=False):
        t0 = time.perf_counter()
        inst = self.inst
        abs_tol = D.ABS_TOL if abs_tol is None else float(abs_tol)
        rel_tol = D.REL_TOL if rel_tol is None else float(rel_tol)
        max_time = D.MAX_TIME if max_time is None else float(max_time)
        master = D.MASTER if master is None else master
        seed = D.SEED if seed is None else int(seed)
        if master not in MASTERS:
            raise ValueError(f"master must be one of {MASTERS}; got {master!r}")
        p = inst.pihat if pihat is None else inst.read_pihat(pihat, order=order)
        if p is None:
            raise InputError("no probabilities: pass pihat to Instance or to calculate_distance")
        w = np.ones(inst.I) if omega is None else np.asarray(omega, np.float64).reshape(-1)
        if w.shape[0] != inst.I or not np.all(np.isfinite(w)) or np.any(w <= 0):
            raise InputError(f"omega must be {inst.I} positive weights (one per patch, KS order)")
        method, args, reason = self._plan(method, dict(method_args or {}))
        self._args = args
        zero_tol = args.get("zero_tol")
        if zero_tol is not None:
            zero_tol = float(zero_tol)
            if not math.isfinite(zero_tol) or zero_tol <= 0.0:
                raise ValueError("zero_tol must be positive and finite")
        init_fc = self._init_types(args.get("init_types")) if method == "flow_cg" else None
        deadline = t0 + max_time
        run = Run()
        self._run = run                        # the run in progress (its best mixture: run.types), for checkpoints
        flag = None
        unit = "columns"
        t_setup = 0.0
        try:
            ts = t0                            # setup: planning, graph, pricer (as d-rum counts it)
            if method == "flow_cg":
                kind = f"{args['layout']}_{args['device']}"
                pricer = self._pricer(kind)
                run.info["pricing"] = pricer.name
                if args["layout"] == "sparse":
                    run.info["graph"] = self.sparse_graph().stats()
                elif args["layout"] == "fly":
                    run.info["graph"] = self.fly_graph().stats()
                else:
                    run.info["graph"] = {"layout": "dense", "nodes": 2 ** inst.J}
                if hasattr(pricer, "bytes"):
                    run.info["gpu_bytes"] = int(pricer.bytes)
                t_setup = time.perf_counter() - ts
                column_generation(pricer, p, w, inst.J, master, abs_tol, rel_tol, deadline, args["max_iters"],
                                  run, t0, init_types=init_fc, verbose=verbose, enter_only=args["enter_only"],
                                  zero_tol=zero_tol)
            elif method == "ks_qp":
                pricer = self._pricer("enum")
                run.info["rational_types"] = int(pricer.types.shape[0])
                t_setup = time.perf_counter() - ts
                init = None
                if args["qp_backend"] == "gurobi":
                    init = self._ks_gurobi(pricer.types, p, w, master, run)
                column_generation(pricer, p, w, inst.J, master, abs_tol, rel_tol, deadline, args["max_iters"], run,
                                  t0, init_types=init, verbose=verbose)
            elif method == "ip_cg":
                pricer = self._pricer("ip")
                run.info["ip_rows"] = pricer.n_rows
                run.info["ip_vars"] = pricer.nv
                t_setup = time.perf_counter() - ts
                column_generation(pricer, p, w, inst.J, master, abs_tol, rel_tol, deadline, args["max_iters"], run,
                                  t0, verbose=verbose)
            else:
                from .flow_qp import decompose, solve_flow_qp
                g = self.sparse_graph()
                run.info["graph"] = g.stats()
                t_setup = time.perf_counter() - ts
                out = solve_flow_qp(g, p, w, master, args["threads"], deadline - time.perf_counter())
                paths = decompose(g, out["f"])
                run.info.update({"gurobi_distance": out["gurobi_distance"], "gurobi_status": out["status"],
                                 "qp_vars": out["vars"], "qp_rows": out["rows"], "paths": len(paths)})
                unit = "columns after the QP"
                column_generation(self._pricer("sparse_cpu"), p, w, inst.J, master, abs_tol, rel_tol, deadline,
                                  args["max_iters"], run, t0, init_types=[r for r, _w in paths], verbose=verbose)
        except KeyboardInterrupt:
            flag, run.message = -4, "interrupted; the bracket is the best found so far"
        except MemoryError as e:
            flag, run.message = -3, f"out of memory: {e}"
        except Exception as e:  # noqa: BLE001 (the bracket found so far is still returned)
            if type(e).__name__ == "OutOfMemoryError":
                flag, run.message = -3, f"out of GPU memory: {e}"
            else:
                flag, run.message = -5, f"{type(e).__name__}: {e}"
        t_all = time.perf_counter() - t0
        lb, ub = float(run.lb), float(run.ub)
        gap = ub - lb if math.isfinite(ub) else float("inf")
        met_abs = ub < zero_tol if zero_tol is not None and lb == 0.0 else gap <= abs_tol
        met_rel = lb > 0 and gap / lb <= rel_tol
        if flag is None:
            if met_abs or met_rel:
                flag = 3 if (met_abs and met_rel) else (1 if met_abs else 2)
            else:
                flag = {"time": 0, "iters": -1, "stalled": -2}.get(run.stop, -2)
        msg = run.message if flag < 0 or not (met_abs or met_rel) else ""
        if flag in (0, -1) and not msg:
            msg = f"stopped with the bracket {gap:.3e} wide"
        types = [[inst.labels[int(r)][1] for r in rows] for rows in run.types]
        return Result(exit_flag=flag, status=STATUS[flag], message=msg, distance=ub, lb=lb, ub=ub, abs_gap=gap,
                      rel_gap=(gap / lb if lb > 0 else float("inf")), met_abs=bool(met_abs), met_rel=bool(met_rel),
                      method=method, auto_reason=reason, master=master, method_args=args,
                      iterations=int(run.iterations), iteration_unit=unit, time=t_all, time_setup=t_setup,
                      time_solve=t_all - t_setup, seed=seed, machine=machine.describe(), eta=run.eta,
                      labels=inst.labels, types=types, weights=run.weights, trace=run.trace, info=run.info)

    def _ks_gurobi(self, types, p, w, master, run):
        """One Gurobi QP over every rational type; its support seeds the certifying loop."""
        import gurobipy as gp
        from gurobipy import GRB
        import scipy.sparse as sp
        H, J = types.shape
        A = sp.coo_matrix((np.ones(H * J), (types.reshape(-1), np.repeat(np.arange(H), J))),
                          shape=(self.inst.I, H)).tocsr()
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        m = gp.Model(env=env)
        m.Params.Crossover = 0                       # an interior point is enough: the loop below certifies
        x = m.addMVar(H, lb=0.0)
        if master == "simplex":
            m.addConstr(x.sum() == 1)
        eta = m.addMVar(self.inst.I, lb=-GRB.INFINITY)
        m.addConstr(A @ x - eta == 0)
        m.setObjective(eta @ sp.diags(w).tocsr() @ eta - 2.0 * (w * p) @ eta + float(w @ (p * p)), GRB.MINIMIZE)
        m.optimize()
        xs = x.X.copy()
        run.info["gurobi_distance"] = float(np.sqrt(max(m.ObjVal, 0.0)))
        m.dispose()
        env.dispose()
        top = np.argsort(-xs)[:self.inst.I + 1]          # an optimal mixture needs at most I + 1 types
        return [np.sort(types[a]) for a in top if xs[a] > 1e-12]
