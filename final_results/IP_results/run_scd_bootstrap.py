"""SCD's method on the data set of Numerical1, with a certified bracket: the distance to the random utility model
and Kitamura and Stoye's bootstrap test with 1,000 draws.

  ks3      Numerical1: the KS data 1975-1999, 3 goods (J = 25 budgets, I = 715 patches, N = 26,341 households)

The method is Smeulders, Cherchye and De Rock's (2021) column generation (existing_methods/scd_test.py, the port of
their C++): pricing by their best-insertion heuristic and, only when the heuristic finds no improving type, by
their integer program (Gurobi for CPLEX, relative MIP gap 1e-4); the restricted master over every column kept so
far (Lawson-Hanson on the cone); the bootstrap in one master that starts with no columns and keeps every column for
the later draws, so the draws are solved one after another.

Added to their method, so that the run can be compared with the flow methods:

  a lower bound   Every call of the integer program gives an upper bound Vmax on the best type's score (Gurobi's
                  bound), and with it the polar-cone lower bound on the distance d (solver.flow_cg.engine.lower_bound,
                  the bound the flow methods take from their exact sweep). The heuristic gives no bound, so the lower
                  bound moves only when the integer program runs. It starts at |pi^-|, the norm of pi's negative
                  part, which needs no pricing (every type is a 0/1 vector).
  the stops       Every solve ends at UB - LB <= abs_tol on d (5e-4): J_N's, the tightened solve and each draw. A
                  draw also ends as soon as its comparison with J_N is certain: "below" once UB^2 < LB_N^2 (SCD's
                  upper-bound stop, against J_N's certified lower end), "above" once LB^2 > UB_N^2. SCD's own stops
                  remain: "priced" (the integer program finds no type scoring target + 1e-6) and "repeat".
  a distance of 0 J_N's solve stops at UB - LB <= abs_tol only once its lower bound is positive. While the lower
                  bound is 0 it goes on until UB <= zero_tol (1e-7). If the lower bound is still 0 there (end
                  "zero"), the data are rationalizable to that tolerance: J_N = 0, every J* >= J_N, so p = 1 and
                  the bootstrap (tau, the tightened solve, the draws) is skipped; the record says so. SCD's entry
                  threshold, target + 1e-6, would end such a solve near UB = 1e-6 ("priced"), so while the lower
                  bound is 0 a type enters at target + 1e-12.
  the IP's scale  The objective handed to Gurobi is u / max |u| (late residuals are small against Gurobi's
                  absolute tolerances). Values and bounds are reported in u's units.

A draw whose bracket still overlaps J_N's is undecided; the p-value is reported as [p_lo, p_hi] (undecided draws
counted as below, then as above) and as the comparison of the upper bounds.

The test itself is the flow methods': the cone statistic J = N d^2, tau = sqrt(log n / n) from 1,000 resamples,
1,000 tightening types, draw m = pihat*(m) - pihat + nu_tight. Random streams, so that the draws are the same ones:
scd_test's reference streams ([seed, 1] tau, [seed, 2] the tightening types, [seed, 3] the draws). The heuristic's random orders come from
[seed, 7, ...], a new stream for each solve.

State. Everything finished is kept in state/<cell>/ (the stages, each draw as one line, the columns of both masters,
written again every --ckpt_s seconds during a solve), so a job that hits its time limit is continued by submitting
the same cell again. A continued solve starts its master from the saved columns with the lower bound at |pi^-| and
adds its seconds to those saved. results/<cell>.json is written when all draws are done.

Usage (run_cell.sbatch calls it; from final_results/IP_results/):
  python -u run_scd_bootstrap.py ks3 [--threads=24] [--reps=1000] [--abs_tol=5e-4] [--zero_tol=1e-7] [--seed=0]
         [--ip_time_limit=0] [--ckpt_s=600] [--workers=THREADS] [--tag=]
  --ip_time_limit=S stops one integer program after S seconds (0: none, SCD's): its bound is still used, and its
  incumbent enters if it improves; if it does not, the solve ends as "ip_limit".
  Test options: --tau_reps=N, --tau_types=N.
"""
import json
import math
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # final_results/IP_results/ -> the repository
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis")]

import numpy as np  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402

from existing_methods import scd_test as B  # noqa: E402  (block, pihat_endogenous, tau, tau_types, Pool)
from existing_methods.scd_pricing import best_insertion  # noqa: E402
from solver import __version__, machine  # noqa: E402
from solver.flow_cg.engine import lower_bound  # noqa: E402

pc = time.perf_counter
RC_TOL = B.RC_TOL                # a type enters when its score >= target + 1e-6 (SCD)
ZERO_RC = 1e-12                  # ... + 1e-12 in J_N's solve while its lower bound is 0 (to reach UB <= zero_tol)
KS_DIR = os.path.join(ROOT, "data", "ks_fes")
CELLS = ("ks3",)
ENDS = ("above", "below", "tol", "zero", "priced", "repeat", "ip_limit")


# ---------------------------------------------------------------------------------------------------- pricing
class SCDPricer:
    """SCD's pricing (their Algorithm 3): best insertion over 10 random orders; their integer program (IP_Model2/3:
    one patch per budget, the link rows, no 3-cycles, antisymmetry) only when the heuristic's best type scores below
    target + 1e-6. The model is the one of existing_methods/scd_pricing.py, built with Gurobi's matrix interface
    (the same rows; tests: the same optimum). ip(u) also returns Gurobi's bound."""

    def __init__(self, inst, threads, time_limit=0.0):
        import gurobipy as gp
        from gurobipy import GRB
        self.GRB = GRB
        J, I = inst.J, inst.I
        offs = np.asarray(inst.offs, np.int64)
        self.J, self.I, self.offs = J, I, offs
        words = np.asarray(inst.masks, np.uint64).reshape(I, -1)
        self.below = np.zeros((I, J), np.int8)                       # below[q, l]: patch q lies below budget l
        for l in range(J):
            self.below[:, l] = ((words[:, l // 64] >> np.uint64(l % 64)) & np.uint64(1)).astype(np.int8)
        bud = np.repeat(np.arange(J), np.diff(offs)).astype(np.int64)
        self.below[np.arange(I), bud] = 0
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        m = gp.Model(env=env)
        nv = I + J * J                                               # x (patches), then p[a, b] at I + a J + b
        ub = np.ones(nv)
        ub[I + np.arange(J) * (J + 1)] = 0.0                         # p[a, a] = 0
        v = m.addMVar(nv, vtype=GRB.BINARY, ub=ub)
        m.addMConstr(csr_matrix((np.ones(I), (bud, np.arange(I))), shape=(J, nv)), v, "=", np.ones(J))
        pos, ls = np.nonzero(self.below)                             # a patch of budget i below budget l: l over i
        pair, inv = np.unique(bud[pos] * J + ls, return_inverse=True)
        rows = np.concatenate([inv, np.arange(pair.size)])
        cols = np.concatenate([pos, I + (pair % J) * J + pair // J])
        vals = np.concatenate([np.ones(pos.size), -np.ones(pair.size)])
        m.addMConstr(csr_matrix((vals, (rows, cols)), shape=(pair.size, nv)), v, "<", np.zeros(pair.size))
        r3, c3, k, r4, c4, k4 = [], [], 0, [], [], 0
        p = lambda a, b: I + a * J + b                               # noqa: E731
        for i in range(J):
            for j in range(i + 1, J):
                r4 += [k4, k4]
                c4 += [p(i, j), p(j, i)]
                k4 += 1
                for h in range(j + 1, J):
                    r3 += [k, k, k, k + 1, k + 1, k + 1]
                    c3 += [p(i, j), p(j, h), p(h, i), p(j, i), p(i, h), p(h, j)]
                    k += 2
        m.addMConstr(csr_matrix((np.ones(len(r3)), (r3, c3)), shape=(k, nv)), v, "<", np.full(k, 2.0))
        m.addMConstr(csr_matrix((np.ones(len(r4)), (r4, c4)), shape=(k4, nv)), v, "=", np.ones(k4))
        m.Params.Threads = threads
        m.Params.MIPGap = 1e-4
        if time_limit > 0:
            m.Params.TimeLimit = time_limit
        m.ModelSense = GRB.MAXIMIZE
        m.update()
        self.m, self.v, self.nv = m, v, nv
        self.n_rows, self.nnz = int(m.NumConstrs), int(m.NumNZs)
        self.stats = {"heur_calls": 0, "heur_s": 0.0, "ip_calls": 0, "ip_s": 0.0, "ip_columns": 0, "ip_limits": 0}
        self.rng = np.random.default_rng(0)
        self.limit_hit = False
        best_insertion(np.zeros(I), self.below, offs, np.arange(J, dtype=np.int64)[None, :])       # compile

    def heuristic(self, u):
        t = pc()
        orders = np.stack([self.rng.permutation(self.J) for _ in range(10)]).astype(np.int64)
        v, rows = best_insertion(np.ascontiguousarray(u, dtype=np.float64), self.below, self.offs, orders)
        self.stats["heur_calls"] += 1
        self.stats["heur_s"] += pc() - t
        return float(v), rows

    def ip(self, u):
        """(the incumbent's score, its patch rows, an upper bound on every type's score), all in u's units."""
        t = pc()
        u = np.asarray(u, np.float64)
        s = float(np.abs(u).max()) or 1.0
        c = np.zeros(self.nv)
        c[:self.I] = u / s
        self.v.Obj = c
        self.m.optimize()
        if self.m.SolCount == 0:
            raise RuntimeError(f"the pricing IP found no solution (Gurobi status {self.m.Status})")
        self.limit_hit = self.m.Status != self.GRB.OPTIMAL
        x = self.v.X[:self.I]
        rows = np.array([int(self.offs[j]) + int(np.argmax(x[self.offs[j]:self.offs[j + 1]]))
                         for j in range(self.J)], dtype=np.int64)
        val = float(u[rows].sum())
        bound = max(float(self.m.ObjBound) * s, val)
        self.stats["ip_calls"] += 1
        self.stats["ip_limits"] += int(self.limit_hit)
        self.stats["ip_s"] += pc() - t
        return val, rows, bound

    def price_target(self, u, target, rc=RC_TOL):
        """(score, rows, bound): the heuristic's type when it scores target + rc (bound None: no IP ran), else the
        integer program's with its bound."""
        self.limit_hit = False
        v, rows = self.heuristic(u)
        if v >= target + rc:
            return v, rows, None
        v, rows, bound = self.ip(u)
        if v >= target + rc:
            self.stats["ip_columns"] += 1
        return v, rows, bound


# ---------------------------------------------------------------------------------------------------- one solve
def new_stats():
    return {"s": 0.0, "columns": 0, "heur_calls": 0, "heur_s": 0.0, "ip_calls": 0, "ip_s": 0.0, "ip_columns": 0,
            "ip_limits": 0, "master_s": 0.0}


def cg_scd(pool, pricer, pi, abs_tol, lo=None, hi=None, st=None, ckpt=None, zero_tol=None):
    """SCD's loop (scd_test.cg: their pricing, the master over every kept column) with certified stops on the cone
    distance d. UB^2 is the master's squared distance; LB is the best polar-cone
    bound from the integer programs so far, from |pi^-| on. Ends: "tol" (UB - LB <= abs_tol), "below" (UB^2 < lo),
    "above" (LB^2 > hi), "priced", "repeat", "ip_limit". With zero_tol (J_N's solve), "tol" needs LB > 0; while LB is 0
    the solve goes on until UB <= zero_tol ("zero"). st carries a continued solve's seconds and counts; ckpt(st)
    is called after every column. Returns (UB^2, LB, end, eta, st)."""
    st = dict(st) if st else new_stats()
    base = dict(st)
    t0, p0, m0 = pc(), dict(pricer.stats), pool.t["master"]

    def update():
        st["s"] = base["s"] + pc() - t0
        st["master_s"] = base["master_s"] + pool.t["master"] - m0
        for k in p0:
            st[k] = base[k] + pricer.stats[k] - p0[k]

    pool.set_pi(pi)
    eta = pool.master()
    r = pi - eta
    dist = float(r @ r)
    lb = float(np.linalg.norm(np.minimum(pi, 0.0)))
    end = "above" if hi is not None and lb * lb > hi and (lo is None or dist >= lo) else None

    def closed(ub):
        if zero_tol is not None and lb <= 0.0:
            return "zero" if ub <= zero_tol else None
        return "tol" if ub - lb <= abs_tol else None
    while end is None:
        ub = math.sqrt(dist)
        if lo is not None and dist < lo:
            end = "below"
            break
        end = closed(ub)
        if end:
            break
        target = float(r @ eta)
        rc = ZERO_RC if zero_tol is not None and lb <= 0.0 else RC_TOL
        v, rows, bound = pricer.price_target(r, target, rc)
        if bound is not None:
            lb = max(lb, lower_bound("cone", ub, bound, target, r, pi, pool.w, pool.J))
            if hi is not None and lb * lb > hi:
                end = "above"
                break
            end = closed(ub)
            if end:
                break
        if v < target + rc:
            end = "ip_limit" if pricer.limit_hit else "priced"
            break
        if not pool.add(rows):
            end = "repeat"
            break
        base["columns"] += 1
        st["columns"] = base["columns"]
        eta = pool.master()
        r = pi - eta
        dist = float(r @ r)
        if ckpt is not None:
            update()
            ckpt(st)
    update()
    return dist, lb, end, eta, st


def decide(r, d_N):
    """1 if J* >= J_N is certain, 0 if J* < J_N is certain, None if undecided."""
    lo_N, hi_N = d_N
    if r["end"] == "above" or r["lb"] >= hi_N:
        return 1
    if r["end"] == "below" or r["ub"] < lo_N:
        return 0
    return None


# ---------------------------------------------------------------------------------------------------- state
def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="\n") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)


class PoolFile:
    """A master's columns on disk, with the solve in progress (its name and its seconds and counts so far)."""

    def __init__(self, path, every):
        self.path, self.every, self.last = path, every, time.time()

    def load(self, pool):
        """Add the saved columns to pool; returns {"stage": name, "st": stats} of the solve in progress, or {}."""
        if not os.path.exists(self.path):
            return {}
        with np.load(self.path) as z:
            T, partial = z["T"], json.loads(str(z["partial"]))
        pool.pi = np.zeros(pool.I)
        for rows in T:
            pool.add(rows)
        return partial

    def save(self, pool, stage=None, st=None, force=True):
        if not force and time.time() - self.last < self.every:
            return
        tmp = self.path + ".tmp.npz"
        np.savez(tmp, T=pool.T[:pool.K], partial=json.dumps({"stage": stage, "st": st} if stage else {}))
        os.replace(tmp, self.path)
        self.last = time.time()


def read_draws(path):
    """The finished draws {m: row}; a last line cut off by a kill is dropped (the file is rewritten without it)."""
    done, lines = {}, []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            done[r["m"]] = r
            lines.append(json.dumps(r))
        with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(x + "\n" for x in lines))
        os.replace(path + ".tmp", path)
    if sorted(done) != list(range(len(done))):
        raise RuntimeError(f"{path}: the finished draws are not 0..{len(done) - 1}")
    return done


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


# ---------------------------------------------------------------------------------------------------- the data
def load_cell(cell, seed, reps, workers, cache, budgets, tau_reps, tau_types):
    """The instance, pihat, N, and the cell's random parts as functions: tau() -> (tau, n_min), tight_types() ->
    the tightening types, draws() -> a function m -> pihat*(m)."""
    if cell != "ks3":
        raise ValueError(f"unknown cell {cell!r}")
    inst, hh, med = B.block(KS_DIR, 3, 75, 99)
    pihat = B.pihat_endogenous(hh, med, inst.I_j)
    N = int(sum(sp.shape[0] for _pl, sp, _z in hh))
    meta = {"data": "KS data 1975-1999, 3 goods", "experiment": "Numerical1", "households": N}

    def tau():
        return B.compute_tau(np.random.default_rng([seed, 1]), hh, med, inst.I_j, tau_reps)

    def tight_types():
        return B.tau_types(np.random.default_rng([seed, 2]), inst, tau_types)

    def draws():
        D = B.pihat_draws(np.random.default_rng([seed, 3]), hh, med, inst.I_j, reps)
        return lambda m: D[m]
    return inst, pihat, N, meta, tau, tight_types, draws


# ---------------------------------------------------------------------------------------------------- the run
def run(cell, threads, reps, abs_tol, zero_tol, seed, ip_time_limit, ckpt_s, workers, tag, budgets, tau_reps, tau_types):
    name = cell + tag
    out = os.path.join(HERE, "results", f"{name}.json")
    state = os.path.join(HERE, "state", name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs(state, exist_ok=True)
    if os.path.exists(out):
        print(f"{out} exists: nothing to do", flush=True)
        return
    settings = {"cell": cell, "reps": reps, "abs_tol": abs_tol, "zero_tol": zero_tol, "seed": seed, "ip_time_limit": ip_time_limit,
                "budgets": budgets, "tau_reps": tau_reps, "tau_types": tau_types, "mip_gap": 1e-4}
    stages_path = os.path.join(state, "stages.json")
    stages = json.load(open(stages_path)) if os.path.exists(stages_path) else {"settings": settings}
    if stages["settings"] != settings:
        raise SystemExit(f"{state} holds a run with other settings: {stages['settings']}; use --tag for a new run")
    import gurobipy as gp
    seg = {"job": os.environ.get("SLURM_JOB_ID"), "partition": os.environ.get("SLURM_JOB_PARTITION"),
           "host": socket.gethostname(), "cpu": cpu_model(), "cores": len(os.sched_getaffinity(0)),
           "gurobi_threads": threads, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(state, "segments.jsonl"), "a", newline="\n") as f:
        f.write(json.dumps(seg) + "\n")
    print(json.dumps({"segment": seg, "settings": settings, "solver": __version__,
                      "gurobi": ".".join(map(str, gp.gurobi.version())), "machine": machine.describe()}), flush=True)

    # ---- setup: the instance, pihat, the integer program (every segment builds them; the first one's times are kept)
    t0 = pc()
    B.warmup("cpu")                               # compile the master's numba code before any timed step
    t1 = pc()
    inst, pihat, N, meta, tau_fn, types_fn, draws_fn = load_cell(
        cell, seed, reps, workers, os.path.join(HERE, "patch_cache"), budgets, tau_reps, tau_types)
    t2 = pc()
    pricer = SCDPricer(inst, threads, ip_time_limit)
    t3 = pc()
    setup = {"compile_s": t1 - t0, "instance_pihat_s": t2 - t1, "ip_build_s": t3 - t2, "ip_rows": pricer.n_rows,
             "ip_vars": pricer.nv, "ip_nonzeros": pricer.nnz}
    stages.setdefault("setup", setup)
    print(json.dumps({"instance": dict(meta, J=inst.J, I=inst.I, N=N), "setup": setup}), flush=True)

    def stage(key, pool, pf, pi, stream, zero_tol=None):
        """One of the two solves before the draws (J_N, tightened), continued from the saved columns if it was cut."""
        part = pf.load(pool) if pool.K == 0 else {}
        st = part.get("st") if part.get("stage") == key else None
        pricer.rng = np.random.default_rng([seed, 7, 0, stream])
        d, lb, end, eta, st = cg_scd(pool, pricer, pi, abs_tol, st=st, zero_tol=zero_tol,
                                     ckpt=lambda s: pf.save(pool, key, s, force=False))
        pf.save(pool)
        return {"d": [lb, math.sqrt(d)], "J": [lb * lb * N, d * N], "end": end, **st}, eta

    warm = B.Pool(inst, pricer)                   # J_N and the tightened solve share their columns (SCD)
    wf = PoolFile(os.path.join(state, "pool_warm.npz"), ckpt_s)
    if "J_N" not in stages:
        stages["J_N"], _eta = stage("J_N", warm, wf, pihat, 0, zero_tol)
        write_json(stages_path, stages)
    print(json.dumps({"J_N": stages["J_N"]}), flush=True)
    segs_path = os.path.join(state, "segments.jsonl")
    head = {"experiment": meta["experiment"], "cell": cell, "data": meta["data"],
            "method": "SCD's column generation (best insertion, then their integer program in Gurobi; every column "
                      "kept), with the integer program's bound as a lower bound",
            "target": f"UB - LB <= {abs_tol:g} on d (J_N: once LB > 0; while LB = 0, until UB <= {zero_tol:g}); a "
                      "draw also stops once its comparison with J_N is certain",
            "settings": settings, "solver": __version__, "gurobi": ".".join(map(str, gp.gurobi.version())),
            "gurobi_threads": threads, "J": inst.J, "K": int(inst.K), "I": inst.I, "N": N, "instance": meta,
            "setup": stages["setup"], "d_N": stages["J_N"]["d"], "J_N": stages["J_N"]["J"],
            "J_N_solve": stages["J_N"]}
    if stages["J_N"]["end"] == "zero":            # rationalizable to zero_tol: J_N = 0, so p = 1 without any draw
        segs = [json.loads(x) for x in open(segs_path) if x.strip()]
        rec = dict(head, bootstrap="skipped: the distance's lower bound is 0 and its upper bound is at most "
                                   f"{zero_tol:g}, so J_N = 0 and every J* >= J_N",
                   p_value=1.0, p_interval=[1.0, 1.0], undecided=0, test_s=stages["J_N"]["s"], segments=segs,
                   cpus=sorted({s["cpu"] for s in segs}), finished=time.strftime("%Y-%m-%d %H:%M:%S"), per_draw=[])
        write_json(out, rec)
        print(json.dumps({k: v for k, v in rec.items() if k not in ("segments", "instance")}), flush=True)
        return
    tight_path = os.path.join(state, "tight.npz")
    if "tau" not in stages:
        ta = pc()
        tau, nmin = tau_fn()
        tb = pc()
        TT, restarts = types_fn()
        abar = np.bincount(TT.ravel(), minlength=inst.I) / TT.shape[0]
        np.savez(tight_path, pi_tight=pihat - tau * abar)
        stages["tau"] = {"tau": tau, "n_min": nmin, "tau_s": tb - ta, "tau_set_s": pc() - tb,
                         "tau_types_restarts": int(restarts)}
        write_json(stages_path, stages)
    print(json.dumps({"tau": stages["tau"]}), flush=True)
    if "tightened" not in stages:
        with np.load(tight_path) as z:
            pi_tight = z["pi_tight"]
        rec, nu_tight = stage("tightened", warm, wf, pi_tight, 1)
        np.savez(tight_path, pi_tight=pi_tight, nu_tight=nu_tight)
        stages["tightened"] = rec
        write_json(stages_path, stages)
    print(json.dumps({"tightened": stages["tightened"]}), flush=True)
    with np.load(tight_path) as z:
        nu_tight = z["nu_tight"]
    del warm

    # ---- the bootstrap: one master for all draws, from no columns, every column kept (SCD's QP_CG_Bootstrap)
    lo_N, hi_N = stages["J_N"]["d"]
    ta = pc()
    draw = draws_fn()
    stages.setdefault("draws_pihat_s", pc() - ta)
    write_json(stages_path, stages)
    boot = B.Pool(inst, pricer)
    bf = PoolFile(os.path.join(state, "pool_boot.npz"), ckpt_s)
    part = bf.load(boot)
    rows_path = os.path.join(state, "draws.jsonl")
    done = read_draws(rows_path)
    ta = pc()
    with open(rows_path, "a", encoding="utf-8", newline="\n") as f:
        for m in range(reps):
            if m in done:
                continue
            key = f"draw {m}"
            st = part.get("st") if part.get("stage") == key else None
            pricer.rng = np.random.default_rng([seed, 7, 1, m])
            d, lb, end, _eta, st = cg_scd(boot, pricer, draw(m) - pihat + nu_tight, abs_tol, lo=lo_N * lo_N,
                                          hi=hi_N * hi_N, st=st,
                                          ckpt=lambda s, key=key: bf.save(boot, key, s, force=False))
            r = {"m": m, "ub": math.sqrt(d), "lb": lb, "end": end, "pool": boot.K, **st}
            f.write(json.dumps(r) + "\n")
            f.flush()
            done[m] = r
            bf.save(boot, force=False)
            if len(done) % 10 == 0 or st["s"] > 60:
                dec = [decide(x, (lo_N, hi_N)) for x in done.values()]
                print(f"  draw {m + 1:5d}  {end:8s} {st['s']:9.1f} s  this segment {pc() - ta:9.0f} s  columns "
                      f"{boot.K}  IP calls {pricer.stats['ip_calls']}  above/below/undecided {dec.count(1)}/"
                      f"{dec.count(0)}/{dec.count(None)}", flush=True)
    bf.save(boot)

    # ---- the record
    rows = [done[m] for m in range(reps)]
    dec = [decide(r, (lo_N, hi_N)) for r in rows]
    ab, und = dec.count(1), dec.count(None)
    tot = {k: float(sum(r[k] for r in rows)) for k in ("s", "heur_s", "ip_s", "master_s")}
    cnt = {k: int(sum(r[k] for r in rows)) for k in ("columns", "heur_calls", "ip_calls", "ip_columns", "ip_limits")}
    pre = stages["J_N"]["s"] + stages["tau"]["tau_s"] + stages["tau"]["tau_set_s"] + stages["tightened"]["s"]
    segs = [json.loads(x) for x in open(segs_path) if x.strip()]
    rec = {**head, "bootstrap": "run",
           **stages["tau"], "d_tight": stages["tightened"]["d"], "J_tight": stages["tightened"]["J"],
           "tightened_solve": stages["tightened"], "draws_pihat_s": stages["draws_pihat_s"],
           "p_value": float(np.mean([r["ub"] >= hi_N for r in rows])), "p_interval": [ab / reps, (ab + und) / reps],
           "undecided": und, "ends": {e: sum(1 for r in rows if r["end"] == e) for e in ENDS},
           "loop_s": tot["s"], "loop_ip_s": tot["ip_s"], "loop_heuristic_s": tot["heur_s"],
           "loop_master_s": tot["master_s"], "loop_columns": cnt["columns"], "loop_ip_calls": cnt["ip_calls"],
           "loop_heuristic_calls": cnt["heur_calls"], "loop_ip_columns": cnt["ip_columns"],
           "loop_ip_limits": cnt["ip_limits"], "columns_at_end": boot.K,
           "draw_s_quartiles": [float(q) for q in np.percentile([r["s"] for r in rows], [0, 25, 50, 75, 100])],
           "test_s": pre + stages["draws_pihat_s"] + tot["s"],
           "segments": segs, "cpus": sorted({s["cpu"] for s in segs}),
           "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
           "per_draw": [[r["m"], r["lb"], r["ub"], r["columns"], r["end"], round(r["s"], 4), r["ip_calls"]]
                        for r in rows]}
    if cell == "ks3":
        rec["J_N_as_published"] = [x / B.DEG for x in rec["J_N"]]
    write_json(out, rec)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("per_draw", "segments", "instance")}), flush=True)


def main():
    a = sys.argv[1:]
    if not a or a[0] not in CELLS:
        raise SystemExit(f"usage: python -u run_scd_bootstrap.py <{'|'.join(CELLS)}> [options]; see the docstring")
    opt = {k[2:]: v for k, _, v in (x.partition("=") for x in a[1:] if x.startswith("--") and "=" in x)}
    threads = int(opt.get("threads", os.environ.get("SLURM_CPUS_PER_TASK", 24)))
    run(a[0], threads, int(opt.get("reps", 1000)), float(opt.get("abs_tol", 5e-4)), float(opt.get("zero_tol", 1e-7)),
        int(opt.get("seed", 0)),
        float(opt.get("ip_time_limit", 0)), float(opt.get("ckpt_s", 600)), int(opt.get("workers", threads)),
        opt.get("tag", ""), int(opt["budgets"]) if "budgets" in opt else None, int(opt.get("tau_reps", 1000)),
        int(opt.get("tau_types", 1000)))


if __name__ == "__main__":
    main()
