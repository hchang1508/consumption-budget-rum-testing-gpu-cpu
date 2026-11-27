"""Where the time of SCD's bootstrap test (scd_bootstrap.py, CPU pricing) goes, and what-ifs that keep its p-value.

Part A, the profile: the same test as scd_bootstrap.py (same seeds, same code path) with timers around every step:
  pipeline   pihat, J_N, tau (1,000 pihat re-estimations), the tightening set, the tightened solve, the 1,000
             bootstrap pihats, the bootstrap loop;
  the loop   per draw: the new right-hand side (h = A'pi), the master's warm start (rebase), then per column: the
             master, eta = A x, the residual, the pricing sweep, adding the column; and the support kept at the end;
  the master Lawson-Hanson (solver.master.ConeMaster): the gradient from the type rows, the Gram column of an
             entering type, the Cholesky add / solve / remove, and the rest of its Python loop;
  pihat      the estimator's sub-steps; the tightening set: its SCC calls.
It checks that this timed run reproduces results/scd_bootstrap_ks3_cpu.json draw for draw (J*, stop, columns).
On every pricing call of the completed draws it also records the polar-cone lower bound (what-if 1, no effect).

Part B, what-ifs (each a full 1,000-draw run, the same draws; the p-value must not change):
  lb        a lower-bound stop: a draw also ends once the polar-cone bound shows J* > J_N (the mirror image of SCD's
            upper-bound stop, which ends a draw once J* < J_N is shown);
  fixed     every draw starts from the tightened solve's support instead of the previous draw's: draws become
            independent of each other;
  fixed+lb  both;
  parallel  fixed and fixed+lb with the draws spread over worker processes (one per physical core).

Usage (from analysis/): python -I profile_bootstrap.py <input_dir> <out_json> [--workers=16] [--only=A] [--reps=1000]
(--reps: fewer draws for a quick check; the first draws are the reference's first draws)
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "..")
import scd_bootstrap as B  # noqa: E402
from solver import SarpRUM, machine  # noqa: E402
from solver.flow_cg.engine import lower_bound  # noqa: E402

pc = time.perf_counter
REF = "../final_results/flow_results/scd_bootstrap_ks3_cpu.json"
SEED, REPS = 0, 1000


class Acc:
    def __init__(self):
        self.t, self.n = {}, {}

    def add(self, k, dt, n=1):
        self.t[k] = self.t.get(k, 0.0) + dt
        self.n[k] = self.n.get(k, 0) + n


A = Acc()
WHERE = {"w": "master"}


# ---------------------------------------------------------------------------------------------------- timers
class TimedGram(B.Gram):
    def __getitem__(self, key):
        t = pc()
        r = super().__getitem__(key)
        A.add(f"{WHERE['w']}.gram_column", pc() - t)
        return r


def instrument(pool):
    """Wrap the master's pieces on the instance (the same calls in the same order: results are unchanged)."""
    cm, ch = pool.cm, pool.cm.ch
    pool.Q = TimedGram(pool)

    def wrap(obj, name, label):
        f = getattr(obj, name)

        def g(*a):
            t = pc()
            r = f(*a)
            A.add(f"{WHERE['w']}.{label}", pc() - t)
            return r
        setattr(obj, name, g)
    wrap(cm, "_grad", "gradient")
    wrap(ch, "add", "chol_add")
    wrap(ch, "solve", "chol_solve")
    wrap(ch, "remove", "chol_remove")


def master_timed(pool):
    if pool.K:
        t = pc()
        x, _sup = pool.cm.solve(pool.Q, pool.h[:pool.K])
        A.add("master.total", pc() - t)
        t = pc()
        nz = np.nonzero(x > 0)[0]
        eta = np.bincount(pool.T[nz].ravel(), weights=np.repeat(x[nz], pool.J), minlength=pool.I)
        A.add("loop.eta", pc() - t)
    else:
        eta = np.zeros(pool.I)
    return eta


def cg_timed(pool, pi, stop_dist, d_JN=None, lbrec=None):
    """scd_bootstrap.cg step for step, with timers (and the passive lower-bound record of what-if 1)."""
    t = pc()
    pool.pi = pi
    pool.h[:pool.K] = pi[pool.T[:pool.K]].sum(axis=1)
    A.add("loop.rhs_h", pc() - t)
    WHERE["w"] = "rebase"
    t = pc()
    B.rebase(pool.cm, pool.h[:pool.K])
    A.add("loop.rebase", pc() - t)
    WHERE["w"] = "master"
    eta = master_timed(pool)
    t = pc()
    s = pi - eta
    dist = float(s @ s)
    A.add("loop.residual", pc() - t)
    cols, end = 0, "distance"
    t0 = pc()
    while dist > stop_dist:
        t = pc()
        target = float(s @ eta)
        A.add("loop.residual", pc() - t)
        t = pc()
        v, rows = pool.pricer.price(np.ascontiguousarray(s, dtype=np.float64))
        v = float(v)
        A.add("loop.price", pc() - t)
        if lbrec is not None:
            t = pc()
            lb = lower_bound("cone", math.sqrt(dist), v, target, s, pi, pool.w, pool.J)
            if lbrec.get("first") is None and lb * lb > d_JN:
                lbrec["first"] = (cols, pc() - t0)
            A.add("whatif.lb", pc() - t)
        if v < target + B.RC_TOL:
            end = "priced"
            break
        t = pc()
        ok = pool.add(rows)
        A.add("loop.add", pc() - t)
        if not ok:
            end = "repeat"
            break
        cols += 1
        eta = master_timed(pool)
        t = pc()
        s = pi - eta
        dist = float(s @ s)
        A.add("loop.residual", pc() - t)
    return dist, eta, cols, end


# ---------------------------------------------------------------------------------------------------- pihat, timed
def pihat_timed(budgets, med, I_j):
    """scd_bootstrap.pihat_endogenous with timers (the same operations; checked equal)."""
    import scipy.linalg as sla
    out = []
    for j, (pl, sp, z) in enumerate(budgets):
        t = pc()
        N = sp.shape[0]
        r = np.cumprod(np.column_stack([np.ones(N)] + [z] * B.DEG), axis=1)
        R = r.T @ r
        A.add("pihat.basis_z", pc() - t)
        t = pc()
        o = np.argsort(sp, kind="stable")
        pos = np.searchsorted(sp[o], sp, side="right") - 1
        G = np.cumsum(r[o], axis=0)[pos]
        A.add("pihat.cdf_sums", pc() - t)
        t = pc()
        x = np.linalg.inv(R) @ G.T
        eps = np.einsum("nk,kn->n", r, x)
        A.add("pihat.eps_fit", pc() - t)
        t = pc()
        v = N ** (-1.0 / 3.0)
        iu = (1.0 - eps + v) ** 2 / (4.0 * v)
        il = (eps + v) ** 2 / (4.0 * v)
        e = eps.copy()
        a = eps > 1.0 + v
        b = (eps > 1.0 - v) & (eps <= 1.0 + v)
        c = (eps > -v) & (eps <= v)
        d0 = eps < -v
        e[a], e[b], e[c], e[d0] = 1.0, 1.0 - iu[b], il[c], 0.0
        A.add("pihat.truncate", pc() - t)
        t = pc()
        ls = np.log(sp)
        s = np.column_stack([ls ** k * e ** l for k, l in B.TERMS])
        Sm = s.T @ s
        A.add("pihat.basis_s", pc() - t)
        t = pc()
        M = np.zeros((I_j[j], len(B.TERMS)))
        np.add.at(M, pl, s)
        A.add("pihat.patch_sums", pc() - t)
        t = pc()
        nz = M[:, 0] != 0.0
        pi = np.zeros(I_j[j])
        if nz.any():
            q, rr, piv = sla.qr(Sm, pivoting=True)
            alpha = np.empty((len(B.TERMS), int(nz.sum())))
            alpha[piv] = sla.solve_triangular(rr, q.T @ M[nz].T)
            dvec = np.array([med[j] ** k / (l + 1.0) for k, l in B.TERMS])
            pi[nz] = dvec @ alpha
        out.append(np.clip(pi, 0.0, 1.0))
        A.add("pihat.qr_solve", pc() - t)
    return np.concatenate(out)


_RESAMPLE = B.resample                         # the original (B.resample is replaced by resample_timed in Part A)


def resample_timed(rng, budgets):
    t = pc()
    r = _RESAMPLE(rng, budgets)
    A.add("pihat.resample", pc() - t)
    return r


# ---------------------------------------------------------------------------------------------------- what-ifs
def cg_lb(pool, pi, stop_dist, d_JN):
    """scd_bootstrap.cg plus the lower-bound stop: end once lb^2 > J_N / N (then J* > J_N)."""
    pool.set_pi(pi)
    eta = pool.master()
    s = pi - eta
    dist = float(s @ s)
    cols, end, lbv = 0, "distance", None
    while dist > stop_dist:
        target = float(s @ eta)
        v, rows = pool.price(s)
        if v < target + B.RC_TOL:
            end = "priced"
            break
        lbv = lower_bound("cone", math.sqrt(dist), v, target, s, pi, pool.w, pool.J)
        if lbv * lbv > d_JN:
            end = "lb"
            break
        if not pool.add(rows):
            end = "repeat"
            break
        cols += 1
        eta = pool.master()
        s = pi - eta
        dist = float(s @ s)
    return dist, lbv, cols, end


def snapshot(pool):
    ch = pool.cm.ch
    return {"T": pool.T[:pool.K].copy(), "K": pool.K, "x": pool.cm.x.copy(), "L": ch.L[:ch.k, :ch.k].copy(),
            "idx": list(ch.idx), "k": ch.k}


def restore(pool, sn):
    K, k = sn["K"], sn["k"]
    if pool.T.shape[0] < K:
        pool.T = np.zeros((2 * K, pool.J), dtype=np.int64)
        pool.h = np.zeros(2 * K)
    pool.T[:K] = sn["T"]
    pool.K = K
    pool.keys = {pool.T[i].tobytes() for i in range(K)}
    pool.cm.x = sn["x"].copy()
    ch = pool.cm.ch
    if ch.L.shape[0] < k + 1:
        ch.L = np.zeros((2 * k + 2,) * 2)
    ch.L[:k, :k] = sn["L"]
    ch.idx = list(sn["idx"])
    if ch.ia.shape[0] < ch.L.shape[0]:              # solver 0.1.6's IncChol also keeps idx in ia: the capacity of L
        ia = np.zeros(ch.L.shape[0], dtype=np.int64)
        ia[:k] = ch.ia[:k]
        ch.ia = ia
    ch.k = k


def draw_once(pool, pi, stop, d_JN, lb, sn):
    """One draw: from the snapshot sn (fixed warm start) or from the pool as it is (previous support)."""
    if sn is not None:
        restore(pool, sn)
    if lb:
        d, lbv, cols, end = cg_lb(pool, pi, stop, d_JN)
    else:
        d, _e, cols, end = B.cg(pool, pi, stop)
        lbv = None
    if sn is None:
        pool.compact()
    return d, lbv, cols, end


def decide(d, end, N, JN):
    """J* >= J_N? (lb stop: shown; upper-bound stop: no; otherwise the final distance, compared as Part A does)."""
    return end == "lb" or (end != "distance" and d * N >= JN)


# ---------------------------------------------------------------------------------------------------- workers
_W = {}


def _init(inp, sn, piv, d_JN, stop, lb, barrier):
    inst, _b, _m = B.block(inp, 3, 75, 99)
    pricer = SarpRUM(inst)._pricer("sparse_cpu")
    pricer.price(np.zeros(inst.I))
    pool = B.Pool(inst, pricer)
    _W.update(pool=pool, sn=sn, piv=piv, d_JN=d_JN, stop=stop, lb=lb, barrier=barrier)
    restore(pool, sn)                                    # compile the master's numba code on a throwaway draw
    B.cg(pool, piv[0], stop)


def _work(m):
    t = pc()
    d, lbv, cols, end = draw_once(_W["pool"], _W["piv"][m], _W["stop"], _W["d_JN"], _W["lb"], _W["sn"])
    return m, d, lbv, cols, end, pc() - t


# ---------------------------------------------------------------------------------------------------- main
def main():
    a = sys.argv[1:]
    inp, out = a[0], a[1]
    opt = {k[2:]: v for k, _, v in (x.partition("=") for x in a if x.startswith("--") and "=" in x)}
    workers = int(opt.get("workers", 16))
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"                     # one thread per worker process (inherited at spawn)
    only = opt.get("only", "AB")
    reps = int(opt.get("reps", REPS))           # bootstrap draws in the loop (tau always uses 1,000 re-estimations)
    rec = {"machine": machine.describe(), "cpu": os.environ.get("PROCESSOR_IDENTIFIER", ""), "seed": SEED,
           "reps": reps, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    ref = json.load(open(REF))
    B.warmup("cpu")

    # ---------------------------------------------------------------- Part A: the pipeline, timed
    B.pihat_endogenous = pihat_timed           # compute_tau and the bootstrap pihats use the timed copy
    B.resample = resample_timed
    from scipy.sparse.csgraph import connected_components as _cc

    def cc_timed(*x, **k):
        t = pc()
        r = _cc(*x, **k)
        A.add("tau_set.scc", pc() - t)
        return r
    B.connected_components = cc_timed
    ph = {}
    t0 = pc()
    t = pc()
    inst, budgets, med = B.block(inp, 3, 75, 99)
    rum = SarpRUM(inst)
    pricer = rum._pricer("sparse_cpu")
    pricer.price(np.zeros(inst.I))
    N = int(sum(sp.shape[0] for _pl, sp, _z in budgets))
    ph["setup"] = pc() - t
    t = pc()
    pihat = pihat_timed(budgets, med, inst.I_j)
    ph["pihat"] = pc() - t
    t = pc()
    pool = B.Pool(inst, pricer)
    instrument(pool)
    d, nu_hat, cols, end = cg_timed(pool, pihat, B.DIST_J)
    ph["J_N"] = pc() - t
    JN, d_JN = d * N, d
    assert JN == ref["J_N"]["value"], (JN, ref["J_N"]["value"])
    t = pc()
    tau, nmin = B.compute_tau(np.random.default_rng([SEED, 1]), budgets, med, inst.I_j, REPS)
    ph["tau"] = pc() - t
    t = pc()
    TT, _r = B.tau_types(np.random.default_rng([SEED, 2]), inst, 1000)
    abar = np.bincount(TT.ravel(), minlength=inst.I) / TT.shape[0]
    ph["tau_set"] = pc() - t
    t = pc()
    d2, nu_tight, cols2, end2 = cg_timed(pool, pihat - tau * abar, B.DIST_J)
    ph["tightened"] = pc() - t
    t = pc()
    rng = np.random.default_rng([SEED, 3])
    BS = [pihat_timed(resample_timed(rng, budgets), med, inst.I_j) for _ in range(reps)]
    ph["bootstrap_pihat"] = pc() - t
    piv = [BS[m] - pihat + nu_tight for m in range(reps)]
    stop = d_JN - B.UB_SHIFT + B.DIST_BS
    pool.compact()
    sn_tight = snapshot(pool)                   # the tightened solve's support: the fixed warm start of Part B
    rec["timers_J_N_and_tightened"] = dict(A.t)
    A.t = {k: v for k, v in A.t.items() if not k.startswith(("master.", "rebase.", "loop.", "whatif."))}
    A.n = {k: v for k, v in A.n.items() if not k.startswith(("master.", "rebase.", "loop.", "whatif."))}
    t = pc()
    per = []
    for m in range(reps):
        c0 = dict(A.n)
        tm = pc()
        lbrec = {}
        dm, _e, cm_, endm = cg_timed(pool, piv[m], stop, d_JN, lbrec)
        tc = pc()
        pool.compact()
        A.add("loop.compact", pc() - tc)
        dn = {k: A.n.get(k, 0) - c0.get(k, 0) for k in ("master.total", "master.gradient", "master.chol_add",
                                                         "master.chol_remove", "rebase.chol_remove")}
        per.append({"m": m, "s": pc() - tm, "cols": cm_, "end": endm, "J": dm * N, "k_end": pool.cm.ch.k,
                    "lh_outer": dn["master.gradient"] - dn["master.total"], "adds": dn["master.chol_add"],
                    "removes": dn["master.chol_remove"] + dn["rebase.chol_remove"], "lb_first": lbrec.get("first")})
        if (m + 1) % 200 == 0:
            print(f"  A: draw {m + 1}  {pc() - t:.1f} s", flush=True)
    ph["bootstrap_loop"] = pc() - t
    ph["total"] = pc() - t0
    same = all(r["J"] == q[5] and r["end"] == q[3] and r["cols"] == q[2] for r, q in zip(per, ref["bootstrap"]["per_draw"]))
    p_ref = float(np.mean([r["J"] >= JN for r in per]))
    print(f"A: reproduces {REF} draw for draw: {same}; p = {p_ref}", flush=True)
    rec["A"] = {"phases": ph, "timers": A.t, "counts": A.n, "identical_to_reference": same, "p": p_ref,
                "J_N": JN, "tau": tau, "per_draw": per}
    print("A phases:", {k: round(v, 2) for k, v in ph.items()}, flush=True)
    print("A timers:", {k: round(v, 2) for k, v in sorted(A.t.items())}, flush=True)
    json.dump(rec, open(out, "w", newline="\n"), indent=1, default=float)
    if "B" not in only:
        return

    # ---------------------------------------------------------------- Part B: what-ifs, same draws
    B_ = {}
    snap_A_start = sn_tight

    def sequential(name, fixed, lb):
        p2 = B.Pool(inst, pricer)
        restore(p2, snap_A_start)
        t = pc()
        rows = []
        for m in range(reps):
            tm = pc()
            d, lbv, cols, end = draw_once(p2, piv[m], stop, d_JN, lb, snap_A_start if fixed else None)
            rows.append((m, d, lbv, cols, end, pc() - tm))
        wall = pc() - t
        return summarize(name, rows, wall, None)

    def summarize(name, rows, wall, startup):
        rows = sorted(rows)
        dec = [decide(d, end, N, JN) for (_m, d, _l, _c, end, _t) in rows]
        dec_ref = [r["J"] >= JN for r in per]
        p = float(np.mean(dec))
        ends = {e: sum(1 for r in rows if r[4] == e) for e in ("distance", "priced", "lb", "repeat")}
        res = {"wall_s": wall, "startup_s": startup, "p": p, "same_decisions": dec == dec_ref, "ends": ends,
               "columns": int(sum(r[3] for r in rows)), "draw_s_sum": float(sum(r[5] for r in rows))}
        cmp = [abs(r[1] * N - per[r[0]]["J"]) for r in rows if r[4] == "priced" and per[r[0]]["end"] == "priced"]
        res["completed_J_max_abs_diff_vs_A"] = float(max(cmp)) if cmp else None
        B_[name] = res
        print(f"B {name}: wall {wall:.1f} s (startup {startup}), p = {p}, same decisions {res['same_decisions']}, "
              f"ends {ends}, columns {res['columns']}, max |J* - A| on completed draws {res['completed_J_max_abs_diff_vs_A']}",
              flush=True)
        rec["B"] = B_
        json.dump(rec, open(out, "w", newline="\n"), indent=1, default=float)
        return res

    sequential("lb", fixed=False, lb=True)
    sequential("fixed", fixed=True, lb=False)
    sequential("fixed+lb", fixed=True, lb=True)
    import multiprocessing as mp
    for name, lb in (("parallel fixed", False), ("parallel fixed+lb", True)):
        ts = pc()
        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(workers)
        with ctx.Pool(workers, initializer=_init, initargs=(inp, snap_A_start, piv, d_JN, stop, lb, barrier)) as wp:
            wp.map(_noop, range(workers))           # wait until every worker is up (and has compiled)
            startup = pc() - ts
            t = pc()
            rows = list(wp.imap_unordered(_work, range(reps), chunksize=2))
            wall = pc() - t
        summarize(f"{name} ({workers} processes)", rows, wall, startup)
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(rec, open(out, "w", newline="\n"), indent=1, default=float)


def _noop(_i):
    _W["barrier"].wait()                        # returns once every worker is initialized and holds one task
    return os.getpid()


if __name__ == "__main__":
    main()
