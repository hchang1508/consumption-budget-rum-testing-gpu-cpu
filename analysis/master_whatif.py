"""A what-if for the bootstrap's master (profile_bootstrap.py found it is ~90 % of the loop): let only the priced
column enter, instead of Lawson-Hanson's full loop over every stored column after each addition.

Why it is still exact: the pricing sweep maximizes the score over every rational type, stored or not, so a stored
column that should re-enter comes back from the next sweep (then it re-enters from the pool, not as a new
column). The master stays optimal on its support (Lawson-Hanson's inner loop), so target = s'A x = 0 there and the
stop "best score < target + 1e-6" certifies the same optimum. What changes is the work per column: one Cholesky
add and the inner ratio steps, no gradient over the stored columns and no scan for other entering columns.

Same draws as scd_bootstrap.py / profile_bootstrap.py (seed 0); the first R draws, the previous draw's support as
the warm start, the upper-bound stop, with and without the lower-bound stop. Checks the decisions (J* >= J_N) and
the completed draws' J* against the reference run.

Usage (from analysis/): python -I master_whatif.py <input_dir> <out_json> [--reps=200]
"""
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "..")
import profile_bootstrap as P  # noqa: E402
import scd_bootstrap as B  # noqa: E402
from solver import SarpRUM, machine  # noqa: E402
from solver.flow_cg.engine import lower_bound  # noqa: E402

pc = time.perf_counter
CNT = {"adds": 0, "removes": 0, "stalls": 0, "reentries": 0}


def enter_only(cm, Q, h, j):
    """Add column j to the factor and run Lawson-Hanson's inner loop (ratio steps) until x > 0 on the support."""
    ch = cm.ch
    K = h.shape[0]
    x = np.zeros(K)
    x[:cm.x.shape[0]] = cm.x
    ch.add(Q, j)
    CNT["adds"] += 1
    while ch.k:
        A = np.array(ch.idx, dtype=np.int64)
        z = ch.solve(h[A])
        if np.all(z > 0):
            x[:] = 0.0
            x[A] = z
            break
        xa = x[A]
        neg = z <= 0
        alpha = float(np.min(xa[neg] / (xa[neg] - z[neg])))
        x[A] = xa + alpha * (z - xa)
        for p in sorted((p for p in range(A.shape[0]) if x[A[p]] <= 1e-15), reverse=True):
            x[A[p]] = 0.0
            ch.remove(p)
            CNT["removes"] += 1
        if j not in ch.idx:
            break
    cm.x = np.maximum(x, 0.0)
    return j in ch.idx


def eta_of(pool):
    x = pool.cm.x
    nz = np.nonzero(x > 0)[0]
    return np.bincount(pool.T[nz].ravel(), weights=np.repeat(x[nz], pool.J), minlength=pool.I)


def cg_enter(pool, pi, stop_dist, d_JN=None):
    """scd_bootstrap.cg with the enter-only master (and the lower-bound stop when d_JN is given)."""
    pool.set_pi(pi)                                 # new h, then the warm start made optimal on its support
    K = pool.K
    if pool.cm.x.shape[0] < K:
        pool.cm.x = np.r_[pool.cm.x, np.zeros(K - pool.cm.x.shape[0])]
    eta = eta_of(pool) if K else np.zeros(pool.I)
    s = pi - eta
    dist = float(s @ s)
    cols, end, last_fail = 0, "distance", None
    index = {pool.T[i].tobytes(): i for i in range(pool.K)}
    while dist > stop_dist:
        target = float(s @ eta)
        v, rows = pool.price(s)
        if v < target + B.RC_TOL:
            end = "priced"
            break
        if d_JN is not None:
            lb = lower_bound("cone", math.sqrt(dist), v, target, s, pi, pool.w, pool.J)
            if lb * lb > d_JN:
                end = "lb"
                break
        key = np.asarray(rows, dtype=np.int64).tobytes()
        j = index.get(key)
        if j is None:
            pool.add(rows)
            j = pool.K - 1
            index[key] = j
        elif j in pool.cm.ch.idx:                    # the best type is already in the support: a numerical stall
            CNT["stalls"] += 1
            end = "repeat"
            break
        else:
            CNT["reentries"] += 1
        t = pc()
        ok = enter_only(pool.cm, pool.Q, pool.h[:pool.K], j)
        pool.t["master"] += pc() - t
        if not ok:                                   # it left again at once: twice in a row is a stall
            if j == last_fail:
                CNT["stalls"] += 1
                end = "repeat"
                break
            last_fail = j
        cols += 1
        eta = eta_of(pool)
        s = pi - eta
        dist = float(s @ s)
    return dist, cols, end


def main():
    inp, out = sys.argv[1], sys.argv[2]
    opt = {k[2:]: v for k, _, v in (x.partition("=") for x in sys.argv[3:] if x.startswith("--") and "=" in x)}
    R = int(opt.get("reps", 200))
    ref = json.load(open(P.REF))["bootstrap"]["per_draw"]
    B.warmup("cpu")
    inst, budgets, med = B.block(inp, 3, 75, 99)
    pricer = SarpRUM(inst)._pricer("sparse_cpu")
    N = int(sum(sp.shape[0] for _pl, sp, _z in budgets))
    pihat = B.pihat_endogenous(budgets, med, inst.I_j)
    pool = B.Pool(inst, pricer)
    d, _e, _c, _end = B.cg(pool, pihat, B.DIST_J)
    JN, d_JN = d * N, d
    tau, _n = B.compute_tau(np.random.default_rng([P.SEED, 1]), budgets, med, inst.I_j, P.REPS)
    TT, _r = B.tau_types(np.random.default_rng([P.SEED, 2]), inst, 1000)
    abar = np.bincount(TT.ravel(), minlength=inst.I) / TT.shape[0]
    _d2, nu_tight, _c2, _e2 = B.cg(pool, pihat - tau * abar, B.DIST_J)
    rng = np.random.default_rng([P.SEED, 3])
    piv = [B.pihat_endogenous(B.resample(rng, budgets), med, inst.I_j) - pihat + nu_tight for _ in range(R)]
    stop = d_JN - B.UB_SHIFT + B.DIST_BS
    pool.compact()
    sn = P.snapshot(pool)
    res = {"machine": machine.describe(), "reps": R, "J_N": JN}
    for name, lbstop, enter in (("lh", False, False), ("enter", False, True), ("lh+lb", True, False),
                                ("enter+lb", True, True)):
        p2 = B.Pool(inst, pricer)
        P.restore(p2, sn)
        for k in CNT:
            CNT[k] = 0
        rows = []
        t = pc()
        for m in range(R):
            tm = pc()
            if enter:
                dm, cols, end = cg_enter(p2, piv[m], stop, d_JN if lbstop else None)
            elif lbstop:
                dm, _l, cols, end = P.cg_lb(p2, piv[m], stop, d_JN)
            else:
                dm, _e, cols, end = B.cg(p2, piv[m], stop)
            p2.compact()
            rows.append((m, dm, cols, end, pc() - tm))
        wall = pc() - t
        dec = [P.decide(dm, end, N, JN) for (_m, dm, _c, end, _t) in rows]
        dec_ref = [q[5] >= JN for q in ref[:R]]
        done = [abs(dm * N - ref[m][5]) for (m, dm, _c, end, _t) in rows if end == "priced" and ref[m][3] == "priced"]
        r = {"wall_s": wall, "same_decisions": dec == dec_ref, "p_first_R": float(np.mean(dec)),
             "ends": {e: sum(1 for x in rows if x[3] == e) for e in ("distance", "priced", "lb", "repeat")},
             "columns": int(sum(x[2] for x in rows)), "master_s": p2.t["master"], "pricing_s": p2.t["pricing"],
             "completed_J_max_abs_diff": float(max(done)) if done else None, "counts": dict(CNT) if enter else None}
        res[name] = r
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    json.dump(res, open(out, "w", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
