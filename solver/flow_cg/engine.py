"""The column-generation loop shared by flow_cg, ks_qp, ip_cg and flow_qp's polish; only the pricer differs.

One iteration, as in d-rum's CGBFQP-GPU (solver/flow_cg/solver.py):
  1. solve the restricted master on (Q, h) (master.py), warm-started from the last support;
  2. clean the weights to an exactly feasible point x and form eta = A x (A never formed: a type is J rows);
  3. UB = |eta - pihat|_W, the distance of that feasible point;
  4. price with u = W (pihat - eta): Vmax = the best type's u-score, from the pricer;
  5. LB from Vmax: for "simplex" the larger of Frank-Wolfe and, since 0.1.5, UB - g/UB with g = Vmax - u.eta; the polar-cone bound for "cone"; kept
     as a running max;
  6. stop on abs_tol / rel_tol / time / iterations, else add the priced type as a column.

enter_only=True: step 1 lets only the priced type enter the master (then its ratio steps), instead of scanning every
stored column for the next one to enter. Pricing maximizes over every rational type, stored or not, so a stored
column that should come back is priced again and re-enters from the store; the bounds of steps 3-5 are the same, so
the certificate is unchanged. A priced type that is already in use, or failed to enter the step before, is a stall:
the loop then re-solves the master in full, with tight tolerances, as it does without the option.

Q[a, b] = sum over budgets of W[row] where types a and b pick the same patch (J comparisons), h[a] = sum of
W pihat over a's rows. Weights W are the diagonal of Omega (identity by default). Q feeds the master's Cholesky
updates; the master's multipliers come from the type rows T instead (master.gram_times), which the profile showed
to be the master's largest step when read from Q.
"""
import time

import numpy as np

from ..master import Master, feasible, solve_master


def lower_bound(master, ub, vmax, inner, u, pihat, w, J):
    if master == "simplex":
        g = vmax - inner
        fw = float(np.sqrt(max(ub * ub - 2.0 * g, 0.0)))
        # since 0.1.5: every eta' in the set has u.eta' <= Vmax, so u.(pihat - eta') >= u.pihat - Vmax = UB^2 - g,
        # and Cauchy-Schwarz (|u|_{W^-1} = UB) gives dist >= UB - g/UB, never below Frank-Wolfe's bound
        return max(fw, ub - g / ub if ub > 0.0 else 0.0, 0.0)
    # cone: uc = u - (Vmax/J) 1 satisfies uc'a <= 0 for every type a (each has J ones), so for any eta in the cone
    # |pihat - eta|_W >= <uc, pihat - eta> / |uc|_{W^-1} >= <uc, pihat> / |uc|_{W^-1}
    uc = u - vmax / J
    den = float(np.sqrt(np.sum(uc * uc / w)))
    if den <= 0.0:
        return 0.0
    return max(float(uc @ pihat), 0.0) / den


class Run:
    """The state a runner fills as it goes (so a time limit or an error still returns the best bracket)."""

    def __init__(self):
        self.lb, self.ub = 0.0, float("inf")
        self.eta, self.types, self.weights = None, [], None
        self.iterations, self.trace, self.stop, self.message = 0, [], "", ""
        self.info = {}


def column_generation(pricer, pihat, w, J, master, abs_tol, rel_tol, deadline, max_iters, run, t0,
                      init_types=None, verbose=False, unit="columns", enter_only=False, zero_tol=None):
    I = pihat.shape[0]
    cap = 256
    T = np.zeros((cap, J), dtype=np.int64)
    Q = np.zeros((T.shape[0], T.shape[0]))
    h = np.zeros(T.shape[0])
    keys = {}
    K = 0
    # since 0.1.6 the master's multipliers (master.gram_times) see the columns' patches numbered 0..P-1 in the order
    # they first appear (Tc; pid: patch -> number, pat and wc: number -> patch and weight), so its bincount is P
    # long instead of I; the same sums, so the same bits
    Tc = np.zeros((cap, J), dtype=np.int64)
    pid = np.full(I, -1, dtype=np.int64)
    pat, wc = np.zeros(1024, dtype=np.int64), np.zeros(1024)
    P = 0

    def number(rows):
        nonlocal pat, wc, P
        c = pid[rows]
        new = np.nonzero(c < 0)[0]
        if new.size:
            if P + new.size > pat.shape[0]:
                m = max(2 * pat.shape[0], P + new.size)
                pat = np.concatenate([pat, np.zeros(m - pat.shape[0], np.int64)])
                wc = np.concatenate([wc, np.zeros(m - wc.shape[0])])
            pr = rows[new]
            pid[pr] = np.arange(P, P + new.size)
            pat[P:P + new.size] = pr
            wc[P:P + new.size] = w[pr]
            P += new.size
            c = pid[rows]
        return c

    def mrows():
        return (lambda: Tc, lambda: wc[:P], lambda: P)

    def add(rows):
        nonlocal K, T, Tc, Q, h
        rows = np.asarray(rows, dtype=np.int64)
        key = rows.tobytes()
        if key in keys:
            return False
        if K >= T.shape[0]:
            n = 2 * T.shape[0]
            T = np.vstack([T, np.zeros((n - T.shape[0], J), np.int64)])
            Tc = np.vstack([Tc, np.zeros((n - Tc.shape[0], J), np.int64)])
            Q2 = np.zeros((n, n))
            Q2[:K, :K] = Q[:K, :K]
            Q = Q2
            h = np.concatenate([h, np.zeros(n - h.shape[0])])
        T[K] = rows
        Tc[K] = number(rows)
        same = (T[:K + 1] == rows)
        Q[K, :K + 1] = (same * w[rows]).sum(axis=1)
        Q[:K + 1, K] = Q[K, :K + 1]
        h[K] = float(w[rows] @ pihat[rows])
        keys[key] = K
        K += 1
        return True

    if init_types is not None and len(init_types):
        for rows in init_types:
            add(rows)
    else:
        _v, rows = pricer.price(w * pihat)           # the best single type for pihat
        add(rows)
    support = list(range(K))
    lb_best = 0.0
    it = 0
    tight = False
    mobj = Master(master, rows=mrows())   # persistent factor; multipliers from the type rows (master.py)
    run.info["pricing_s"] = 0.0
    run.info["master_s"] = 0.0
    enter_only = bool(enter_only) and master in ("simplex", "cone")
    enter, last_fail = None, None
    if enter_only:
        run.info["enter_only"] = True
        run.info["reentered"] = 0

    while True:
        it += 1
        tm = time.perf_counter()
        if tight:
            x, support = solve_master(master, Q[:K, :K], h[:K], support, tight=True)
        else:
            x, support = mobj.solve(Q[:K, :K], h[:K], enter=enter)
        x = feasible(master, x)
        if enter is not None:
            last_fail = enter if x[enter] <= 0 else None
        run.info["master_s"] += time.perf_counter() - tm
        nz = np.nonzero(x > 0)[0]
        eta = np.bincount(T[nz].ravel(), weights=np.repeat(x[nz], J), minlength=I).astype(np.float64)
        r = pihat - eta
        ub = float(np.sqrt(np.sum(w * r * r)))
        u = w * r
        tp = time.perf_counter()
        vmax, rows = pricer.price(u)
        run.info["pricing_s"] += time.perf_counter() - tp
        inner = float(u @ eta)
        lb = min(lower_bound(master, ub, vmax, inner, u, pihat, w, J), ub)
        lb_best = max(lb_best, lb)
        if ub < run.ub:
            run.ub, run.eta = ub, eta
            run.types = T[nz]                  # fancy indexing copies: one array, not a list of rows
            run.weights = x[nz].copy()
        run.lb = max(run.lb, lb_best)
        run.iterations = it
        now = time.perf_counter() - t0
        run.trace.append((it, now, run.ub, run.lb))
        gap = run.ub - run.lb
        if verbose:
            print(f"  {unit[:-1] if unit.endswith('s') else unit} {it:5d}  ub {run.ub:.9f}  lb {run.lb:.9f}  "
                  f"gap {gap:.2e}  types {K}  t {now:.2f}s  g {vmax - inner:.3e}")
        met_abs = run.ub < zero_tol if zero_tol is not None and run.lb == 0.0 else gap <= abs_tol
        met_rel = run.lb > 0 and gap / run.lb <= rel_tol
        if met_abs or met_rel:
            run.stop = "tol"
            break
        if time.perf_counter() > deadline:
            run.stop = "time"
            break
        if it >= max_iters:
            run.stop = "iters"
            break
        if enter_only:
            j = keys.get(np.asarray(rows, dtype=np.int64).tobytes())
            stall = j is not None and (x[j] > 0 or j == last_fail)
            if not stall:
                if j is None:
                    add(rows)
                    j = K - 1
                else:
                    run.info["reentered"] += 1      # stored, out of use, and priced again: it re-enters
                enter = None if tight else j
                continue
        elif add(rows):
            continue
        if not tight:                           # the priced type is already a column: re-solve the master tighter
            tight = True
            enter = None
            run.info["tight_master_from"] = it
            continue
        run.stop = "stalled"
        run.message = (f"the priced type is already a column, with the bracket still {gap:.2e} wide: the "
                       f"master's tolerance, not the column set, limits the bracket")
        break
    run.info["types_in_master"] = K
    return run
