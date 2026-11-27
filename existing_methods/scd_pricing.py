"""SCD's pricing, for running their method on our machine (their Algorithm 3; Solver.cpp in
github.com/BSmeulders/RandomUtilitywithCG): the best-insertion heuristic first, and their integer program only
when the heuristic finds no type scoring at least target + 1e-6.

  best_insertion   Best_Insertion_Heur, ported to numba step for step: 10 random orders of the budgets; budgets are
                   inserted one at a time at the position that maximizes the total score, each budget keeping its
                   best patch that is not below a budget ranked after it (a patch of an earlier budget that the new
                   budget makes infeasible is re-chosen). Ties keep the first, as the C++ does (strict >).
  the IP           IP_Model2/3: one patch per budget, the link constraints (a patch below budget l makes l preferred),
                   no 3-cycles and antisymmetry on the preferences; maximize the score. SCD solve it with CPLEX 12.8;
                   here Gurobi stands in, with its defaults (relative MIP gap 1e-4, as CPLEX's). Its incumbent value
                   is used as theirs is (getObjValue).

Random orders come from numpy (SCD: C rand() through random_shuffle).
"""
import time

import numpy as np
from numba import njit

from solver.defaults import NUMBA_CACHE

RC_TOL = 1e-6


@njit(cache=NUMBA_CACHE)
def best_insertion(u, below, offs, orders):
    J = offs.shape[0] - 1
    best_val = -1e300
    best_rows = np.full(J, -1, np.int64)
    for o in range(orders.shape[0]):
        order = orders[o]
        inc_order = np.full(J, -1, np.int64)
        inc_val = np.full(J, -99.0)
        inc_patch = np.full(J, -1, np.int64)
        first = order[0]
        inc_order[0] = first
        for q in range(offs[first], offs[first + 1]):
            if u[q] > inc_val[0]:
                inc_val[0] = u[q]
                inc_patch[0] = q
        for b in range(1, J):
            new = order[b]
            nb_tot = -1e300
            nb_order = np.full(J, -1, np.int64)
            nb_val = np.full(J, -99.0)
            nb_patch = np.full(J, -1, np.int64)
            for loc in range(b + 1):
                t_order = np.full(J, -1, np.int64)
                t_val = np.full(J, -99.0)
                t_patch = np.full(J, -1, np.int64)
                for pos in range(loc + 1, b + 1):           # behind the insertion: unchanged
                    t_order[pos] = inc_order[pos - 1]
                    t_val[pos] = inc_val[pos - 1]
                    t_patch[pos] = inc_patch[pos - 1]
                t_order[loc] = new                          # the inserted budget: best patch not below a later one
                for q in range(offs[new], offs[new + 1]):
                    if u[q] > t_val[loc]:
                        ok = True
                        for pos in range(loc + 1, b + 1):
                            if below[q, t_order[pos]]:
                                ok = False
                                break
                        if ok:
                            t_patch[loc] = q
                            t_val[loc] = u[q]
                for pos in range(loc):
                    t_order[pos] = inc_order[pos]
                for pos in range(loc):                      # in front: re-choose a patch now below the new budget
                    bj = inc_order[pos]
                    ip = inc_patch[pos]
                    if ip >= 0 and below[ip, new] == 0:
                        t_val[pos] = inc_val[pos]
                        t_patch[pos] = ip
                    else:
                        t_val[pos] = -99.0
                        t_patch[pos] = -1
                        for q in range(offs[bj], offs[bj + 1]):
                            if u[q] > t_val[pos]:
                                ok = True
                                for pos2 in range(pos + 1, b + 1):
                                    if below[q, t_order[pos2]]:
                                        ok = False
                                        break
                                if ok:
                                    t_patch[pos] = q
                                    t_val[pos] = u[q]
                tot = 0.0
                for pos in range(b + 1):
                    tot += t_val[pos]
                if tot > nb_tot:
                    nb_tot = tot
                    nb_order[:] = t_order
                    nb_val[:] = t_val
                    nb_patch[:] = t_patch
            inc_order[:] = nb_order
            inc_val[:] = nb_val
            inc_patch[:] = nb_patch
        tot = 0.0
        valid = True
        for pos in range(J):
            tot += inc_val[pos]
            if inc_patch[pos] < 0:
                valid = False
        if valid and tot > best_val:
            best_val = tot
            for pos in range(J):
                best_rows[inc_order[pos]] = inc_patch[pos]
    return best_val, best_rows


class SCDPricer:
    """price_target(u, target): the heuristic, then the IP if the heuristic's best is below target + 1e-6.
    price(u): the IP alone (exact up to the MIP gap)."""
    name = "SCD: best insertion, then their IP (Gurobi)"

    def __init__(self, inst, seed=0, threads=0):
        import gurobipy as gp
        from gurobipy import GRB
        self.GRB = GRB
        J = inst.J
        offs = np.asarray(inst.offs, dtype=np.int64)
        I = int(offs[-1])
        self.J, self.offs, self.I = J, offs, I
        self.below = ((np.asarray(inst.masks, dtype=np.int64)[:, None] >> np.arange(J)) & 1).astype(np.int8)
        self.rng = np.random.default_rng([seed, 7])
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        m = gp.Model(env=env)
        m.Params.Threads = threads
        x = m.addMVar(I, vtype=GRB.BINARY)
        p = m.addMVar((J, J), vtype=GRB.BINARY)           # p[a, b] = 1: budget a's choice preferred to b's
        for j in range(J):                                 # one patch per budget
            m.addConstr(x[int(offs[j]):int(offs[j + 1])].sum() == 1)
        for i in range(J):                                 # a patch of budget i below budget l: l preferred to i
            for l in range(J):
                if l != i:
                    rows = [q for q in range(int(offs[i]), int(offs[i + 1])) if self.below[q, l]]
                    if rows:
                        m.addConstr(gp.quicksum(x[q] for q in rows) - p[l, i] <= 0)
        for i in range(J):                                 # no 3-cycles
            for j in range(i + 1, J):
                for k in range(j + 1, J):
                    m.addConstr(p[i, j] + p[j, k] + p[k, i] <= 2)
                    m.addConstr(p[j, i] + p[i, k] + p[k, j] <= 2)
        for i in range(J):                                 # antisymmetry
            m.addConstr(p[i, i] == 0)
            for j in range(i + 1, J):
                m.addConstr(p[i, j] + p[j, i] == 1)
        m.update()
        self.m, self.x = m, x
        self.n_rows, self.n_vars = m.NumConstrs, m.NumVars
        self.stats = {"heur_calls": 0, "heur_s": 0.0, "ip_calls": 0, "ip_s": 0.0, "ip_columns": 0}
        self.heuristic(np.zeros(I))                        # compile

    def heuristic(self, u):
        t = time.perf_counter()
        orders = np.stack([self.rng.permutation(self.J) for _ in range(10)]).astype(np.int64)
        v, rows = best_insertion(np.ascontiguousarray(u, dtype=np.float64), self.below, self.offs, orders)
        self.stats["heur_calls"] += 1
        self.stats["heur_s"] += time.perf_counter() - t
        return float(v), rows

    def ip(self, u):
        t = time.perf_counter()
        self.m.setObjective(np.asarray(u, dtype=np.float64) @ self.x, self.GRB.MAXIMIZE)
        self.m.optimize()
        if self.m.SolCount == 0:
            raise RuntimeError(f"the pricing IP found no solution (status {self.m.Status})")
        xv = self.x.X
        rows = np.array([int(self.offs[j]) + int(np.argmax(xv[self.offs[j]:self.offs[j + 1]])) for j in range(self.J)],
                        dtype=np.int64)
        self.stats["ip_calls"] += 1
        self.stats["ip_s"] += time.perf_counter() - t
        return float(self.m.ObjVal), rows

    def price(self, u):
        return self.ip(u)

    def price_target(self, u, target):
        v, rows = self.heuristic(u)
        if v < target + RC_TOL:
            v, rows = self.ip(u)
            if v >= target + RC_TOL:
                self.stats["ip_columns"] += 1
        return v, rows
