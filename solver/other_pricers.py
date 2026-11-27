"""The pricers of the non-graph methods, plugged into the same column-generation loop.

    EnumPricer  ks_qp: Kitamura and Stoye's method. Every rational type is listed (types.enumerate_types) and
                pricing scans all of them, so the loop is an active-set solve of the one QP over all types
                (only the support is ever factored).
    IPPricer    ip_cg: Smeulders, Cherchye and De Rock's (2021) integer program (17)-(23), solved by HiGHS
                (scipy.optimize.milp). The returned value is the solver's dual bound, so the lower bound stays
                valid even when HiGHS stops at its own small gap.
"""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .patches import mask_int


class EnumPricer:
    name = "every type (KS)"

    def __init__(self, types):
        self.types = np.ascontiguousarray(types, dtype=np.int64)

    def price(self, u):
        s = np.asarray(u, np.float64)[self.types].sum(axis=1)
        a = int(np.argmax(s))
        return float(s[a]), np.sort(self.types[a])


class IPPricer:
    name = "integer program (SCD), HiGHS"

    def __init__(self, masks, offs, J):
        offs = [int(x) for x in offs]
        self.offs, self.J = offs, J
        nd = offs[-1]
        psi = lambda j, l: nd + j * J + l
        self.nv = nd + J * J
        rows, cols, vals, lo, hi = [], [], [], [], []
        r = 0

        def add(co, a, b):
            nonlocal r
            for k, v in co.items():
                rows.append(r)
                cols.append(k)
                vals.append(v)
            lo.append(a)
            hi.append(b)
            r += 1

        for j in range(J):                                                   # (18) one patch per budget
            add({q: 1.0 for q in range(offs[j], offs[j + 1])}, 1, 1)
        for j in range(J):                                                   # (19) below l => l preferred
            for l in range(J):
                if l != j:
                    co = {q: 1.0 for q in range(offs[j], offs[j + 1]) if mask_int(masks[q]) >> l & 1}
                    if co:
                        co[psi(l, j)] = -1.0
                        add(co, -np.inf, 0)
        for j in range(J):                                                   # (20) transitivity
            for l in range(J):
                for m in range(J):
                    if len({j, l, m}) == 3:
                        add({psi(j, l): 1.0, psi(l, m): 1.0, psi(j, m): -1.0}, -np.inf, 1)
        for j in range(J):                                                   # (21) no two-way preference
            for l in range(j + 1, J):
                add({psi(j, l): 1.0, psi(l, j): 1.0}, -np.inf, 1)
        A = coo_matrix((vals, (rows, cols)), shape=(r, self.nv)).tocsr()
        self.cons = LinearConstraint(A, lo, hi)
        ub = np.ones(self.nv)
        for j in range(J):
            ub[psi(j, j)] = 0.0
        self.bounds = Bounds(np.zeros(self.nv), ub)
        self.n_rows = r

    def price(self, u):
        c = np.zeros(self.nv)
        c[:self.offs[-1]] = -np.asarray(u, np.float64)
        res = milp(c, constraints=self.cons, integrality=np.ones(self.nv), bounds=self.bounds,
                   options={"mip_rel_gap": 0.0, "disp": False})
        if res.status != 0 or res.x is None:
            raise RuntimeError(f"the pricing IP failed: {res.message}")
        x = np.round(res.x[:self.offs[-1]]).astype(int)
        rows = np.array([self.offs[j] + int(np.argmax(x[self.offs[j]:self.offs[j + 1]])) for j in range(self.J)],
                        dtype=np.int64)
        bound = getattr(res, "mip_dual_bound", None)
        vmax = -float(bound) if bound is not None and np.isfinite(bound) else -float(res.fun)
        return max(vmax, float(np.asarray(u)[rows].sum())), rows
