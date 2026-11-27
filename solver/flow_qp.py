"""flow_qp: the multi-arc flow QP of the note (Theorem 2) handed to Gurobi, then certified.

    min |eta - pihat|_W^2   s.t.  eta = R f,  N f = s (e_full - e_empty),  f >= 0,
    s = 1 (simplex), s >= 0 (cone)

f has one variable per arc of the sparse graph (graph.SparseGraph), N is the node-arc incidence matrix and R maps
each arc to its patch. On FES the graph is small (686 nodes and 21,281 arcs at J = 25, 3 goods), so the QP is
exact and quick. Gurobi meets the constraints only to its tolerances, so its flow is decomposed into paths
(rational types), and those types seed the column-generation loop, which certifies the bracket as for flow_cg.
"""
import numpy as np
import scipy.sparse as sp


def decompose(g, f, tol=1e-9, max_paths=100_000):
    """Paths from the full set back to the empty set, each taking the largest remaining arc flow: (rows, weight)."""
    rem = np.maximum(np.asarray(f, np.float64), 0.0).copy()
    arc_edge = np.repeat(np.arange(g.n_edges), np.diff(g.arc_ptr))
    out = []
    while len(out) < max_paths:
        t, arcs, bott = g.n_nodes - 1, [], np.inf
        while t != 0:
            lo, hi = g.arc_ptr[g.edge_ptr[t]], g.arc_ptr[g.edge_ptr[t + 1]]
            if hi <= lo:
                break
            a = lo + int(np.argmax(rem[lo:hi]))
            if rem[a] <= tol:
                break
            arcs.append(a)
            bott = min(bott, rem[a])
            t = int(g.edge_tail[arc_edge[a]])
        if t != 0 or not arcs:
            break
        rem[arcs] -= bott
        out.append((np.sort(g.arc_row[arcs]), float(bott)))
    return out


def solve_flow_qp(g, pihat, w, master, threads=None, time_limit=None):
    import gurobipy as gp
    from gurobipy import GRB
    n, na, I = g.n_nodes, g.n_arcs, pihat.shape[0]
    arc_edge = np.repeat(np.arange(g.n_edges), np.diff(g.arc_ptr))
    edge_head = np.repeat(np.arange(n), np.diff(g.edge_ptr))
    head, tail = edge_head[arc_edge], g.edge_tail[arc_edge]
    ar = np.arange(na)
    N = sp.coo_matrix((np.r_[np.ones(na), -np.ones(na)], (np.r_[head, tail], np.r_[ar, ar])), shape=(n, na)).tocsr()
    R = sp.coo_matrix((np.ones(na), (g.arc_row, ar)), shape=(I, na)).tocsr()
    b = np.zeros(n)
    b[-1], b[0] = 1.0, -1.0
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    m = gp.Model(env=env)
    m.Params.Crossover = 0                           # an interior point is enough: the loop certifies
    if threads:
        m.Params.Threads = int(threads)
    if time_limit:
        m.Params.TimeLimit = max(1.0, float(time_limit))
    f = m.addMVar(na, lb=0.0)
    s_lb, s_ub = {"simplex": (1.0, 1.0), "cone": (0.0, GRB.INFINITY)}[master]
    s = m.addMVar(1, lb=s_lb, ub=s_ub)
    eta = m.addMVar(I, lb=-GRB.INFINITY)
    m.addConstr(N @ f - sp.csr_matrix(b.reshape(-1, 1)) @ s == 0)
    m.addConstr(R @ f - eta == 0)
    m.setObjective(eta @ sp.diags(w).tocsr() @ eta - 2.0 * (w * pihat) @ eta + float(w @ (pihat * pihat)),
                   GRB.MINIMIZE)
    m.optimize()
    if m.SolCount == 0:
        raise RuntimeError(f"Gurobi returned no solution (status {m.Status})")
    out = {"f": f.X.copy(), "eta": eta.X.copy(), "s": float(s.X[0]), "status": int(m.Status),
           "gurobi_distance": float(np.sqrt(max(m.ObjVal, 0.0))), "vars": int(m.NumVars), "rows": int(m.NumConstrs)}
    m.dispose()
    env.dispose()
    return out
