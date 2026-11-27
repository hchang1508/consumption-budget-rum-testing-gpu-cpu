"""Tests of existing_methods/scd_test.py's faster shared steps: each gives the same numbers, bit for bit, as the plain
port it replaces (kept below as the reference, as it was at commit b0e54d4): the pihat estimator, its re-estimates
on worker processes, the tightening set, and the compiled strong components against scipy's. No Gurobi needed.

Run: python tests/test_existing_methods.py        (or pytest tests/)
"""
import os
import sys

import numpy as np
import scipy.linalg as sla
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from existing_methods import scd_test as S  # noqa: E402

DATA = os.path.join(ROOT, "data", "ks_fes")


# ---------------------------------------------------------------------------------------------------- the plain port
def pihat_plain(budgets, med, I_j):
    out = []
    for j, (pl, sp, z) in enumerate(budgets):
        N = sp.shape[0]
        r = np.cumprod(np.column_stack([np.ones(N)] + [z] * S.DEG), axis=1)
        R = r.T @ r
        o = np.argsort(sp, kind="stable")
        pos = np.searchsorted(sp[o], sp, side="right") - 1
        G = np.cumsum(r[o], axis=0)[pos]
        x = np.linalg.inv(R) @ G.T
        eps = np.einsum("nk,kn->n", r, x)
        v = N ** (-1.0 / 3.0)
        iu = (1.0 - eps + v) ** 2 / (4.0 * v)
        il = (eps + v) ** 2 / (4.0 * v)
        e = eps.copy()
        a = eps > 1.0 + v
        b = (eps > 1.0 - v) & (eps <= 1.0 + v)
        c = (eps > -v) & (eps <= v)
        d0 = eps < -v
        e[a], e[b], e[c], e[d0] = 1.0, 1.0 - iu[b], il[c], 0.0
        ls = np.log(sp)
        s = np.column_stack([ls ** k * e ** l for k, l in S.TERMS])
        Sm = s.T @ s
        M = np.zeros((I_j[j], len(S.TERMS)))
        np.add.at(M, pl, s)
        nz = M[:, 0] != 0.0
        pi = np.zeros(I_j[j])
        if nz.any():
            q, rr, piv = sla.qr(Sm, pivoting=True)
            alpha = np.empty((len(S.TERMS), int(nz.sum())))
            alpha[piv] = sla.solve_triangular(rr, q.T @ M[nz].T)
            dvec = np.array([med[j] ** k / (l + 1.0) for k, l in S.TERMS])
            pi[nz] = dvec @ alpha
        out.append(np.clip(pi, 0.0, 1.0))
    return np.concatenate(out)


def tau_types_plain(rng, inst, n, max_steps=10_000):
    J = inst.J
    bits = [((inst.masks[inst.offs[j]:inst.offs[j + 1]].astype(np.int64)[:, None] >> np.arange(J)) & 1)
            for j in range(J)]
    out = np.empty((n, J), dtype=np.int64)
    got, restarts = 0, 0
    while got < n:
        chosen = np.array([rng.integers(inst.I_j[j]) for j in range(J)])
        rp = np.array([bits[j][chosen[j]] for j in range(J)])
        for _ in range(max_steps):
            ncomp, lab = connected_components(csr_matrix(rp), directed=True, connection="strong")
            if ncomp == J:
                out[got] = np.asarray(inst.offs[:J], dtype=np.int64) + chosen
                got += 1
                break
            for comp in range(ncomp):
                scc = np.nonzero(lab == comp)[0]
                if scc.size > 1:
                    bud = int(scc[rng.integers(scc.size)])
                    Pb, cur = bits[bud], rp[bud]
                    score = ((cur == 1) & (Pb == 0)).sum(1) + 5 * ((cur == 0) & (Pb == 1)).sum(1)
                    score = score + 999 * (Pb[:, scc] == cur[scc]).all(1)
                    new = int(np.argmin(score))
                    chosen[bud], rp[bud] = new, Pb[new]
        else:
            restarts += 1
    return out, restarts


# ---------------------------------------------------------------------------------------------------- tests
def test_strong_components_match_scipy():
    rng = np.random.default_rng(7)
    for _ in range(3000):
        n = int(rng.integers(1, 31))
        rp = (rng.random((n, n)) < float(rng.choice([0.03, 0.1, 0.3, 0.6]))).astype(np.int64)
        nc1, lab1 = connected_components(csr_matrix(rp), directed=True, connection="strong")
        nc2, lab2 = S._scc_labels(rp)
        assert nc1 == nc2 and np.array_equal(lab1, lab2), rp


def test_pihat_identical():
    for K in (3, 5):
        inst, budgets, med = S.block(DATA, K, 75, 99)
        assert np.array_equal(S.pihat_endogenous(budgets, med, inst.I_j), pihat_plain(budgets, med, inst.I_j))
        rng_a, rng_b = np.random.default_rng([0, 1]), np.random.default_rng([0, 1])
        D = S.pihat_draws(rng_a, budgets, med, inst.I_j, 20)
        with S.one_blas_thread():                  # as pihat_draws: BLAS's thread count changes the last bits
            P = np.stack([pihat_plain(S.resample(rng_b, budgets), med, inst.I_j) for _ in range(20)])
        assert np.array_equal(D, P), K


def test_pihat_draws_on_workers():
    inst, budgets, med = S.block(DATA, 3, 75, 99)
    pool = S.start_pool(2, budgets, med, inst.I_j)
    try:
        W = S.pihat_draws(np.random.default_rng([0, 3]), budgets, med, inst.I_j, 8, pool=pool)
    finally:
        S.stop_pool(pool)
    L = S.pihat_draws(np.random.default_rng([0, 3]), budgets, med, inst.I_j, 8)
    assert np.array_equal(W, L)


def test_tau_types_identical():
    for K, first in ((3, 75), (3, 93), (5, 75)):
        inst, _b, _m = S.block(DATA, K, first, 99)
        for seed in (0, 1):
            a = S.tau_types(np.random.default_rng([seed, 2]), inst, 100)
            b = tau_types_plain(np.random.default_rng([seed, 2]), inst, 100)
            assert np.array_equal(a[0], b[0]) and a[1] == b[1], (K, first, seed)


def test_gram_both_orders():
    """The Pool's lazy Gram equals the dense count matrix in both index orders. Solver 0.1.6's IncChol.add reads the
    row Q[j, idx] (0.1.5: the column Q[idx, j]); the Gram answered only the column, which broke the factor."""
    inst, _b, _m = S.block(DATA, 3, 75, 99)
    pool = S.Pool(inst, None)
    T, _r = S.tau_types(np.random.default_rng([0, 2]), inst, 40)
    pool.T[:40] = T
    D = (T[:, None, :] == T[None, :, :]).sum(axis=2).astype(np.float64)
    idx = np.array([3, 0, 17, 39, 5], dtype=np.int64)
    for j in (0, 5, 22):
        assert pool.Q[j, j] == D[j, j]
        assert np.array_equal(pool.Q[idx, j], D[idx, j])
        assert np.array_equal(pool.Q[j, idx], D[j, idx])


def test_J_N_published():
    """J_N on the KS data 1975-1999, 3 goods, by SCD's loop and cone master with our pricing: 55.33 as SCD publish
    it (J_N / 3, their Table II), 165.9807960621956 as the earlier runs record it, to 1e-7 relative: the estimator's
    polynomial Gram matrix is ill-conditioned, so BLAS's thread count and the machine move J_N in its 8th digit."""
    inst, budgets, med = S.block(DATA, 3, 75, 99)
    pihat = S.pihat_endogenous(budgets, med, inst.I_j)
    N = int(sum(sp.shape[0] for _pl, sp, _z in budgets))
    r = S.scd_distance(inst, pihat, pricing="flow", N=N)
    assert abs(r["J_N"] - 165.9807960621956) <= 1e-7 * 165.98, r["J_N"]
    assert round(r["J_N"] / S.DEG, 2) == 55.33


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
