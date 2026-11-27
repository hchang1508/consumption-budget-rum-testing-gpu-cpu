"""KS's bootstrap test as SCD run it (their Table II / Appendix Table D.IV), with our pricing: the statistic J_N,
the tightening and M = 1,000 bootstrap statistics, ported step by step from SCD's C++ (github
BSmeulders/RandomUtilitywithCG, "C++ Source": Endogenous.cpp, Solver.cpp, Misc.cpp, RUM_Computation_Source.cpp;
their Matlab driver RUMCG_00_Main.m sets bs_reps = 1000 and tau_set_size = 1000).

  1. pihat [Endogenous_PiHat]: KS's endogenous series estimator. Per budget: eps_i = the series regression (degree 3
     in the income instrument z) of 1{spending <= spending_i}, evaluated at z_i and truncated near 0 and 1
     (v = N^-1/3); then each patch's indicator regressed on log(spending)^k eps^l (k + l <= 3), evaluated at the
     budget's median log spending and integrated over eps in [0, 1]; clamped to [0, 1].
  2. J_N [QP_CG_Untightened]: N * min over nu >= 0 of |pihat - A nu|^2, N = all households of the block; column
     generation from no columns; it stops when the best type's score is below target + 1e-6 (score = s'a,
     target = s'A nu, residual s = pihat - A nu) or when the distance |s|^2 <= 1e-8.
  3. tau [compute_tau]: M bootstrap pihats (households drawn with replacement within each budget, the median log
     spending kept from the data); n_j = N_j I_j / sum_i N_j var(pihat*_ji); tau = sqrt(log n / n), n = min_j n_j.
  4. The tightening set [Generate_Tau_Set, Generate_Pattern, change_budget]: 1,000 rational types, each a random
     patch per budget repaired one budget at a time until its revealed-preference graph has no cycle. Lemma 2's
     shift: pihat_tight = pihat - tau * (the mean of their columns).
  5. nu_tight [QP_CG_Untightened]: the projection A nu of pihat_tight on the cone, starting from step 2's columns.
  6. The bootstrap [Endogenous_Stastic, QP_CG_Bootstrap]: M new bootstrap pihats; draw m projects
     pihat*(m) - pihat + nu_tight on the cone. One master for all draws: it starts with no columns and keeps
     every column for the next draws. Upper-bound stop ("Heur.-Upper Bounds"): a draw ends as soon as its master
     distance <= J_N/N - 1e-7, as its statistic is then below J_N; otherwise as in step 2 with 1e-7.
  7. p = the share of the M statistics >= J_N (SCD: 1 - #{J*(m) < J_N} / M).
The published J_N is (N / 3) |pihat - A nu|^2: KS's Matlab code, which SCD's Matlab keeps, sets
N = sum(N) / poly_degree (RUMCG_54_BasisTeststat.m, line 47); their C++ multiplies by N. The scale changes neither
p nor the upper-bound stop (both compare distances). --check reproduces the published J_N on 20 blocks this way.

Ours in place of theirs: the pricing is our longest path (exact for every column; SCD try a best-insertion
heuristic first and call CPLEX's integer program when it fails), the master is solver.master.ConeMaster
(Lawson-Hanson; SCD: CPLEX's QP). Random numbers come from numpy (SCD: C rand()), so tau, the tightening set and
the draws are the same in distribution, not bit for bit; pihat and J_N do not depend on them.
SCD's code writes one time, that of the bootstrap loop (QP_CG_Bootstrap, step 6 without the pihat draws); every
step is timed here.

Pricing. --pricing=scd is SCD's own (Algorithm 3, scd_pricing.py): their best-insertion heuristic, then their
integer program in Gurobi (for CPLEX) with --threads threads (16 by default); --pricing=flow (default) is our
longest path. With --keep=all and --pricing=scd this is SCD's Table II configuration "Heur.-Upper Bounds"
(scd_bootstrap_test).

Python:
  from existing_methods.scd_test import scd_distance, scd_bootstrap_test
  scd_distance(inst, pihat, threads=16)                 # the cone distance by SCD's column generation
  scd_bootstrap_test("data/ks_fes", "out.json")         # their test: pricing scd, every column kept, 1,000 draws

Speed, not results: the pihat re-estimates (steps 3 and 6) can run on --workers processes, each redrawing the
households of its resample from the stream's state (pihat_draws); the tightening set's cycle checks and repairs run
compiled, with numpy's random draws in the same order (tau_types); the estimator calls LAPACK directly. All three
give the same numbers as the plain port, bit for bit (tests/test_existing_methods.py).

Usage, from the repository root (or from analysis/ as python -I scd_bootstrap.py ..., this module's old name):
  python -m existing_methods.scd_test <input_dir> <out_json> [--pricing=flow|scd] [--keep=support|all]
         [--threads=16] [--workers=0] [--device=cpu|gpu] [--K=3] [--first=75] [--last=99] [--reps=1000]
         [--tau-reps=N] [--seed=0] [--no-ub] [--verify=10]
  --keep=all: SCD's master, every column kept for all later draws (from no columns); --keep=support (default):
  each solve starts from the support of the one before (our pricing is cheaper than a master over every column
  ever priced); the statistics and both stops are the same. --verify=n re-solves n completed draws cold.
  python -m existing_methods.scd_test <input_dir> --check [--K=3]     J_N on the blocks SCD publish
(GPU: run it alone)
"""
import contextlib
import json
import multiprocessing as mp
import os
import shutil
import tempfile
import time

import numpy as np
from numba import njit
from scipy.linalg import lapack as _lapack

try:                                      # optional: without it the re-estimates run on BLAS's own threads
    from threadpoolctl import threadpool_limits as _blas_limits
except ImportError:
    _blas_limits = None

from solver import Instance, SarpRUM, machine
from solver.defaults import NUMBA_CACHE
from solver.master import ConeMaster, IncChol

pc = time.perf_counter
DEG = 3                                   # SCD's config default "Polynomial Degree" (and KS's)
TERMS = [(k, l) for k in range(DEG + 1) for l in range(DEG + 1) if k + l <= DEG]   # C++ order: k outer, l inner
RC_TOL = 1e-6                             # a type enters when its score >= target + 1e-6
DIST_J = 1e-8                             # QP_CG_Untightened: while distance > 1e-8
DIST_BS = 1e-7                            # QP_CG_Bootstrap: while distance > threshold + 1e-7
UB_SHIFT = 2e-7                           # threshold = J_N / N - 2e-7 with the upper-bound stop

# SCD's Appendix D, 3 goods, heuristic pricing and upper bounds (J_N, p, seconds); Table II gives the same 58,225 s
PUBLISHED = {(75, 99): (55.33, 0.492, 58225), (75, 94): (39.85, 0.354, 10688), (76, 95): (26.99, 0.732, 13544),
             (77, 96): (35.43, 0.660, 5698), (78, 97): (35.18, 0.738, 3443), (79, 98): (30.39, 0.744, 1721),
             (80, 99): (26.13, 0.771, 1425), (75, 89): (27.95, 0.243, 660), (85, 99): (29.45, None, 123),
             (75, 84): (10.08, 0.226, None), (79, 88): (2.93, 0.882, None), (90, 99): (1.90, 0.767, None),
             (79, 85): (0.11, 0.966, None)}


# ---------------------------------------------------------------------------------------------------- data
def load_prices(inp, K, years):
    """Per year the K prices of <K>goods-p<YY>.csv (divided by the year's median total expenditure)."""
    P = []
    for yy in years:
        with open(f"{inp}/{K}goods-p{yy}.csv") as f:
            vals = [float(v) for v in f.read().split()]
        assert len(vals) == K, (K, yy, vals)
        P.append(vals)
    return np.array(P)


def warmup(device="cpu"):
    """Compile the solver's numba code (the Cholesky factor, the graph, the sweeps) on a toy, so that no timed step
    includes compiling."""
    ch = IncChol(1e-12)
    for j in range(3):
        ch.add(2.0 * np.eye(3), j)
    ch.solve(np.ones(3))
    ch.remove(0)
    toy = Instance([[2, 1], [3, 4], [1, 4]], [0.2, 0.5, 0.3, 0.4, 0.4, 0.2, 0.3, 0.3, 0.4], order="y1",
                   spending=[9, 24, 12])
    for lay in ("sparse", "dense"):
        for master in ("simplex", "cone"):
            SarpRUM(toy).calculate_distance(method="flow_cg", master=master,
                                            method_args={"device": device, "layout": lay})


def load_households(inp, K, years):
    """Per budget: shares (N x K), spending (SCD's "income") and income (SCD's "instrument"), as in the q-files."""
    out = []
    for yy in years:
        lines = open(f"{inp}/{K}goods-q{yy}.csv").read().split("\n")
        n = int(lines[0])
        a = np.array([[float(v) for v in ln.split(",")] for ln in lines[1:] if ln.strip()])
        assert a.shape == (n, K + 2), (yy, a.shape)
        out.append((a[:, :K], a[:, K], a[:, K + 1]))
    return out


def household_patch(inst, W, j):
    """Each household's patch on budget j (local index, KS order): below budget l iff p_l'(w / p_j) <= 1 (SCD's
    rule, the same as Instance.from_shares)."""
    C = (W / inst.P[j][None, :]) @ inst.P.T - 1.0
    bits = C <= 0.0
    bits[:, j] = False
    m = np.zeros(W.shape[0], dtype=np.int64)
    for l in range(inst.J):
        m |= bits[:, l].astype(np.int64) << l
    local = {int(inst.masks[q]): q - int(inst.offs[j]) for q in range(int(inst.offs[j]), int(inst.offs[j + 1]))}
    return np.array([local[int(v)] for v in m], dtype=np.int64)


def block(inp, K, first, last):
    years = list(range(first, last + 1))
    P = load_prices(inp, K, years)
    hh = load_households(inp, K, years)
    # the p-files' prices are already divided by the year's median total expenditure: each budget's spending is 1
    inst = Instance.from_shares(P, [w for w, _s, _z in hh], spending=np.ones(len(years)),
                                budgets=[str(1900 + y) for y in years])
    budgets = [(household_patch(inst, w, j), sp, z) for j, (w, sp, z) in enumerate(hh)]
    freq = np.concatenate([np.bincount(pl, minlength=inst.I_j[j]) / pl.shape[0] for j, (pl, _s, _z) in
                           enumerate(budgets)])
    assert np.allclose(freq, inst.pihat), "household patches differ from Instance.from_shares"
    med = np.array([np.median(np.log(sp)) for _pl, sp, _z in budgets])        # vector_median of log spending
    return inst, budgets, med


# ---------------------------------------------------------------------------------------------------- step 1
@njit(cache=NUMBA_CACHE)
def _cdf_sums(sp, r):
    """G[h] = the sum of r's rows over the households with spending <= sp[h], added in the stable order of spending:
    numpy's argsort(kind="stable"), cumsum(axis=0) and searchsorted(side="right") compiled, so the same additions
    in the same order and the same numbers (numpy's calls cost ~110 us per budget here, mostly call overhead)."""
    N, K = r.shape
    G = np.empty((N, K))
    if N == 0:
        return G
    o = np.argsort(sp, kind="mergesort")             # stable: the same permutation as numpy's "stable"
    cs = np.empty((N, K))
    for k in range(K):
        cs[0, k] = r[o[0], k]
    for t in range(1, N):
        for k in range(K):
            cs[t, k] = cs[t - 1, k] + r[o[t], k]
    pos = np.searchsorted(sp[o], sp, side="right") - 1
    for h in range(N):
        for k in range(K):
            G[h, k] = cs[pos[h], k]
    return G


_LWORK = {}


def _qr_solve(Sm, B):
    """(x, piv) with x = solve_triangular(R, Q'B) for (Q, R, piv) = scipy.linalg.qr(Sm, pivoting=True): the LAPACK
    calls scipy makes (dgeqp3, dorgqr, dtrtrs, with the workspace sizes its queries return and the same layouts),
    without its wrappers' checks and queries (~100 us a call here), so the same numbers."""
    M, N = Sm.shape
    if (M, N) not in _LWORK:                         # the queries depend on the shape only
        lw1 = int(_lapack.dgeqp3(Sm, lwork=-1)[-2][0].real)
        lw2 = int(_lapack.dorgqr(np.empty((M, M)), np.empty(min(M, N)), lwork=-1)[-2][0].real)
        _LWORK[(M, N)] = (lw1, lw2)
    lw1, lw2 = _LWORK[(M, N)]
    qr, jpvt, tau, _w, info = _lapack.dgeqp3(Sm, lwork=lw1)
    if info < 0:
        raise ValueError(f"illegal value in argument {-info} of dgeqp3")
    R = np.triu(qr)
    qqr = np.empty((M, M))
    qqr[:, :N] = qr
    Q, _w, info = _lapack.dorgqr(qqr, tau, lwork=lw2, overwrite_a=1)
    if info < 0:
        raise ValueError(f"illegal value in argument {-info} of dorgqr")
    b = Q.T @ B
    if R.flags.f_contiguous:                         # scipy's solve_triangular: trtrs wants Fortran order
        x, info = _lapack.dtrtrs(R, b, overwrite_b=0, lower=0, trans=0, unitdiag=0)
    else:
        x, info = _lapack.dtrtrs(R.T, b, overwrite_b=0, lower=1, trans=1, unitdiag=0)
    if info > 0:
        raise np.linalg.LinAlgError(f"singular matrix: resolution failed at diagonal {info - 1}")
    return x, jpvt - 1


def pihat_endogenous(budgets, med, I_j):
    out = []
    for j, (pl, sp, z) in enumerate(budgets):
        N = sp.shape[0]
        r = np.cumprod(np.column_stack([np.ones(N)] + [z] * DEG), axis=1)    # 1, z, z^2, z^3 (r[k] = r[k-1] z)
        R = r.T @ r
        G = _cdf_sums(sp, r)                             # sum of r over the households with spending <= own
        x = np.linalg.inv(R) @ G.T                       # C++: R_Hat.inverse() * (r' 1{...})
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
        Lp = [ls ** k for k in range(DEG + 1)]           # each power once (the plain loop recomputed them per term)
        Ep = [e ** k for k in range(DEG + 1)]
        s = np.empty((N, len(TERMS)))
        for c, (k, l) in enumerate(TERMS):
            s[:, c] = Lp[k] * Ep[l]                      # = ls ** k * e ** l
        Sm = s.T @ s
        M = np.empty((I_j[j], len(TERMS)))
        for c in range(len(TERMS)):                      # = np.add.at(M, pl, s): the same sums in household order
            M[:, c] = np.bincount(pl, weights=s[:, c], minlength=I_j[j])
        nz = M[:, 0] != 0.0                              # patches without households: alpha = 0
        pi = np.zeros(I_j[j])
        if nz.any():
            x, piv = _qr_solve(Sm, M[nz].T)              # C++: colPivHouseholderQr().solve
            alpha = np.empty((len(TERMS), int(nz.sum())))
            alpha[piv] = x
            dvec = np.array([med[j] ** k / (l + 1.0) for k, l in TERMS])
            pi[nz] = dvec @ alpha
        out.append(np.clip(pi, 0.0, 1.0))
    return np.concatenate(out)


def resample(rng, budgets):
    out = []
    for pl, sp, z in budgets:
        i = rng.integers(0, sp.shape[0], size=sp.shape[0])
        out.append((pl[i], sp[i], z[i]))
    return out


# ---------------------------------------------------------------------------------------------------- re-estimates
# tau and the bootstrap need many re-estimates of pihat, each from its own resample of the households. They are
# independent, so they can run on worker processes; the m-th still comes from the m-th resample of one stream.
_PW = {}
BLAS_ONE_THREAD = {v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                     "NUMBA_NUM_THREADS")}


def one_blas_thread():
    """BLAS on one thread while this process makes re-estimates: their matrices are tiny (10 x 10 at most) and
    waking the library's threads costs more than the work (5.8 against 8.6 ms an estimate here). The numbers are the
    same (tests/test_existing_methods.py; worker processes run on one thread)."""
    return _blas_limits(limits=1, user_api="blas") if _blas_limits else contextlib.nullcontext()


def spawn_pool(workers, initializer, initargs):
    """A spawned multiprocessing pool whose workers run one BLAS (and numba) thread each. The variables are set only
    while the workers are created, so this process's settings stay as they are (numba refuses a new thread count
    once its threads have started, as solver/patches.py starts them)."""
    old = {k: os.environ.get(k) for k in BLAS_ONE_THREAD}
    os.environ.update(BLAS_ONE_THREAD)
    try:
        return mp.get_context("spawn").Pool(workers, initializer=initializer, initargs=initargs)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def pool_init(budgets, med, I_j):
    """Make this worker ready for pihat_draws: the households, the median log spending and the patch counts."""
    _PW.update(budgets=budgets, med=med, I_j=I_j)


def _pool_init_file(path):
    with np.load(path) as f:
        J = int(f["I_j"].shape[0])
        pool_init([(f[f"pl{j}"], f[f"sp{j}"], f[f"z{j}"]) for j in range(J)], f["med"], f["I_j"])


def start_pool(workers, budgets, med, I_j):
    """A pool of `workers` processes for pihat_draws, or None for workers=0. The households reach the workers through
    a temporary file: as arguments they would make each spawn wait until the worker before it had imported its
    modules (a spawned worker reads its arguments only after that), and the 16 would start one after another."""
    if not workers:
        return None
    tmp = tempfile.mkdtemp(prefix="pihat_pool_")
    path = os.path.join(tmp, "households.npz")
    arrs = {"med": np.asarray(med), "I_j": np.asarray(I_j)}
    for j, (pl, sp, z) in enumerate(budgets):
        arrs[f"pl{j}"], arrs[f"sp{j}"], arrs[f"z{j}"] = pl, sp, z
    np.savez(path, **arrs)
    pool = spawn_pool(workers, _pool_init_file, (path,))
    pool.households_dir = tmp                     # removed by stop_pool
    return pool


def stop_pool(pool):
    if pool is not None:
        pool.close()
        pool.join()
        if getattr(pool, "households_dir", None):
            shutil.rmtree(pool.households_dir, ignore_errors=True)


def _pihat_task(task):
    m, state = task
    g = np.random.Generator(np.random.PCG64())
    g.bit_generator.state = state
    return m, pihat_endogenous(resample(g, _PW["budgets"]), _PW["med"], _PW["I_j"])


def pihat_draws(rng, budgets, med, I_j, reps, pool=None):
    """reps re-estimates of pihat, the m-th from the m-th resample of rng's stream, as an array (reps x I): in this
    process, or on pool (start_pool, or any pool whose workers ran pool_init). The same numbers either way: here rng
    steps through each resample and hands its state to a worker, which redraws the same households."""
    if pool is None:
        with one_blas_thread():
            return np.stack([pihat_endogenous(resample(rng, budgets), med, I_j) for _ in range(reps)])
    states = []
    for _ in range(reps):
        states.append(rng.bit_generator.state)
        for _pl, sp, _z in budgets:                   # the draws of resample(), discarded here
            rng.integers(0, sp.shape[0], size=sp.shape[0])
    D = np.empty((reps, int(np.sum(I_j))))
    for m, v in pool.imap_unordered(_pihat_task, list(enumerate(states)), chunksize=max(1, reps // 128)):
        D[m] = v
    return D


# ---------------------------------------------------------------------------------------------------- steps 3-4
def compute_tau(rng, budgets, med, I_j, reps, pool=None):
    D = pihat_draws(rng, budgets, med, I_j, reps, pool)
    var = D.var(axis=0)                                  # Misc.cpp variance_pi_hat: divides by M
    offs = np.r_[0, np.cumsum(I_j)]
    n = np.array([I_j[j] / var[offs[j]:offs[j + 1]].sum() for j in range(len(I_j))])
    nmin = float(n.min())
    return float(np.sqrt(np.log(nmin) / nmin)), nmin


@njit(cache=NUMBA_CACHE)
def _scc_labels(rp):
    """connected_components(csr_matrix(rp), directed=True, connection="strong") compiled: scipy's own algorithm
    (scipy/sparse/csgraph/_traversal.pyx, v1.16.3: Pearce's iterative Tarjan with a doubly linked DFS stack) on the
    nonzeros of rp row by row in column order, so the same components with the same labels. Returns (number of
    components, labels)."""
    N = rp.shape[0]
    VOID, END = -1, -2
    labels = np.full(N, VOID, dtype=np.int64)    # also the lowlinks, as in scipy
    SS = np.full(N, VOID, dtype=np.int64)        # also stack_f, as in scipy
    stack_b = np.full(N, VOID, dtype=np.int64)
    SS_head, index, label = END, 0, N - 1
    for v0 in range(N):
        if labels[v0] != VOID:
            continue
        stack_head = v0
        SS[v0] = END
        stack_b[v0] = END
        while stack_head != END:
            v = stack_head
            if labels[v] == VOID:
                labels[v] = index
                index += 1
                for w in range(N):                   # add the successors not yet visited
                    if rp[v, w] != 0 and labels[w] == VOID:
                        if SS[w] != VOID:            # w is in the DFS stack already: excise it
                            f, b = SS[w], stack_b[w]
                            if b != END:
                                SS[b] = f
                            if f != END:
                                stack_b[f] = b
                        SS[w] = stack_head
                        stack_b[w] = END
                        stack_b[stack_head] = w
                        stack_head = w
            else:
                stack_head = SS[v]                   # DFS-stack pop
                if stack_head >= 0:
                    stack_b[stack_head] = END
                SS[v] = VOID
                stack_b[v] = VOID
                root = True
                low_v = labels[v]
                for w in range(N):
                    if rp[v, w] != 0 and labels[w] < low_v:
                        low_v = labels[w]
                        root = False
                labels[v] = low_v
                if root:
                    index -= 1
                    while SS_head != END and labels[v] <= labels[SS_head]:
                        w = SS_head
                        SS_head = SS[w]
                        SS[w] = VOID
                        labels[w] = label
                        index -= 1
                    labels[v] = label
                    label -= 1
                else:
                    SS[v] = SS_head
                    SS_head = v
    for i in range(N):
        labels[i] = (N - 1) - labels[i]
    return (N - 1) - label, labels


@njit(cache=NUMBA_CACHE)
def _tau_round(bits, offs, rp, chosen, buds, starts, members):
    """One round of tau_types, compiled: first the round before's repairs (change_budget: budget buds[c] of the
    c-th cyclic component, whose budgets are members[starts[c]:starts[c + 1]], takes the patch with the lowest
    score), then the strong components of rp. Returns the number of components and the cyclic ones (starts,
    members), in scipy's label order with their budgets ascending, as np.nonzero(lab == comp) lists them."""
    J = rp.shape[0]
    for c in range(buds.shape[0]):
        bud = buds[c]
        lo = offs[bud]
        best, best_q = np.int64(1) << 62, 0
        for q in range(offs[bud + 1] - lo):
            s = 0
            for l in range(J):
                cur, p = rp[bud, l], bits[lo + q, l]
                if cur == 1 and p == 0:
                    s += 1
                elif cur == 0 and p == 1:
                    s += 5
            same = True
            for t in range(starts[c], starts[c + 1]):
                if bits[lo + q, members[t]] != rp[bud, members[t]]:
                    same = False
                    break
            if same:
                s += 999
            if s < best:                             # the first lowest score, as np.argmin
                best, best_q = s, q
        chosen[bud] = best_q
        for l in range(J):
            rp[bud, l] = bits[lo + best_q, l]
    ncomp, lab = _scc_labels(rp)
    count = np.zeros(ncomp, dtype=np.int64)
    for v in range(J):
        count[lab[v]] += 1
    st = np.zeros(J + 1, dtype=np.int64)
    mem = np.empty(J, dtype=np.int64)
    k, pos = 0, 0
    for c in range(ncomp):
        if count[c] > 1:
            for v in range(J):
                if lab[v] == c:
                    mem[pos] = v
                    pos += 1
            k += 1
            st[k] = pos
    return ncomp, st[:k + 1], mem[:pos]


def tau_types(rng, inst, n, max_steps=10_000):
    """Generate_Pattern: a random patch per budget, then for every strongly connected component with more than one
    budget, change_budget on a random member, until the revealed-preference graph is acyclic (rational).
    The cycle checks and the repairs run compiled (_tau_round); the random draws are numpy's, in the same order as
    the plain loop's, so the types are the same, bit for bit (tests/test_existing_methods.py)."""
    J = inst.J
    offs = np.asarray(inst.offs, dtype=np.int64)
    bits = np.ascontiguousarray((np.asarray(inst.masks, dtype=np.int64)[:, None] >> np.arange(J)) & 1)
    out = np.empty((n, J), dtype=np.int64)
    none = np.zeros(0, dtype=np.int64)
    got, restarts = 0, 0
    while got < n:
        chosen = np.array([rng.integers(inst.I_j[j]) for j in range(J)], dtype=np.int64)
        rp = bits[offs[:J] + chosen]
        buds, starts, members = none, np.zeros(1, dtype=np.int64), none
        for _ in range(max_steps):
            ncomp, starts, members = _tau_round(bits, offs, rp, chosen, buds, starts, members)
            if ncomp == J:
                out[got] = offs[:J] + chosen
                got += 1
                break
            buds = np.empty(starts.shape[0] - 1, dtype=np.int64)
            for c in range(buds.shape[0]):           # which budget of each cyclic component changes
                a, b = int(starts[c]), int(starts[c + 1])
                buds[c] = members[a + rng.integers(b - a)]
        else:
            restarts += 1
    return out, restarts


# ---------------------------------------------------------------------------------------------------- the master
class Gram:
    """Q[a, b] = the number of budgets on which types a and b pick the same patch (Omega = I), computed when the
    Cholesky factor asks for it, so no K x K matrix is stored. IncChol.add reads Q[j, j] and the row Q[j, idx]
    (solver 0.1.6; the column Q[idx, j] before). Q is symmetric, so both orders give the same numbers."""

    def __init__(self, pool):
        self.pool = pool

    def __getitem__(self, key):
        a, b = key
        T = self.pool.T
        if np.isscalar(a) and np.isscalar(b):
            return float(np.count_nonzero(T[a] == T[b]))
        if np.isscalar(a):                      # the row Q[j, idx]: the same numbers as the column Q[idx, j]
            a, b = b, a
        return np.count_nonzero(T[np.asarray(a, dtype=np.int64)] == T[b], axis=1).astype(np.float64)


def rebase(cm, h):
    """After h changes (a new pihat), make cm.x the optimum on its passive set again (Lawson-Hanson's inner loop),
    so that ConeMaster.solve starts from a valid point."""
    K = h.shape[0]
    x = np.zeros(K)
    x[:cm.x.shape[0]] = cm.x
    ch = cm.ch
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
    if not ch.k:
        x[:] = 0.0
    cm.x = x


class Pool:
    """SCD's restricted master: columns (rational types, J patch rows each) kept across solves; one Lawson-Hanson
    cone master warm-started from the last passive set."""

    def __init__(self, inst, pricer):
        self.I, self.J, self.pricer = inst.I, inst.J, pricer
        self.T = np.zeros((1024, inst.J), dtype=np.int64)
        self.h = np.zeros(1024)
        self.K = 0
        self.keys = set()
        self.w = np.ones(inst.I)
        self.cm = ConeMaster(rows=(lambda: self.T, self.w, inst.I))
        self.Q = Gram(self)
        self.t = {"master": 0.0, "pricing": 0.0, "rhs": 0.0}
        self.n_price = 0

    def set_pi(self, pi):
        t = pc()
        self.pi = pi
        self.h[:self.K] = pi[self.T[:self.K]].sum(axis=1)
        rebase(self.cm, self.h[:self.K])
        self.t["rhs"] += pc() - t

    def add(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        key = rows.tobytes()
        if key in self.keys:
            return False
        if self.K == self.T.shape[0]:
            self.T = np.vstack([self.T, np.zeros_like(self.T)])
            self.h = np.concatenate([self.h, np.zeros_like(self.h)])
        self.T[self.K] = rows
        self.h[self.K] = self.pi[rows].sum()
        self.keys.add(key)
        self.K += 1
        return True

    def compact(self):
        """Keep only the master's passive set (its support), in the factor's order, so the factor stays valid."""
        keep = np.array(self.cm.ch.idx, dtype=np.int64)
        k = keep.shape[0]
        self.T[:k] = self.T[keep]
        self.h[:k] = self.h[keep]
        self.cm.x = self.cm.x[keep]
        self.cm.ch.idx = list(range(k))
        self.K = k
        self.keys = {self.T[i].tobytes() for i in range(k)}

    def master(self):
        t = pc()
        if self.K:
            x, _sup = self.cm.solve(self.Q, self.h[:self.K])
            nz = np.nonzero(x > 0)[0]
            eta = np.bincount(self.T[nz].ravel(), weights=np.repeat(x[nz], self.J), minlength=self.I)
        else:
            eta = np.zeros(self.I)
        self.t["master"] += pc() - t
        return eta

    def price(self, s, target=None):
        t = pc()
        u = np.ascontiguousarray(s, dtype=np.float64)
        if target is not None and hasattr(self.pricer, "price_target"):
            v, rows = self.pricer.price_target(u, target)       # SCD's pricing: the heuristic, then their IP
        else:
            v, rows = self.pricer.price(u)
        self.t["pricing"] += pc() - t
        self.n_price += 1
        return float(v), rows


def cg(pool, pi, stop_dist):
    """SCD's loop: while the master distance > stop_dist, price; a type with score >= target + 1e-6 enters."""
    pool.set_pi(pi)
    eta = pool.master()
    s = pi - eta
    dist = float(s @ s)
    cols, end = 0, "distance"
    while dist > stop_dist:
        target = float(s @ eta)
        v, rows = pool.price(s, target)
        if v < target + RC_TOL:
            end = "priced"
            break
        if not pool.add(rows):
            end = "repeat"
            break
        cols += 1
        eta = pool.master()
        s = pi - eta
        dist = float(s @ s)
    return dist, eta, cols, end


# ---------------------------------------------------------------------------------------------------- the test
def run(inp, out, K, first, last, device, reps, seed, ub, keep, verify, pricing="flow", threads=16, tau_reps=None,
        workers=0):
    tau_reps = reps if tau_reps is None else tau_reps
    rec = {"instance": f"KS data {1900 + first}-{1900 + last}, {K} goods", "device": device, "reps": reps,
           "tau_reps": tau_reps, "seed": seed, "upper_bound_stop": ub, "keep": keep, "pricing": pricing,
           "workers": workers, "machine": machine.describe(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "published": PUBLISHED.get((first, last))}
    warmup(device)
    t = {}
    t0 = pc()
    inst, budgets, med = block(inp, K, first, last)
    ta = pc()
    wp = start_pool(workers, budgets, med, inst.I_j)        # re-estimates for tau and the draws; starts during J_N
    t["start_workers"] = pc() - ta
    rum = SarpRUM(inst)
    g = rum.sparse_graph()
    if pricing == "scd":                     # SCD's own pricing: best insertion, then their IP (Gurobi for CPLEX)
        from .scd_pricing import SCDPricer
        pricer = SCDPricer(inst, seed=seed, threads=threads)
        pricer.price(np.zeros(inst.I))
        pricer.stats = {k: 0 if isinstance(v, int) else 0.0 for k, v in pricer.stats.items()}
        rec.update({"ip_rows": pricer.n_rows, "ip_vars": pricer.n_vars, "gurobi_threads": threads})
    else:
        pricer = rum._pricer(f"sparse_{device}")
        pricer.price(np.zeros(inst.I))

    def pstats():
        return dict(pricer.stats) if pricing == "scd" else {}
    N = int(sum(sp.shape[0] for _pl, sp, _z in budgets))
    t["setup"] = pc() - t0 - t["start_workers"]
    rec.update({"J": inst.J, "K": inst.K, "I": inst.I, "I_j": [int(v) for v in inst.I_j], "N": N,
                "graph": g.stats(), "layer_widths": g.widths})
    print(rec["instance"], f"J={inst.J} I={inst.I} N={N}", g.stats(), flush=True)

    ta = pc()
    pihat = pihat_endogenous(budgets, med, inst.I_j)
    t["pihat"] = pc() - ta

    ta = pc()
    pool = Pool(inst, pricer)                                    # steps 2 and 5 share their columns (pattern_set)
    d, nu_hat, cols, end = cg(pool, pihat, DIST_J)
    t["J_N"] = pc() - ta
    JN = d * N
    rec["J_N"] = {"value": JN, "value_as_published": JN / DEG, "distance_sq": d, "columns": cols, "end": end,
                  "time": t["J_N"], "master_s": pool.t["master"], "pricing_s": pool.t["pricing"], "pricer": pstats()}
    print(f"J_N = {JN:.4f}, {JN / DEG:.4f} as published (N/3) (|pihat - A nu|^2 = {d:.9f}), {cols} columns, {end}, "
          f"{t['J_N']:.2f} s", flush=True)

    ta = pc()
    tau, nmin = compute_tau(np.random.default_rng([seed, 1]), budgets, med, inst.I_j, tau_reps, pool=wp)
    t["tau"] = pc() - ta
    ta = pc()
    TT, restarts = tau_types(np.random.default_rng([seed, 2]), inst, 1000)
    abar = np.bincount(TT.ravel(), minlength=inst.I) / TT.shape[0]
    t["tau_set"] = pc() - ta
    print(f"tau = {tau:.6f} (n = {nmin:.2f}), {t['tau']:.1f} s; 1,000 tightening types "
          f"({len(set(map(bytes, TT)))} distinct, {restarts} restarts), {t['tau_set']:.1f} s", flush=True)

    ta = pc()
    d2, nu_tight, cols2, end2 = cg(pool, pihat - tau * abar, DIST_J)
    t["tightened"] = pc() - ta
    rec["tightening"] = {"tau": tau, "n_min": nmin, "tau_types": int(TT.shape[0]),
                         "tau_types_distinct": len(set(map(bytes, TT))), "tau_type_restarts": restarts,
                         "J_tight": d2 * N, "columns": cols2, "end": end2, "time": t["tightened"], "pricer": pstats()}
    print(f"tightened: J = {d2 * N:.4f}, {cols2} more columns, {end2}, {t['tightened']:.2f} s", flush=True)

    ta = pc()
    BS = pihat_draws(np.random.default_rng([seed, 3]), budgets, med, inst.I_j, reps, pool=wp)
    t["bootstrap_pihat"] = pc() - ta
    ta = pc()
    stop_pool(wp)                                                # the loop itself runs in this process
    t["stop_workers"] = pc() - ta
    print(f"{reps} bootstrap pihats, {t['bootstrap_pihat']:.1f} s", flush=True)

    ta = pc()
    if keep == "all":
        bs = Pool(inst, pricer)                                  # QP_CG_Bootstrap: its own master, no columns
    else:                                                        # each solve starts from the last one's support
        bs = pool
        bs.compact()
    stop = (JN / N - UB_SHIFT + DIST_BS) if ub else DIST_BS
    Jm, per = np.zeros(reps), []
    for m in range(reps):
        tm = pc()
        dm, _e, cm_, endm = cg(bs, BS[m] - pihat + nu_tight, stop)
        if keep == "support":
            bs.compact()
        Jm[m] = dm * N
        per.append((m, round(pc() - tm, 6), cm_, endm, bs.K, float(Jm[m])))
        if (m + 1) % 100 == 0:
            done = pc() - ta
            print(f"  draw {m + 1:5d}  {done:8.2f} s  columns {bs.K}  ub stops "
                  f"{sum(1 for r in per if r[3] == 'distance')}  J* >= J_N so far {int((Jm[:m + 1] >= JN).sum())}",
                  flush=True)
    t["bootstrap_cg"] = pc() - ta
    t["total"] = pc() - t0
    p = float(np.mean(Jm >= JN))
    ends = {k: sum(1 for r in per if r[3] == k) for k in ("distance", "priced", "repeat")}
    cols_added = int(sum(r[2] for r in per))
    check_rows = []                          # the warm-started draws against a cold start (fresh master, no columns)
    for m in [r[0] for r in per if r[3] == "priced"][:verify]:
        cold = Pool(inst, rum._pricer("sparse_cpu"))
        dc, _e, cc, ec = cg(cold, BS[m] - pihat + nu_tight, DIST_BS)
        check_rows.append({"draw": m, "warm": float(Jm[m]), "cold": dc * N, "cold_columns": cc, "cold_end": ec})
    if check_rows:
        print("cold-start check (J* warm vs cold):",
              [(c["draw"], round(c["warm"], 6), round(c["cold"], 6)) for c in check_rows], flush=True)
    rec["bootstrap"] = {"p_value": p, "keep": keep, "columns_added": cols_added, "columns_at_end": bs.K,
                        "ends": ends, "time": t["bootstrap_cg"], "cold_start_check": check_rows,
                        "master_s": bs.t["master"], "pricing_s": bs.t["pricing"], "rhs_s": bs.t["rhs"],
                        "pricing_calls": bs.n_price, "J_star_quantiles": {
                            q: float(np.quantile(Jm, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
                        "pricer_total": pstats(), "per_draw": per}
    if pricing == "scd":
        print("SCD pricing over the whole test:", {k: round(v, 2) if isinstance(v, float) else v
                                                   for k, v in pricer.stats.items()}, flush=True)
    rec["times"] = t
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"p = {p:.3f}; bootstrap loop {t['bootstrap_cg']:.2f} s ({cols_added} columns added, ends {ends}, master "
          f"{bs.t['master']:.2f} s, pricing {bs.t['pricing']:.2f} s, {bs.n_price} sweeps); total {t['total']:.1f} s",
          flush=True)
    if out:
        with open(out, "w", newline="\n") as f:
            json.dump(rec, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return rec


def scd_bootstrap_test(inp, out=None, reps=1000, threads=16, seed=0, K=3, first=75, last=99, tau_reps=None,
                       workers=16):
    """SCD's bootstrap test as in their Table II ("Heur.-Upper Bounds"): their pricing (best insertion, then their
    IP in Gurobi with `threads` threads), every column kept for the later draws, the upper-bound stop; on the KS data
    files in inp (data/ks_fes: <K>goods-p<YY>.csv, <K>goods-q<YY>.csv), years 19<first>-19<last>. The pihat
    re-estimates for tau and the draws run on `workers` processes (0: in this process; the same numbers either way).
    Returns the record (also written to out when given): J_N, tau, p_value, the times of every step, one row per
    draw."""
    return run(inp, out, K, first, last, "cpu", reps, seed, True, "all", 0, pricing="scd", threads=threads,
               tau_reps=tau_reps, workers=workers)


def scd_distance(inst, pihat, pricing="scd", threads=16, seed=0, N=None):
    """The distance on the cone (KS's J_N problem) by SCD's column generation (QP_CG_Untightened): from no columns,
    with their pricing (pricing="scd": best insertion, then their IP in Gurobi with `threads` threads) or ours
    ("flow"), until no type scores target + 1e-6 or the squared distance is <= 1e-8. inst is a solver.Instance and
    pihat a vector in its (KS) order. Returns a dict: distance_sq, distance, columns, end, time (the column
    generation), setup_s (building the pricer), master_s, pricing_s, eta (the fitted point), and for pricing="scd"
    the heuristic and IP counts; J_N = N * distance_sq when N (the number of observations) is given."""
    pihat = np.asarray(pihat, dtype=np.float64)
    warmup("cpu")
    t0 = pc()
    if pricing == "scd":
        from .scd_pricing import SCDPricer
        pricer = SCDPricer(inst, seed=seed, threads=threads)
    elif pricing == "flow":
        pricer = SarpRUM(inst)._pricer("sparse_cpu")
    else:
        raise ValueError(f'pricing must be "scd" or "flow"; got {pricing!r}')
    t1 = pc()
    pool = Pool(inst, pricer)
    d, eta, cols, end = cg(pool, pihat, DIST_J)
    out = {"distance_sq": d, "distance": float(np.sqrt(d)), "columns": cols, "end": end, "time": pc() - t1,
           "setup_s": t1 - t0, "master_s": pool.t["master"], "pricing_s": pool.t["pricing"], "eta": eta}
    if N is not None:
        out["J_N"] = d * N
    if pricing == "scd":
        out["pricer"] = dict(pricer.stats)
    return out


def check(inp, K):
    """J_N on the blocks with a published value (CPU pricing)."""
    warmup("cpu")
    for (first, last), (Jp, pp, _tp) in sorted(PUBLISHED.items(), key=lambda kv: (kv[0][1] - kv[0][0], kv[0])):
        t0 = pc()
        inst, budgets, med = block(inp, K, first, last)
        pihat = pihat_endogenous(budgets, med, inst.I_j)
        N = int(sum(sp.shape[0] for _pl, sp, _z in budgets))
        pool = Pool(inst, SarpRUM(inst)._pricer("sparse_cpu"))
        d, _eta, cols, end = cg(pool, pihat, DIST_J)
        print(f"{1900 + first}-{1900 + last}  I={inst.I:4d}  J_N ours (N/3) {d * N / DEG:8.3f}  SCD {Jp:6.2f}  "
              f"(N {d * N:8.3f}; {cols} columns, {end}, {pc() - t0:.2f} s)", flush=True)


def main():
    import sys
    a = sys.argv[1:]
    opt = {k[2:]: v for k, _, v in (x.partition("=") for x in a if x.startswith("--") and "=" in x)}
    K = int(opt.get("K", 3))
    if "--check" in a:
        return check(a[0], K)
    run(a[0], a[1], K, int(opt.get("first", 75)), int(opt.get("last", 99)), opt.get("device", "cpu"),
        int(opt.get("reps", 1000)), int(opt.get("seed", 0)), "--no-ub" not in a, opt.get("keep", "support"),
        int(opt.get("verify", 10)), pricing=opt.get("pricing", "flow"), threads=int(opt.get("threads", 16)),
        tau_reps=int(opt["tau-reps"]) if "tau-reps" in opt else None, workers=int(opt.get("workers", 0)))


if __name__ == "__main__":
    main()
