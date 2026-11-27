"""The shared steps of SCD's test (the pihat estimator and its re-estimates, tau, the tightening set): the plain port
(as it was at commit b0e54d4, kept in tests/test_existing_methods.py) against existing_methods/scd_test.py now, on
the KS data 1975-1999 with 3 goods: their times, where each one's time goes, and that the numbers are the same.

  tightening set  1,000 types for 5 seeds: plain and compiled, identical types; the plain loop's pieces (a timed
                  copy, the same random stream): building scipy's sparse matrix, scipy's strong components, listing
                  the cyclic components, the repair, the random draws, the loop;
  estimator       one re-estimate in this process, plain and new, identical numbers; the new one's pieces;
  tau             1,000 re-estimates: plain in this process, new in this process, new on --workers processes
                  (with the time to start them), identical tau; the 1,000 draws' pihats on the workers.

Usage (from analysis/): python -I shared_steps.py <input_dir> <out_json> [--workers=16]
"""
import json
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, "..")
sys.path.insert(0, "../tests")
from existing_methods import scd_test as S  # noqa: E402
from solver import machine  # noqa: E402
from test_existing_methods import pihat_plain, tau_types_plain  # noqa: E402

pc = time.perf_counter


def tau_set_pieces(rng, inst, n):
    """tau_types_plain with a timer around each piece (the same operations, the same random stream)."""
    T = {}

    def add(k, dt):
        T[k] = T.get(k, 0.0) + dt
    J = inst.J
    bits = [((inst.masks[inst.offs[j]:inst.offs[j + 1]].astype(np.int64)[:, None] >> np.arange(J)) & 1)
            for j in range(J)]
    out = np.empty((n, J), dtype=np.int64)
    got, rounds, repairs = 0, [], 0
    t_all = pc()
    while got < n:
        t = pc()
        chosen = np.array([rng.integers(inst.I_j[j]) for j in range(J)])
        add("random", pc() - t)
        t = pc()
        rp = np.array([bits[j][chosen[j]] for j in range(J)])
        add("loop", pc() - t)
        for step in range(10_000):
            t = pc()
            g = csr_matrix(rp)
            add("sparse_matrix", pc() - t)
            t = pc()
            ncomp, lab = connected_components(g, directed=True, connection="strong")
            add("strong_components", pc() - t)
            if ncomp == J:
                out[got] = np.asarray(inst.offs[:J], dtype=np.int64) + chosen
                got += 1
                rounds.append(step + 1)
                break
            for comp in range(ncomp):
                t = pc()
                scc = np.nonzero(lab == comp)[0]
                big = scc.size > 1
                add("cyclic_components", pc() - t)
                if big:
                    t = pc()
                    bud = int(scc[rng.integers(scc.size)])
                    add("random", pc() - t)
                    t = pc()
                    Pb, cur = bits[bud], rp[bud]
                    score = ((cur == 1) & (Pb == 0)).sum(1) + 5 * ((cur == 0) & (Pb == 1)).sum(1)
                    score = score + 999 * (Pb[:, scc] == cur[scc]).all(1)
                    new = int(np.argmin(score))
                    chosen[bud], rp[bud] = new, Pb[new]
                    add("repair", pc() - t)
                    repairs += 1
    total = pc() - t_all
    T["loop"] = T.get("loop", 0.0) + total - sum(T.values())
    return out, {"total_s": total, "pieces_s": T, "rounds": int(sum(rounds)), "rounds_per_type_mean": float(np.mean(rounds)),
                 "rounds_per_type_median": float(np.median(rounds)), "rounds_per_type_max": int(max(rounds)),
                 "repairs": repairs}


def estimator_pieces(samples, med, I_j):
    """S.pihat_endogenous with a timer around each piece (the same calls), per budget."""
    T = {}

    def add(k, dt):
        T[k] = T.get(k, 0.0) + dt
    outs = []
    with S.one_blas_thread():
        for budgets in samples:
            out = []
            for j, (pl, sp, z) in enumerate(budgets):
                t = pc()
                N = sp.shape[0]
                r = np.cumprod(np.column_stack([np.ones(N)] + [z] * S.DEG), axis=1)
                R = r.T @ r
                add("income basis", pc() - t)
                t = pc()
                G = S._cdf_sums(sp, r)
                add("sort by spending, running sums (compiled)", pc() - t)
                t = pc()
                x = np.linalg.inv(R) @ G.T
                eps = np.einsum("nk,kn->n", r, x)
                add("fit ε", pc() - t)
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
                add("truncate ε", pc() - t)
                t = pc()
                ls = np.log(sp)
                Lp = [ls ** k for k in range(S.DEG + 1)]
                Ep = [e ** k for k in range(S.DEG + 1)]
                s = np.empty((N, len(S.TERMS)))
                for cc, (k, l) in enumerate(S.TERMS):
                    s[:, cc] = Lp[k] * Ep[l]
                Sm = s.T @ s
                add("the 10 basis terms", pc() - t)
                t = pc()
                M = np.empty((I_j[j], len(S.TERMS)))
                for cc in range(len(S.TERMS)):
                    M[:, cc] = np.bincount(pl, weights=s[:, cc], minlength=I_j[j])
                add("sums per patch", pc() - t)
                t = pc()
                nz = M[:, 0] != 0.0
                pi = np.zeros(I_j[j])
                if nz.any():
                    xx, piv = S._qr_solve(Sm, M[nz].T)
                    alpha = np.empty((len(S.TERMS), int(nz.sum())))
                    alpha[piv] = xx
                    dvec = np.array([med[j] ** k / (l + 1.0) for k, l in S.TERMS])
                    pi[nz] = dvec @ alpha
                out.append(np.clip(pi, 0.0, 1.0))
                add("QR solve (LAPACK)", pc() - t)
            outs.append(np.concatenate(out))
    return outs, T


def main():
    a = sys.argv[1:]
    inp, out = a[0], a[1]
    opt = {k[2:]: v for k, _, v in (x.partition("=") for x in a if x.startswith("--") and "=" in x)}
    workers = int(opt.get("workers", 16))
    rec = {"instance": "KS data 1975-1999, 3 goods", "machine": machine.describe(), "workers": workers,
           "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    inst, budgets, med = S.block(inp, 3, 75, 99)
    S.tau_types(np.random.default_rng([9, 2]), inst, 5)                     # load the compiled kernels
    S.pihat_draws(np.random.default_rng([9, 1]), budgets, med, inst.I_j, 3)

    # ---------------------------------------------------------------- the tightening set
    seeds = []
    for seed in range(5):
        t = pc()
        TTp, rp_ = tau_types_plain(np.random.default_rng([seed, 2]), inst, 1000)
        tp = pc() - t
        t = pc()
        TTn, rn_ = S.tau_types(np.random.default_rng([seed, 2]), inst, 1000)
        tn = pc() - t
        seeds.append({"seed": seed, "plain_s": tp, "new_s": tn, "identical": bool(np.array_equal(TTp, TTn) and rp_ == rn_)})
        print(f"tightening set, seed {seed}: plain {tp:.2f} s, new {tn:.3f} s, identical {seeds[-1]['identical']}",
              flush=True)
    TTt, pieces = tau_set_pieces(np.random.default_rng([0, 2]), inst, 1000)
    TT0, _r = tau_types_plain(np.random.default_rng([0, 2]), inst, 1000)
    pieces["identical_to_plain"] = bool(np.array_equal(TTt, TT0))
    rec["tau_set"] = {"types": 1000, "seeds": seeds, "plain_pieces": pieces}

    # ---------------------------------------------------------------- the estimator
    rng = np.random.default_rng([0, 1])
    samples = [S.resample(rng, budgets) for _ in range(300)]
    t = pc()
    P = [pihat_plain(b, med, inst.I_j) for b in samples]
    tp = pc() - t
    t = pc()
    with S.one_blas_thread():
        Nw = [S.pihat_endogenous(b, med, inst.I_j) for b in samples]
    tn = pc() - t
    t = pc()
    Nm = [S.pihat_endogenous(b, med, inst.I_j) for b in samples]           # the library's own BLAS threads
    tm = pc() - t
    Tm, T = estimator_pieces(samples, med, inst.I_j)
    same = all(np.array_equal(x, y) for x, y in zip(P, Nw)) and all(np.array_equal(x, y) for x, y in zip(P, Nm)) \
        and all(np.array_equal(x, y) for x, y in zip(P, Tm))
    rec["estimator"] = {"samples": len(samples), "plain_ms": 1e3 * tp / len(samples), "new_ms": 1e3 * tn / len(samples),
                        "new_ms_blas_threads": 1e3 * tm / len(samples), "identical": bool(same),
                        "new_pieces_us_per_budget": {k: 1e6 * v / (len(samples) * inst.J) for k, v in T.items()}}
    print(f"estimator: plain {rec['estimator']['plain_ms']:.2f} ms, new {rec['estimator']['new_ms']:.2f} ms "
          f"(with BLAS's own threads {rec['estimator']['new_ms_blas_threads']:.2f} ms), identical {same}", flush=True)

    # ---------------------------------------------------------------- tau: 1,000 re-estimates
    t = pc()                                                                 # as the plain port ran: BLAS's threads
    Dp = np.stack([pihat_plain(S.resample(r_, budgets), med, inst.I_j) for r_ in [np.random.default_rng([0, 1])]
                   for _ in range(1000)])
    tp = pc() - t
    t = pc()
    tau_n = S.compute_tau(np.random.default_rng([0, 1]), budgets, med, inst.I_j, 1000)
    tn = pc() - t
    t = pc()
    wp = S.start_pool(workers, budgets, med, inst.I_j)
    wp.map(int, range(4 * workers))                                          # until every worker is up
    ts = pc() - t
    t = pc()
    tau_w = S.compute_tau(np.random.default_rng([0, 1]), budgets, med, inst.I_j, 1000, pool=wp)
    tw = pc() - t
    t = pc()
    Dw = S.pihat_draws(np.random.default_rng([0, 3]), budgets, med, inst.I_j, 1000, pool=wp)
    td = pc() - t
    S.stop_pool(wp)
    Dd = S.pihat_draws(np.random.default_rng([0, 3]), budgets, med, inst.I_j, 1000)
    var = Dp.var(axis=0)
    offs = np.r_[0, np.cumsum(inst.I_j)]
    n = np.array([inst.I_j[j] / var[offs[j]:offs[j + 1]].sum() for j in range(inst.J)])
    tau_p = float(np.sqrt(np.log(n.min()) / n.min()))
    rec["tau"] = {"plain_s": tp, "new_s": tn, "workers_s": tw, "start_workers_s": ts, "draws_1000_workers_s": td,
                  "tau": tau_n[0], "identical": bool(tau_p == tau_n[0] == tau_w[0]),
                  "draws_identical": bool(np.array_equal(Dw, Dd))}
    print(f"tau: plain {tp:.2f} s, new {tn:.2f} s, {workers} workers {tw:.2f} s (+ {ts:.2f} s to start them); "
          f"identical {rec['tau']['identical']}; the draws' 1,000 pihats on the workers {td:.2f} s, identical "
          f"{rec['tau']['draws_identical']}", flush=True)
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(out, "w", newline="\n") as f:
        json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
