"""SCD's bootstrap test (scd_bootstrap.py, the step-by-step port of their C++) with the speed-ups of
docs/speedup.html built in. The statistic, tau, the tightening and SCD's stops are unchanged; added:

  enter-only master   only the priced type enters the bootstrap's cone master, followed by Lawson-Hanson's inner
                      ratio steps; the stored columns are not rescanned (pricing is exact over every rational type,
                      so a stored column that should re-enter is priced again);
  lower-bound stop    a draw also ends once the polar-cone bound from its pricing sweep shows J* > J_N (SCD's
                      upper-bound stop ends it once J* < J_N is shown); the p-value only needs that comparison;
  fixed warm start    every draw starts from the tightened solve's support, so the draws are independent ...
  worker processes    ... and run in parallel, one process per physical core; the 2,000 pihat re-estimations (tau
                      and the bootstrap draws) run on the same workers. The workers start first, so their start-up
                      (imports, numba compiling) overlaps the main process's pihat, J_N and tightening set.

Draws. --draws=seeded (default): draw m has its own random stream ([seed, 1, m] for tau's re-estimations,
[seed, 3, m] for the bootstrap), so each worker makes its own draws and the result does not depend on the number of
workers. --draws=reference: scd_bootstrap.py's sequential streams, so the decisions J* >= J_N can be checked draw
for draw against SCD's method on the same draws, ../final_results/flow_results/scd_method_ks3_keep_all_100.json (first 100 draws); the
main process steps each stream and hands every resample's state to a worker (scd_bootstrap.pihat_draws), so these
re-estimations run in parallel too, with the same numbers.

Device. --device=cpu (default): every pricing call is the CPU sweep, and the draws are solved on the workers.
--device=gpu: every pricing call is the GPU sweep (flow_cg's SparseGPU) in the main process, the only process that
uses the GPU; the draws are therefore solved one after another in the main process, and the workers do only the pihat
re-estimations. Everything but pricing runs on the CPU either way.

The shared steps (the tightening set, the pihat estimator) are scd_bootstrap's: compiled where that keeps their
numbers, the same for SCD's method and this one.

Worker processes: DEFAULT_WORKERS = 16, one per physical core of the machine these results come from (AMD Ryzen 9
9950X). Choose another number with --workers=N or bootstrap_test(..., workers=N); 0 runs everything in the main
process (the algorithmic speed-ups alone); a number above the machine's CPU count is capped to it.

Usage (from analysis/):
  python -I bootstrap_fast.py <input_dir> <out_json> [--workers=16] [--draws=seeded|reference] [--reps=1000]
                              [--seed=0] [--master=enter|lh] [--no-lb] [--device=cpu|gpu]
or from Python (under `if __name__ == "__main__":`, as the workers are spawned processes):
  from bootstrap_fast import bootstrap_test
  rec = bootstrap_test("../data/ks_fes", workers=8)     # rec["p_value"], rec["times"], rec["per_draw"], ...
"""
import json
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "..")
import master_whatif as MW  # noqa: E402
import profile_bootstrap as P  # noqa: E402
import scd_bootstrap as B  # noqa: E402
from solver import SarpRUM, machine  # noqa: E402

pc = time.perf_counter
REF = "../final_results/flow_results/scd_method_ks3_keep_all_100.json"     # SCD's method on the first 100 reference draws
DEFAULT_WORKERS = 16        # worker processes: one per physical core of the AMD Ryzen 9 9950X the results come from
_W = {}


def resolve_workers(workers):
    """The number of worker processes to start: an int >= 0 (0 = none), at most the machine's CPU count."""
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or workers < 0:
        raise ValueError(f"workers must be an integer >= 0 (0 = everything in this process); got {workers!r}")
    cpus = os.cpu_count() or 1
    if workers > cpus:
        print(f"workers={workers} is more than this machine's {cpus} CPUs; using {cpus}", flush=True)
        return cpus
    return int(workers)


# ---------------------------------------------------------------------------------------------------- one draw
def solve_draw(pool, pi, stop, d_JN, lb, mode, sn):
    """One bootstrap draw from the snapshot sn: (distance, lower bound or None, columns, end)."""
    P.restore(pool, sn)
    if mode == "enter":
        d, cols, end = MW.cg_enter(pool, pi, stop, d_JN if lb else None)
        lbv = None
    elif lb:
        d, lbv, cols, end = P.cg_lb(pool, pi, stop, d_JN)
    else:
        d, _e, cols, end = B.cg(pool, pi, stop)
        lbv = None
    return d, lbv, cols, end


def solve_tight(pool, pi, mode):
    """J_N or the tightened solve (SCD's QP_CG_Untightened stop) with the chosen master."""
    if mode == "enter":
        d, cols, end = MW.cg_enter(pool, pi, B.DIST_J)
        return d, MW.eta_of(pool), cols, end
    return B.cg(pool, pi, B.DIST_J)


# ---------------------------------------------------------------------------------------------------- workers
def _init(inp, K, first, last, seed):
    inst, budgets, med = B.block(inp, K, first, last)
    B.pool_init(budgets, med, inst.I_j)           # the re-estimates of the reference draws (B.pihat_draws)
    pricer = SarpRUM(inst)._pricer("sparse_cpu")
    pricer.price(np.zeros(inst.I))
    _W.update(inst=inst, budgets=budgets, med=med, pricer=pricer, pool=B.Pool(inst, pricer), seed=seed,
              payload=None)
    pool = B.Pool(inst, pricer)                   # compile the master's numba code on a small throwaway solve
    B.cg(pool, np.full(inst.I, 1.0 / inst.J), 1e-3)


def _tau_draw(m):
    w = _W
    rng = np.random.default_rng([w["seed"], 1, m])
    return m, B.pihat_endogenous(B.resample(rng, w["budgets"]), w["med"], w["inst"].I_j)


def _load(path):
    if _W["payload"] is None or _W["payload"]["path"] != path:
        with np.load(path) as z:
            sn = {"T": z["T"], "K": int(z["K"]), "x": z["x"], "L": z["L"], "idx": [int(i) for i in z["idx"]],
                  "k": int(z["k"])}
            _W["payload"] = {"path": path, "sn": sn, "pihat": z["pihat"], "nu_tight": z["nu_tight"],
                             "d_JN": float(z["d_JN"]), "stop": float(z["stop"]), "lb": bool(z["lb"]),
                             "mode": str(z["mode"])}
    return _W["payload"]


def _boot_draw(task):
    m, path, piv = task
    t = pc()
    pl = _load(path)
    if piv is None:                               # seeded: this worker makes draw m itself
        rng = np.random.default_rng([_W["seed"], 3, m])
        piv = B.pihat_endogenous(B.resample(rng, _W["budgets"]), _W["med"], _W["inst"].I_j) - pl["pihat"] + \
            pl["nu_tight"]
    d, lbv, cols, end = solve_draw(_W["pool"], piv, pl["stop"], pl["d_JN"], pl["lb"], pl["mode"], pl["sn"])
    return m, d, lbv, cols, end, pc() - t


# ---------------------------------------------------------------------------------------------------- main
def bootstrap_test(inp, out=None, workers=DEFAULT_WORKERS, draws="seeded", reps=1000, seed=0, master="enter",
                   lower_bound_stop=True, K=3, first=75, last=99, device="cpu"):
    """SCD's bootstrap test with the speed-ups, on the KS data in inp (years 19<first>-19<last>, K goods). Returns
    the record (also written to out when given): J_N, tau, p_value, the times of every step, one row per draw.
    device="gpu" prices on the GPU in this process (the draws are then solved here, one after another)."""
    if draws not in ("seeded", "reference"):
        raise ValueError(f'draws must be "seeded" or "reference"; got {draws!r}')
    if master not in ("enter", "lh"):
        raise ValueError(f'master must be "enter" or "lh"; got {master!r}')
    if device not in ("cpu", "gpu"):
        raise ValueError(f'device must be "cpu" or "gpu"; got {device!r}')
    requested = workers
    workers = resolve_workers(workers)
    mode, lb = master, bool(lower_bound_stop)
    rec = {"instance": f"KS data {1900 + first}-{1900 + last}, {K} goods", "workers": workers,
           "workers_requested": requested, "draws": draws, "reps": reps, "seed": seed, "master": mode,
           "lower_bound_stop": lb, "device": device, "machine": machine.describe(), "cpu_count": os.cpu_count(),
           "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    t = {}
    t0 = pc()
    wp = None
    if workers > 0:                               # start the workers now: their start-up overlaps the steps below
        wp = B.spawn_pool(workers, _init, (inp, K, first, last, seed))     # one BLAS thread per worker
    t["start_workers"] = pc() - t0                # the main process's part; the workers' own start-up overlaps
    ta = pc()
    B.warmup(device)                              # compile the solver's numba code (and the GPU kernels)
    t["compile"] = pc() - ta
    ta = pc()
    inst, budgets, med = B.block(inp, K, first, last)
    pricer = SarpRUM(inst)._pricer(f"sparse_{device}")
    pricer.price(np.zeros(inst.I))
    N = int(sum(sp.shape[0] for _pl, sp, _z in budgets))
    pihat = B.pihat_endogenous(budgets, med, inst.I_j)
    t["setup_and_pihat"] = pc() - ta
    ta = pc()
    pool = B.Pool(inst, pricer)
    d, _eta, cols, end = solve_tight(pool, pihat, mode)
    JN, d_JN = d * N, d
    t["J_N"] = pc() - ta
    ta = pc()
    TT, _r = B.tau_types(np.random.default_rng([seed, 2]), inst, 1000)
    abar = np.bincount(TT.ravel(), minlength=inst.I) / TT.shape[0]
    t["tau_set"] = pc() - ta
    ta = pc()
    if draws == "reference" or wp is None:
        if draws == "reference":
            tau, nmin = B.compute_tau(np.random.default_rng([seed, 1]), budgets, med, inst.I_j, 1000, pool=wp)
        else:
            with B.one_blas_thread():
                D = np.stack([_tau_local(seed, m, budgets, med, inst.I_j) for m in range(1000)])
            tau, nmin = _tau_from(D, inst.I_j)
    else:
        D = np.empty((1000, inst.I))
        for m, v in wp.imap_unordered(_tau_draw, range(1000), chunksize=8):
            D[m] = v
        tau, nmin = _tau_from(D, inst.I_j)
    t["tau"] = pc() - ta
    ta = pc()
    d2, nu_tight, cols2, end2 = solve_tight(pool, pihat - tau * abar, mode)
    t["tightened"] = pc() - ta
    stop = d_JN - B.UB_SHIFT + B.DIST_BS
    pool.compact()
    sn = P.snapshot(pool)
    rec.update({"N": N, "J_N": JN, "J_N_as_published": JN / B.DEG, "tau": tau, "n_min": nmin,
                "J_tight": d2 * N, "columns_J_N": cols, "columns_tightened": cols2})
    print(f"J_N {JN:.4f} ({JN / B.DEG:.4f} as published), tau {tau:.6f}; tightened {d2 * N:.4f}", flush=True)
    ta = pc()
    piv = None
    if draws == "reference":
        D = B.pihat_draws(np.random.default_rng([seed, 3]), budgets, med, inst.I_j, reps, pool=wp)
        piv = [D[m] - pihat + nu_tight for m in range(reps)]
    t["draws_pihat"] = pc() - ta                  # reference draws only (seeded: inside the loop, on the workers)
    tmp = tempfile.mkdtemp(prefix="bootfast_")
    try:
        ta = pc()
        path = os.path.join(tmp, "payload.npz")
        np.savez(path, T=sn["T"], K=sn["K"], x=sn["x"], L=sn["L"], idx=np.array(sn["idx"]), k=sn["k"], pihat=pihat,
                 nu_tight=nu_tight, d_JN=d_JN, stop=stop, lb=lb, mode=mode)
        t["write_warm_start"] = pc() - ta
        ta = pc()
        rows = []
        if wp is not None and device == "cpu":
            tasks = [(m, path, None if piv is None else piv[m]) for m in range(reps)]
            rows = list(wp.imap_unordered(_boot_draw, tasks, chunksize=4))
        else:                                     # no workers, or GPU pricing: the draws are solved in this process
            _W.update(inst=inst, budgets=budgets, med=med, pricer=pricer, pool=B.Pool(inst, pricer), seed=seed,
                      payload=None)
            rows = [_boot_draw((m, path, None if piv is None else piv[m])) for m in range(reps)]
            if device == "gpu":                   # the loop's pricing calls (Pool times each one)
                rec["loop_pricing"] = {"s": _W["pool"].t["pricing"], "calls": _W["pool"].n_price}
        t["bootstrap_loop"] = pc() - ta
    finally:
        ta = pc()
        if wp is not None:
            wp.close()
            wp.join()
        shutil.rmtree(tmp, ignore_errors=True)
        t["stop_workers"] = pc() - ta
    t["total"] = pc() - t0
    rows.sort()
    dec = [P.decide(r[1], r[4], N, JN) for r in rows]
    p = float(np.mean(dec))
    ends = {e: sum(1 for r in rows if r[4] == e) for e in ("distance", "priced", "lb", "repeat")}
    rec.update({"p_value": p, "ends": ends, "columns": int(sum(r[3] for r in rows)), "times": t,
                "draw_s_sum": float(sum(r[5] for r in rows)),
                "per_draw": [[r[0], r[1] * N, r[2] * r[2] * N if r[2] is not None else None, r[3], r[4],
                              round(r[5], 6)] for r in rows]})
    ref = json.load(open(REF)) if draws == "reference" and os.path.exists(REF) else None
    if ref is not None and reps <= len(ref["bootstrap"]["per_draw"]):
        dec_ref = [q[5] >= ref["J_N"]["value"] for q in ref["bootstrap"]["per_draw"][:reps]]
        rec["same_decisions_as_reference"] = dec == dec_ref
        rec["reference_p"] = float(np.mean(dec_ref))
        print(f"decisions as in {REF}: {dec == dec_ref} (p {p:.3f} vs {np.mean(dec_ref):.3f})", flush=True)
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"p = {p:.3f}; ends {ends}; times " + ", ".join(f"{k} {v:.2f}" for k, v in t.items()), flush=True)
    if out:
        with open(out, "w", newline="\n") as f:
            json.dump(rec, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return rec


def main():
    a = sys.argv[1:]
    opt = {k[2:]: v for k, _, v in (x.partition("=") for x in a if x.startswith("--") and "=" in x)}
    bootstrap_test(a[0], a[1], workers=int(opt.get("workers", DEFAULT_WORKERS)), draws=opt.get("draws", "seeded"),
                   reps=int(opt.get("reps", 1000)), seed=int(opt.get("seed", 0)), master=opt.get("master", "enter"),
                   lower_bound_stop="--no-lb" not in a, device=opt.get("device", "cpu"))


def _tau_local(seed, m, budgets, med, I_j):
    return B.pihat_endogenous(B.resample(np.random.default_rng([seed, 1, m]), budgets), med, I_j)


def _tau_from(D, I_j):
    var = D.var(axis=0)
    offs = np.r_[0, np.cumsum(I_j)]
    n = np.array([I_j[j] / var[offs[j]:offs[j + 1]].sum() for j in range(len(I_j))])
    nmin = float(n.min())
    return float(np.sqrt(math.log(nmin) / nmin)), nmin


if __name__ == "__main__":
    main()
