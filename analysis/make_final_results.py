"""final_results/Numerical1/: the KS bootstrap test as CSV, one row per run (d-rum-testing-gpu's layout).

The experiment: the bootstrap test of Kitamura and Stoye on the KS data 1975-1999 with 3 goods, the first 100
reference draws (seed 0), SCD's method against ours on one machine; ours also on all 1,000 reference draws. The rows
come from the records in final_results/flow_results/:

  scd_method_ks3_keep_all_100.json          SCD's method, no timers (before the shared steps were made faster)
  profile_compare.json  A                   SCD's method with timers around its pieces (the faster shared steps)
  bootstrap_fast_reference_w16_100.json     ours, 16 processes (before the shared steps were made faster)
  profile_compare.json  B0, B1, B2          ours: 1 process, 1 process with timers, 16 processes
  numba_cache.json      off, on             ours, 16 processes, numba's disk cache off and on
  bootstrap_fast_reference_gpu_100.json     ours with GPU pricing (the draws solved in the one process on the GPU)
  bootstrap_fast_reference_w16_1000.json    ours, 16 processes, 1,000 draws
  bootstrap_fast_reference_w0_1000.json     ours, 1 process, 1,000 draws
  ../final_results/IP_results/results/ks3.json              SCD's method with a lower bound, all 1,000 draws, on a cluster node

and the two timed runs' pieces go into a second file. SCD's method was run for 100 draws only, so the 1,000-draw
rows compare their decisions with it on the first 100, and three more rows (status "projected (not run)" and
"published (their machine)") give its 1,000-draw time: projected on this machine from its 100 timed draws
(build_speedup_page.scd_1000_estimate: the draws one after another in one process, as its method runs them, Gurobi
on 16 threads), and as SCD publish it (their Table II). Every run's row has status "measured".

J_N_lb and J_N_ub are the solver's certificate for the statistic on the same pihat (flow_cg's engine with the cone
master; KS's J_N = N * dist^2). It is read from final_results/flow_results/ks3_certificate.json; --recompute-certificate computes it
again (under a second on the CPU) and rewrites that file.

Usage (from analysis/): python -I make_final_results.py [--recompute-certificate]    (writes ../final_results/Numerical1/)
"""
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "..")
import scd_bootstrap as B  # noqa: E402  (existing_methods.scd_test under its old name)
from build_speedup_page import scd_1000_estimate  # noqa: E402  (the page's projection of SCD's 1,000 draws)

RES = "../final_results/flow_results"
OUT = "../final_results/Numerical1"
DATA = "../data/ks_fes"
CPU = "AMD Ryzen 9 9950X (16 cores)"
GPU = "NVIDIA GeForce RTX 5090"
CERT_TOL = 1e-10                    # abs_tol of the certificate (on the distance; rel_tol 0)
CERT = "ks3_certificate.json"       # the certificate's record in final_results/flow_results/
CLUSTER = "../final_results/IP_results/results/ks3.json"    # SCD's method with a lower bound, 1,000 draws, on a cluster node
PUBLISHED = {"J_N": 55.33, "p": 0.492, "loop_s": 58225.0}     # SCD (2021), Table II, KS 1975-1999, 3 goods

COLUMNS = ["experiment", "data", "years", "goods", "J", "I", "N", "reps", "draws", "headline", "status", "method",
           "pricing", "device", "loop_processes", "other_processes", "gurobi_threads", "variant", "J_N", "J_N_published",
           "J_N_lb", "J_N_ub", "dist_lb", "dist_ub", "tau", "n_min", "J_tight", "p_value", "same_decisions_as_scd",
           "draws_lb_stop", "draws_distance_stop", "draws_priced", "columns", "pricing_calls", "loop_pricing_s",
           "compile_s", "setup_pihat_s", "J_N_s", "tau_set_s", "tau_s", "tightened_s", "draws_pihat_s",
           "bootstrap_loop_s", "total_s", "hardware", "record", "when", "note"]


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def certificate(recompute=False):
    """The solver's bracket for J_N's distance on the same pihat (the cone master: KS's J_N = N * dist^2), from
    final_results/flow_results/ks3_certificate.json unless recompute (then computed and written there).

    KS's endogenous pihat does not sum to 1 on a budget (1975: 1.0157), which the cone statistic allows but
    calculate_distance refuses (it checks the sums), so flow_cg's engine is called directly: the same column
    generation, the same certificate (ub = the master's distance, lb = the polar-cone bound of a pricing sweep)."""
    path = os.path.join(RES, CERT)
    if os.path.exists(path) and not recompute:
        return load(CERT)
    from solver import SarpRUM                                  # only here: reading the record needs no solver
    from solver.flow_cg.engine import Run, column_generation
    inst, budgets, med = B.block(DATA, 3, 75, 99)
    pihat = B.pihat_endogenous(budgets, med, inst.I_j)
    N = int(sum(sp.shape[0] for _pl, sp, _z in budgets))
    run, t0 = Run(), time.perf_counter()
    column_generation(SarpRUM(inst)._pricer("sparse_cpu"), pihat, np.ones(inst.I), inst.J, "cone", CERT_TOL, 0.0,
                      t0 + 600, 100_000, run, t0)
    assert run.ub - run.lb <= CERT_TOL, (run.lb, run.ub, run.stop, run.message)
    cert = {"what": "the solver's certificate for the statistic J_N = N * dist^2 on the KS data 1975-1999, 3 goods, "
                    "at KS's pihat: flow_cg's engine with the cone master, abs_tol 1e-10 (rel 0); the true distance "
                    "lies in [lb, ub]",
            "computed_by": "analysis/make_final_results.py certificate(); python -I make_final_results.py "
                           "--recompute-certificate computes it again",
            "recorded": time.strftime("%Y-%m-%d %H:%M:%S"), "N": N, "I": inst.I, "J": inst.J, "lb": run.lb,
            "ub": run.ub, "J_N_lb": N * run.lb ** 2, "J_N_ub": N * run.ub ** 2, "abs_tol": CERT_TOL}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cert, f, indent=1)
    return cert


def scd_decisions(rec):
    JN = rec["J_N"]["value"]
    return [q[5] >= JN for q in rec["bootstrap"]["per_draw"]]


def our_decisions(rec):
    """profile_bootstrap.decide on the per-draw rows (J* = the draw's distance^2 * N, its end)."""
    JN = rec["J_N"]
    return [q[4] == "lb" or (q[4] != "distance" and q[1] >= JN) for q in rec["per_draw"]]


def scd_row(rec, compile_before, variant, record, headline, note):
    t, bs = rec["times"], rec["bootstrap"]
    ends = bs["ends"]
    total = t["total"] + (compile_before or 0.0)
    return {"method": "SCD's method", "pricing": "best insertion, then SCD's integer program (Gurobi)",
            "device": "CPU", "loop_processes": 1, "other_processes": rec.get("workers") or 1,
            "gurobi_threads": rec["gurobi_threads"], "variant": variant, "J_N": rec["J_N"]["value"],
            "J_N_published": rec["J_N"]["value_as_published"], "tau": rec["tightening"]["tau"],
            "n_min": rec["tightening"]["n_min"], "J_tight": rec["tightening"]["J_tight"], "p_value": bs["p_value"],
            "draws_lb_stop": 0, "draws_distance_stop": ends.get("distance", 0), "draws_priced": ends.get("priced", 0),
            "columns": bs["columns_added"], "pricing_calls": bs["pricing_calls"], "compile_s": compile_before,
            "setup_pihat_s": t["setup"] + t["pihat"], "J_N_s": t["J_N"], "tau_set_s": t["tau_set"], "tau_s": t["tau"],
            "tightened_s": t["tightened"], "draws_pihat_s": t["bootstrap_pihat"], "bootstrap_loop_s": t["bootstrap_cg"],
            "total_s": total, "hardware": CPU, "record": record, "when": rec["started"], "headline": headline,
            "note": note, "reps": rec["reps"], "_decisions": scd_decisions(rec)}


def ours_row(rec, variant, record, headline, note, device="CPU", loop_processes=None):
    t, ends = rec["times"], rec["ends"]
    row = {"method": "ours", "pricing": "flow_cg longest path (exact)", "device": device,
           "loop_processes": loop_processes if loop_processes is not None else max(rec["workers"], 1),
           "other_processes": max(rec["workers"], 1), "gurobi_threads": "", "variant": variant, "J_N": rec["J_N"],
           "J_N_published": rec["J_N_as_published"], "tau": rec["tau"], "n_min": rec["n_min"],
           "J_tight": rec["J_tight"], "p_value": rec["p_value"], "draws_lb_stop": ends.get("lb", 0),
           "draws_distance_stop": ends.get("distance", 0), "draws_priced": ends.get("priced", 0),
           "columns": rec["columns"], "pricing_calls": "", "compile_s": t.get("compile", ""),
           "setup_pihat_s": t["setup_and_pihat"], "J_N_s": t["J_N"], "tau_set_s": t["tau_set"], "tau_s": t["tau"],
           "tightened_s": t["tightened"], "draws_pihat_s": t.get("draws_pihat", t.get("bootstrap_pihat_in_main")),
           "bootstrap_loop_s": t["bootstrap_loop"], "total_s": t["total"],
           "hardware": CPU if device == "CPU" else f"{CPU}; {GPU} (pricing)", "record": record,
           "when": rec["started"], "headline": headline, "note": note, "reps": rec["reps"],
           "_decisions": our_decisions(rec)}
    if "loop_pricing" in rec:
        row["pricing_calls"] = rec["loop_pricing"]["calls"]
        row["loop_pricing_s"] = rec["loop_pricing"]["s"]
    return row


def cache_row(nc, key, B2, note):
    t = nc[key]["times"]
    return {"method": "ours", "pricing": "flow_cg longest path (exact)", "device": "CPU", "loop_processes": 16,
            "other_processes": 16, "gurobi_threads": "", "variant": f"numba disk cache {key}",
            "J_N": "", "J_N_published": "", "tau": "", "n_min": "", "J_tight": "", "p_value": "",
            "compile_s": t["compile"], "setup_pihat_s": t["setup_and_pihat"], "J_N_s": t["J_N"],
            "tau_set_s": t["tau_set"], "tau_s": t["tau"], "tightened_s": t["tightened"],
            "draws_pihat_s": t["draws_pihat"], "bootstrap_loop_s": t["bootstrap_loop"], "total_s": t["total"],
            "hardware": CPU, "record": f"final_results/flow_results/numba_cache.json#{key}", "when": nc["finished"], "headline": 0,
            "note": note, "reps": nc["reps"], "_decisions": None}


def scd_1000_rows(A, M):
    """SCD's method at M draws: projected on this machine from the timed run A's draws (two rows: the low and the
    high estimate of build_speedup_page.scd_1000_estimate), and as SCD publish it (their Table II)."""
    rec, compile_before = A["record"], A["compile_before_clock_s"]
    t, bs = rec["times"], rec["bootstrap"]
    n = rec["reps"]
    per = [q[1] for q in bs["per_draw"]]
    fit_a, fit_b, est_k, est_m = scd_1000_estimate(per, [q[4] for q in bs["per_draw"]],
                                                   [q[2] for q in bs["per_draw"]], M=M)
    draws_pihat = t["bootstrap_pihat"] * M / n                    # the draws' pihat re-estimates scale with M
    around = t["total"] + compile_before - t["bootstrap_cg"] - t["bootstrap_pihat"] + draws_pihat
    how = (f"the draws one after another in one process, as SCD's method runs them (every draw reuses the columns "
           f"of the draws before it), Gurobi on 16 threads; pihat re-estimates on 16 processes. Fit to the {n} timed "
           f"draws of final_results/flow_results/profile_compare.json#A: {fit_a:.2f} s a draw plus {fit_b:.3f} s per 1,000 stored "
           "columns; the steps around the loop as in that run, the draws' pihat scaled to the draws")
    common = {"method": "SCD's method", "pricing": "best insertion, then SCD's integer program (Gurobi)",
              "device": "CPU", "loop_processes": 1, "other_processes": rec.get("workers") or 1, "gurobi_threads": 16,
              "status": "projected (not run)", "J_N": rec["J_N"]["value"],
              "J_N_published": rec["J_N"]["value_as_published"], "tau": rec["tightening"]["tau"],
              "n_min": rec["tightening"]["n_min"], "J_tight": rec["tightening"]["J_tight"], "compile_s": compile_before,
              "setup_pihat_s": t["setup"] + t["pihat"], "J_N_s": t["J_N"], "tau_set_s": t["tau_set"], "tau_s": t["tau"],
              "tightened_s": t["tightened"], "draws_pihat_s": draws_pihat, "hardware": CPU,
              "record": "final_results/flow_results/profile_compare.json#A (projected from its draws)", "headline": 0, "reps": M,
              "_decisions": None}
    rows = []
    for label, h in ((f"{M:,} draws, projected low: the columns a draw adds keep falling as over its first draws",
                      est_k),
                     (f"{M:,} draws, projected high: the time per draw keeps rising linearly", est_m)):
        rows.append(dict(common, variant=label, bootstrap_loop_s=h * 3600, total_s=h * 3600 + around,
                         note=how))
    rows.append({"method": "SCD's method", "pricing": "best insertion, then SCD's integer program (CPLEX 12.8)",
                 "device": "CPU", "loop_processes": 1, "variant": f"{M:,} draws, published: SCD (2021), Table II, "
                 '"Heur.-Upper Bounds"', "status": "published (their machine)", "reps": M,
                 "draws": "SCD's own (C's rand())", "J_N": "", "J_N_published": PUBLISHED["J_N"],
                 "p_value": PUBLISHED["p"], "bootstrap_loop_s": PUBLISHED["loop_s"], "total_s": "",
                 "hardware": "SCD's machine: a quad-core 2.6 GHz processor", "record": "SCD (2021), Table II",
                 "headline": 0, "_decisions": None,
                 "note": "their code times only the bootstrap loop; their draws come from C's rand(), so their p "
                         "differs from the p of this port's draws"})
    return rows


def scd_cluster_row():
    """SCD's method on all 1,000 reference draws, run on a cluster node (final_results/IP_results/, its README has the protocol):
    the integer program's bound gives a lower bound, every solve stops at UB - LB <= 5e-4 on the distance, and a
    draw also stops once its comparison with J_N's bracket is certain. A draw's decision here is the comparison of
    the upper bounds (the record's p_value); the undecided draws make p an interval, given in the note."""
    with open(CLUSTER, encoding="utf-8") as f:
        rec = json.load(f)
    assert rec["cell"] == "ks3" and rec["bootstrap"] == "run" and len(rec["per_draw"]) == rec["settings"]["reps"]
    su, jn, tg, ends = rec["setup"], rec["J_N_solve"], rec["tightened_solve"], rec["ends"]
    dec = [q[2] >= rec["d_N"][1] for q in rec["per_draw"]]
    assert abs(sum(dec) / len(dec) - rec["p_value"]) < 1e-12, (sum(dec), rec["p_value"])
    seg = rec["segments"]
    setup = su["instance_pihat_s"] + su["ip_build_s"]
    lo, hi = rec["p_interval"]
    return {"method": "SCD's method with a lower bound",
            "pricing": "best insertion, then SCD's integer program (Gurobi); its bound gives the lower bound",
            "device": "CPU", "loop_processes": 1, "other_processes": seg[0]["cores"],
            "gurobi_threads": rec["gurobi_threads"],
            "variant": "1,000 draws, cluster node, stops at UB - LB <= 5e-4", "J_N": rec["J_N"][1],
            "J_N_published": rec["J_N_as_published"][1], "tau": rec["tau"], "n_min": rec["n_min"],
            "J_tight": rec["J_tight"][0], "p_value": rec["p_value"], "draws_lb_stop": ends["above"],
            "draws_distance_stop": ends["below"], "draws_priced": ends["priced"], "columns": rec["loop_columns"],
            "pricing_calls": rec["loop_heuristic_calls"], "loop_pricing_s": rec["loop_heuristic_s"] + rec["loop_ip_s"],
            "compile_s": su["compile_s"], "setup_pihat_s": setup, "J_N_s": jn["s"], "tau_set_s": rec["tau_set_s"],
            "tau_s": rec["tau_s"], "tightened_s": tg["s"], "draws_pihat_s": rec["draws_pihat_s"],
            "bootstrap_loop_s": rec["loop_s"], "total_s": rec["test_s"] + su["compile_s"] + setup,
            "hardware": f"cluster node, {rec['cpus'][0]} (dual socket), {seg[0]['cores']} cores, 96 GB, exclusive",
            "record": "final_results/IP_results/results/ks3.json", "when": seg[0]["started"], "headline": 1,
            "reps": rec["settings"]["reps"], "_decisions": dec,
            "note": f"one job of {len(seg)} segment(s); Gurobi {rec['gurobi']} on {rec['gurobi_threads']} threads, "
                    f"every column kept, the draws one after another; J_N certified in [{rec['J_N'][0]:.2f}, "
                    f"{rec['J_N'][1]:.2f}] (J_N here: its upper end); draws: {ends['above']} above J_N's bracket "
                    f"(draws_lb_stop), {ends['below']} below it (draws_distance_stop), {ends['tol']} stopped at "
                    f"UB - LB <= 5e-4 with their bracket overlapping J_N's (undecided: p in [{lo}, {hi}], p_value "
                    f"compares the upper bounds); {rec['loop_ip_calls']} integer programs in the loop "
                    f"({rec['loop_ip_s']:.0f} s), heuristic {rec['loop_heuristic_s']:.0f} s, master "
                    f"{rec['loop_master_s']:.0f} s; total_s = the test's {rec['test_s']:.0f} s plus compiling and "
                    "setup; not the machine of the other rows"}


def pieces_rows(name, pieces):
    """One row per timed piece: its own seconds (children excluded, as recorded) and with its children."""
    out = []
    for k in sorted(pieces):
        stage, _, path = k.partition(":")
        sub = sum(v["s"] for kk, v in pieces.items() if kk == k or kk.startswith(k + "/"))
        out.append({"run": name, "stage": stage, "piece": path, "calls": pieces[k]["calls"],
                    "self_s": pieces[k]["s"], "with_children_s": sub})
    return out


def main():
    scd100 = load("scd_method_ks3_keep_all_100.json")
    pc = load("profile_compare.json")
    w16 = load("bootstrap_fast_reference_w16_100.json")
    nc = load("numba_cache.json")
    gpu = load("bootstrap_fast_reference_gpu_100.json")
    k16, k1 = load("bootstrap_fast_reference_w16_1000.json"), load("bootstrap_fast_reference_w0_1000.json")
    A, B0, B1, B2 = pc["A"], pc["B0"]["record"], pc["B1"]["record"], pc["B2"]["record"]
    assert pc["checks"]["B1_reproduces_B0"] and pc["checks"]["B2_reproduces_B0"] and A["reproduces_section6"]
    assert nc["same_draws"] and gpu["device"] == "gpu"
    draws = lambda rec: [q[:5] for q in rec["per_draw"]]                  # noqa: E731 (draw, J*, lb, columns, end)
    assert k16["reps"] == k1["reps"] == 1000 and draws(k16) == draws(k1), "the 1,000-draw runs differ"
    assert draws(k16)[:100] == draws(B2), "the 1,000-draw run's first 100 draws differ from B2's"
    cert = certificate(recompute="--recompute-certificate" in sys.argv)
    before = "shared steps before they were made faster (tau 10.7 s, tightening set 6.4 s)"
    rows = [
        scd_row(A["record"], A["compile_before_clock_s"], "timers around its pieces",
                "final_results/flow_results/profile_compare.json#A", 1,
                "Gurobi with 16 threads, every column kept, SCD's stops; the draws one after another (they share "
                "the column store); pihat re-estimates on 16 processes; compile_s timed before the clock, "
                "included in total_s"),
        scd_row(scd100, None, "no timers", "final_results/flow_results/scd_method_ks3_keep_all_100.json", 0,
                f"the same method in one process, {before}; compiling not timed"),
        ours_row(B2, "16 processes", "final_results/flow_results/profile_compare.json#B2", 1,
                 "enter-only master, lower-bound stop, fixed warm start, draws on 16 processes; numba cache on"),
        ours_row(B0, "1 process", "final_results/flow_results/profile_compare.json#B0", 0, "the same algorithm in one process"),
        ours_row(B1, "1 process, timers around its pieces", "final_results/flow_results/profile_compare.json#B1", 0,
                 "one process with the piece timers (results_pieces_ks3.csv)"),
        ours_row(w16, "16 processes, first run", "final_results/flow_results/bootstrap_fast_reference_w16_100.json", 0,
                 f"{before}; profile_compare.py checks B2 against it draw for draw"),
        cache_row(nc, "off", B2, "every process compiles the numba code (SARP_RUM_NUMBA_CACHE=0); the record keeps "
                  "the times and that off and on give the same draws"),
        cache_row(nc, "on", B2, "compiled code loaded from __pycache__; a repeat of B2's configuration"),
        ours_row(gpu, "GPU pricing", "final_results/flow_results/bootstrap_fast_reference_gpu_100.json", 1,
                 "every pricing call on the GPU in the main process (the only GPU user), so the 100 draws are "
                 "solved there one after another; pihat re-estimates on 16 CPU processes",
                 device="GPU (pricing only)", loop_processes=1),
        ours_row(k16, "16 processes, 1,000 draws", "final_results/flow_results/bootstrap_fast_reference_w16_1000.json", 1,
                 "B2's configuration on all 1,000 reference draws; its first 100 draws equal B2's, and its decisions "
                 "SCD's method's on those 100 (the only draws it was run on)"),
        ours_row(k1, "1 process, 1,000 draws", "final_results/flow_results/bootstrap_fast_reference_w0_1000.json", 0,
                 "B0's configuration on all 1,000 reference draws; the same J*, stop and columns as the 16-process "
                 "run on every draw"),
    ]
    if os.path.exists(CLUSTER):
        rows.append(scd_cluster_row())
    rows += scd_1000_rows(A, k16["reps"])
    ref = rows[0]["_decisions"]
    base = {"experiment": "KS bootstrap test, SCD's method against ours", "data": "data/ks_fes (KS data, UK FES)",
            "years": "1975-1999", "goods": 3, "J": cert["J"], "I": cert["I"], "N": cert["N"],
            "draws": "reference streams, seed 0", "J_N_lb": cert["J_N_lb"], "J_N_ub": cert["J_N_ub"],
            "dist_lb": cert["lb"], "dist_ub": cert["ub"], "status": "measured"}
    for r in rows:
        dec = r.pop("_decisions")
        r["same_decisions_as_scd"] = "" if dec is None else int(dec[:len(ref)] == ref)
        if r["J_N"] != "":
            assert r["J_N"] >= cert["J_N_lb"] - 1e-9, (r["variant"], r["J_N"], cert)
            assert (r["J_N"] - cert["J_N_ub"]) / cert["J_N_ub"] < 1e-6, (r["variant"], r["J_N"], cert)
        for k, v in base.items():
            r.setdefault(k, v)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "results_bootstrap_ks3.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    pieces = pieces_rows("SCD's method (A)", A["pieces"]) + pieces_rows("ours, 1 process (B1)", pc["B1"]["pieces"])
    p2 = os.path.join(OUT, "results_pieces_ks3.csv")
    with open(p2, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "stage", "piece", "calls", "self_s", "with_children_s"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(pieces)
    print(f"wrote {path} ({len(rows)} rows) and {p2} ({len(pieces)} rows)")
    print(f"certificate: dist in [{cert['lb']:.12f}, {cert['ub']:.12f}], J_N in [{cert['J_N_lb']:.6f}, "
          f"{cert['J_N_ub']:.6f}]")
    for r in rows:
        tot = r["total_s"]
        print(f"  {r['method']:13s} {r['variant'][:60]:60s} {r['status']:26s} reps {r['reps']:>5}"
              f"  J_N {r['J_N'] if r['J_N'] == '' else round(r['J_N'], 6)!s:>12}  p {r.get('p_value', '')!s:5}"
              f"  same {r['same_decisions_as_scd']!s:2}  loop {r['bootstrap_loop_s']:,.3f} s"
              f"  total {'' if tot == '' else f'{tot:,.3f} s'}")


if __name__ == "__main__":
    main()
