"""SCD's exact bootstrap test against ours, profiled piece by piece on the same first 100 draws (KS data 1975-1999,
3 goods): where each method's time goes.

Both methods share the steps around the loop (pihat, tau's 1,000 re-estimates, the tightening set, the draws'
pihats), with the same code: the re-estimates on --workers processes, the tightening set compiled.

A   SCD's method: existing_methods/scd_test.run as scd_bootstrap_test runs it (their pricing: the best-insertion
    heuristic, then their integer program in Gurobi on --threads threads; every column kept for the later draws;
    their stops), with timers around the pieces of every solve (J_N, the tightened solve, each draw): the new
    right-hand side and warm start, the master (Lawson-Hanson over every stored column: the gradient, the Cholesky
    add with the entering column's Gram row, solve and remove, the rest of its loop; eta = A x), the pricing (the
    heuristic, the integer program) and adding the column. Checked to reproduce
    ../final_results/flow_results/scd_method_ks3_keep_all_100.json (section 6, no timers) draw for draw.
B1  Ours: bootstrap_fast.py on the same draws (draws="reference") in one process, with timers around the pieces
    of every draw: loading the warm start, restoring it, the new right-hand side, the pricing sweep, the lower
    bound, the master's entering step (the Cholesky add with the Gram row, solve, remove, the rest), eta = A x and
    adding the column.
B0  The same in one process without timers (the timers' cost, and the one-process loop); B1 must reproduce it draw
    for draw.
B2  bootstrap_fast.py on --workers processes from the command line, in a new process (its own compiling and worker
    start-up, as in section 6); it must reproduce B0 draw for draw.
A timer's time leaves out the timers inside it, so the pieces add up; what no timer covers is "the rest" (the loop's
own arithmetic: residual, target, stop tests).

--only=B reruns ours alone and keeps the SCD part (A) already in <out_json>.

Usage (from analysis/): python -I profile_compare.py <input_dir> <out_json> [--reps=100] [--threads=16]
       [--workers=16] [--only=AB]
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time


sys.path.insert(0, ".")
sys.path.insert(0, "..")
import bootstrap_fast as F  # noqa: E402
import master_whatif as MW  # noqa: E402
import profile_bootstrap as P  # noqa: E402
import scd_bootstrap as B  # noqa: E402  (existing_methods.scd_test under its old name)
from existing_methods import scd_pricing as SP  # noqa: E402
from solver import machine  # noqa: E402
from solver.defaults import NUMBA_CACHE  # noqa: E402

pc = time.perf_counter
REF = "../final_results/flow_results/scd_method_ks3_keep_all_100.json"              # section 6's runs, before the shared steps were
REF_OURS = "../final_results/flow_results/bootstrap_fast_reference_w16_100.json"    # made faster: the same numbers are expected


# ---------------------------------------------------------------------------------------------------- timers
class Prof:
    """Exclusive timers by path ("draw:master/lawson_hanson/chol_add"): a piece's time leaves out the pieces timed
    inside it, so the pieces of a solve add up to its timed part."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.on, self.phase, self.t, self.n, self.stack = False, "setup", {}, {}, []

    def wrap(self, f, label):
        prof = self

        def g(*a, **k):
            if not prof.on:
                return f(*a, **k)
            st = prof.stack
            path = st[-1][0] + "/" + label if st else label
            st.append([path, 0.0])
            t0 = pc()
            try:
                return f(*a, **k)
            finally:
                dt = pc() - t0
                child = st.pop()[1]
                key = prof.phase + ":" + path
                prof.t[key] = prof.t.get(key, 0.0) + dt - child
                prof.n[key] = prof.n.get(key, 0) + 1
                if st:
                    st[-1][1] += dt
        return g

    def snap(self):
        return dict(self.t), dict(self.n)

    def delta(self, before):
        t0, n0 = before
        return ({k: v - t0.get(k, 0.0) for k, v in self.t.items() if v != t0.get(k, 0.0)},
                {k: v - n0.get(k, 0) for k, v in self.n.items() if v != n0.get(k, 0)})


PR = Prof()
ORIG = {}
CALLS = []                          # one entry per timed solve: J_N, the tightened solve, then each draw


def summary(dt, dn, s):
    """A solve's pieces, by top-level piece and the sub-pieces the page shows."""
    top = {}
    for k, v in dt.items():
        piece = k.split(":", 1)[1].split("/")[0]
        top[piece] = top.get(piece, 0.0) + v

    def sub(name):
        return (sum(v for k, v in dt.items() if k.endswith("/" + name) or k.endswith(":" + name)),
                sum(v for k, v in dn.items() if k.endswith("/" + name) or k.endswith(":" + name)))
    out = {"s": s, "top": top, "rest": s - sum(top.values())}
    for name in ("gradient", "chol_add", "gram_row", "chol_solve", "chol_remove", "heuristic", "integer_program",
                 "sweep", "lower_bound", "enter", "eta", "restore"):
        out[name] = sub(name)
    return out


def install():
    """Timers on the pieces both methods share (the column pool, its master and Cholesky factor, the Gram rows) and
    on each method's own (SCD: the heuristic, the integer program; ours: the sweep, the lower bound, the entering
    step, eta, restoring the warm start). The same calls in the same order: the results do not change."""
    ORIG.update(Pool=B.Pool, cg=B.cg, warmup=B.warmup, SCDPricer=SP.SCDPricer, enter_only=MW.enter_only,
                eta_of=MW.eta_of, lower_bound=MW.lower_bound, restore=P.restore, solve_tight=F.solve_tight,
                boot_draw=F._boot_draw, load=F._load)
    Base, Gram = ORIG["Pool"], B.Gram
    get = PR.wrap(Gram.__getitem__, "gram_row")

    class TimedGram(Gram):
        def __getitem__(self, key):
            return get(self, key)

    class TimedPool(Base):
        def __init__(self, inst, pricer):
            super().__init__(inst, pricer)
            self.Q = TimedGram(self)
            for name, label in (("set_pi", "rhs"), ("master", "master"), ("price", "pricing"), ("add", "add")):
                setattr(self, name, PR.wrap(getattr(self, name), label))
            cm, ch = self.cm, self.cm.ch
            cm.solve = PR.wrap(cm.solve, "lawson_hanson")
            cm._grad = PR.wrap(cm._grad, "gradient")
            ch.add, ch.solve, ch.remove = (PR.wrap(ch.add, "chol_add"), PR.wrap(ch.solve, "chol_solve"),
                                           PR.wrap(ch.remove, "chol_remove"))
            if not hasattr(pricer, "price_target") and not getattr(pricer, "_timed", False):
                pricer.price = PR.wrap(pricer.price, "sweep")         # our longest path
                pricer._timed = True

    class TimedSCDPricer(ORIG["SCDPricer"]):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.heuristic = PR.wrap(self.heuristic, "heuristic")
            self.ip = PR.wrap(self.ip, "integer_program")

    def cg_timed(pool, pi, stop):                                     # SCD's solves: J_N, tightened, the draws
        i = sum(1 for c in CALLS if c["method"] == "scd")
        PR.phase = "J_N" if i == 0 else ("tightened" if i == 1 else "draw")
        before, t0 = PR.snap(), pc()
        out = ORIG["cg"](pool, pi, stop)
        s = pc() - t0
        CALLS.append({"method": "scd", "phase": PR.phase, "K": pool.K, "k": pool.cm.ch.k, "cols": out[2],
                      "end": out[3], "dist": out[0], **summary(*PR.delta(before), s)})
        PR.phase = "between"
        return out

    def solve_tight_timed(pool, pi, mode):                            # ours: J_N, then the tightened solve
        i = sum(1 for c in CALLS if c["method"] == "ours")
        PR.phase = "J_N" if i == 0 else "tightened"
        before, t0 = PR.snap(), pc()
        out = ORIG["solve_tight"](pool, pi, mode)
        CALLS.append({"method": "ours", "phase": PR.phase, "K": pool.K, "k": pool.cm.ch.k, "cols": out[2],
                      "end": out[3], "dist": out[0], **summary(*PR.delta(before), pc() - t0)})
        PR.phase = "between"
        return out

    def boot_draw_timed(task):                                        # ours: one draw
        PR.phase = "draw"
        pool = F._W["pool"]
        before, t0 = PR.snap(), pc()
        r = ORIG["boot_draw"](task)
        CALLS.append({"method": "ours", "phase": "draw", "K": pool.K, "k": pool.cm.ch.k, "cols": r[3], "end": r[4],
                      "dist": r[1], **summary(*PR.delta(before), pc() - t0)})
        PR.phase = "between"
        return r

    B.Pool, B.cg, SP.SCDPricer = TimedPool, cg_timed, TimedSCDPricer
    MW.enter_only = PR.wrap(ORIG["enter_only"], "enter")
    MW.eta_of = PR.wrap(ORIG["eta_of"], "eta")
    MW.lower_bound = PR.wrap(ORIG["lower_bound"], "lower_bound")
    P.restore = PR.wrap(ORIG["restore"], "restore")
    F._load = PR.wrap(ORIG["load"], "load")
    F.solve_tight, F._boot_draw = solve_tight_timed, boot_draw_timed


def uninstall():
    B.Pool, B.cg, B.warmup, SP.SCDPricer = ORIG["Pool"], ORIG["cg"], ORIG["warmup"], ORIG["SCDPricer"]
    MW.enter_only, MW.eta_of, MW.lower_bound = ORIG["enter_only"], ORIG["eta_of"], ORIG["lower_bound"]
    P.restore, F._load, F.solve_tight, F._boot_draw = ORIG["restore"], ORIG["load"], ORIG["solve_tight"], \
        ORIG["boot_draw"]


def pieces(phase_prefix=None):
    """The timers of the current run, by path, with their call counts."""
    return {k: {"s": v, "calls": PR.n[k]} for k, v in sorted(PR.t.items())
            if phase_prefix is None or k.startswith(phase_prefix)}


def dump(rec, out):
    with open(out, "w", newline="\n") as f:
        json.dump(rec, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# ---------------------------------------------------------------------------------------------------- main
def main():
    a = sys.argv[1:]
    inp, out = a[0], a[1]
    opt = {k[2:]: v for k, _, v in (x.partition("=") for x in a if x.startswith("--") and "=" in x)}
    reps, threads, workers = int(opt.get("reps", 100)), int(opt.get("threads", 16)), int(opt.get("workers", 16))
    only = opt.get("only", "AB")
    rec = {"instance": "KS data 1975-1999, 3 goods", "reps": reps, "gurobi_threads": threads, "workers": workers,
           "numba_cache": NUMBA_CACHE, "machine": machine.describe(), "cpu_count": os.cpu_count(),
           "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if "A" not in only and os.path.exists(out):       # --only=B: keep SCD's part of the record already in out
        with open(out) as f:
            old = json.load(f)
        if "A" in old and old.get("reps") == reps:
            rec["A"], rec["A_started"] = old["A"], old.get("A_started", old.get("started"))
    install()

    if "A" in only:                                   # ---------------- A: SCD's exact method, timed
        comp = {}

        def warmup_timed(device="cpu"):
            t = pc()
            ORIG["warmup"](device)
            comp["s"] = pc() - t
        B.warmup = warmup_timed
        PR.reset()
        PR.on = True
        rA = B.run(inp, None, 3, 75, 99, "cpu", reps, 0, True, "all", 0, pricing="scd", threads=threads,
                   tau_reps=1000, workers=workers)
        PR.on = False
        B.warmup = ORIG["warmup"]
        ref = json.load(open(REF))
        same = (rA["J_N"]["value"] == ref["J_N"]["value"] and len(rA["bootstrap"]["per_draw"]) <= len(
            ref["bootstrap"]["per_draw"]) and all(list(q[2:6]) == list(r[2:6]) for q, r in zip(
                rA["bootstrap"]["per_draw"], ref["bootstrap"]["per_draw"])))
        rec["A"] = {"record": rA, "pieces": pieces(), "solves": [c for c in CALLS if c["method"] == "scd"],
                    "compile_before_clock_s": comp.get("s"), "reproduces_section6": same}
        print(f"A: loop {rA['times']['bootstrap_cg']:.1f} s, total {rA['times']['total']:.1f} s, p {rA['bootstrap']['p_value']}"
              f"; reproduces {REF} draw for draw: {same}", flush=True)
        dump(rec, out)

    if "B" in only:                                   # ---------------- B1: ours, one process, timed
        PR.reset()
        PR.on = True
        rB1 = F.bootstrap_test(inp, None, workers=0, draws="reference", reps=reps)
        PR.on = False
        rec["B1"] = {"record": rB1, "pieces": pieces(), "solves": [c for c in CALLS if c["method"] == "ours"]}
        dump(rec, out)
        uninstall()                                   # ---------------- B0: the same without timers
        rB0 = F.bootstrap_test(inp, None, workers=0, draws="reference", reps=reps)
        rec["B0"] = {"record": rB0}
        tmp = tempfile.mkdtemp(prefix="profcmp_")     # ---------------- B2: workers, a new process
        try:
            j2 = os.path.join(tmp, "b2.json")
            subprocess.run([sys.executable, "-I", "bootstrap_fast.py", inp, j2, "--draws=reference",
                            f"--reps={reps}", f"--workers={workers}"], check=True)
            with open(j2) as f:
                rB2 = json.load(f)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        rec["B2"] = {"record": rB2}

        def rows(r):
            return [tuple(q[:5]) for q in r["per_draw"]]
        with open(REF_OURS) as f:
            ref_ours = json.load(f)
        rec["checks"] = {"B1_reproduces_B0": rows(rB1) == rows(rB0), "B2_reproduces_B0": rows(rB2) == rows(rB0),
                         "B2_reproduces_section6": rows(rB2) == rows(ref_ours)[:reps],
                         "timer_cost_one_process": rB1["times"]["bootstrap_loop"] / rB0["times"]["bootstrap_loop"] - 1}
        if "A" in rec:
            rA = rec["A"]["record"]
            dA = [q[5] >= rA["J_N"]["value"] for q in rA["bootstrap"]["per_draw"]]
            dB = [P.decide(q[1] / rB0["N"], q[4], rB0["N"], rB0["J_N"]) for q in rB0["per_draw"]]
            rec["checks"]["same_decisions_A_B0"] = dA == dB
        print("B: loop one process", f"{rB0['times']['bootstrap_loop']:.2f} s (timed {rB1['times']['bootstrap_loop']:.2f} s),",
              f"{workers} processes {rB2['times']['bootstrap_loop']:.2f} s, whole test {rB2['times']['total']:.1f} s;",
              rec["checks"], flush=True)
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    dump(rec, out)


if __name__ == "__main__":
    main()
