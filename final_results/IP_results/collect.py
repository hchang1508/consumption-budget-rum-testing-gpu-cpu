"""One row per cell of the SCD runs: finished cells from results/<cell>.json, the others from state/<cell>/ (how far
they are). Writes summary.csv and prints it. Reads only; run it at any time:  python collect.py
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = ("ks3",)
COLS = ["cell", "status", "J", "I", "N", "d_N_lb", "d_N_ub", "J_N_lb", "J_N_ub", "tau", "p_value", "p_lo", "p_hi",
        "draws_done", "above", "below", "undecided", "J_N_s", "tightened_s", "loop_s", "test_s", "ip_calls", "ip_s",
        "heuristic_calls", "columns", "segments", "cpus"]


def decide(r, d_N):
    if r["end"] == "above" or r["lb"] >= d_N[1]:
        return 1
    if r["end"] == "below" or r["ub"] < d_N[0]:
        return 0
    return None


def row(cell):
    out = {"cell": cell, "status": "not started"}
    res = os.path.join(HERE, "results", f"{cell}.json")
    state = os.path.join(HERE, "state", cell)
    if os.path.exists(res):
        r = json.load(open(res))
        r.setdefault("tau", None)
        dec = [decide({"lb": q[1], "ub": q[2], "end": q[4]}, r["d_N"]) for q in r["per_draw"]]
        out.update(status="finished", J=r["J"], I=r["I"], N=r["N"], d_N_lb=r["d_N"][0], d_N_ub=r["d_N"][1],
                   J_N_lb=r["J_N"][0], J_N_ub=r["J_N"][1], tau=r["tau"], p_value=r["p_value"],
                   p_lo=r["p_interval"][0], p_hi=r["p_interval"][1], draws_done=len(dec), above=dec.count(1),
                   below=dec.count(0), undecided=dec.count(None), J_N_s=r["J_N_solve"]["s"], test_s=r["test_s"],
                   segments=len(r["segments"]), cpus="; ".join(r["cpus"]))
        if r["bootstrap"] != "run":
            jn = r["J_N_solve"]
            out.update(status="finished (distance 0: bootstrap skipped)", ip_calls=jn["ip_calls"], ip_s=jn["ip_s"],
                       heuristic_calls=jn["heur_calls"], columns=jn["columns"])
            return out
        out.update(
                   tightened_s=r["tightened_solve"]["s"], loop_s=r["loop_s"],
                   ip_calls=r["J_N_solve"]["ip_calls"] + r["tightened_solve"]["ip_calls"] + r["loop_ip_calls"],
                   ip_s=r["J_N_solve"]["ip_s"] + r["tightened_solve"]["ip_s"] + r["loop_ip_s"],
                   heuristic_calls=r["J_N_solve"]["heur_calls"] + r["tightened_solve"]["heur_calls"]
                   + r["loop_heuristic_calls"],
                   columns=r["J_N_solve"]["columns"] + r["tightened_solve"]["columns"] + r["loop_columns"])
        return out
    sp = os.path.join(state, "stages.json")
    if not os.path.exists(sp):
        if os.path.exists(os.path.join(state, "segments.jsonl")):
            out["status"] = "J_N running"
        return out
    s = json.load(open(sp))
    out["status"] = "J_N running"
    if "J_N" in s:
        out.update(status="tightened solve running", d_N_lb=s["J_N"]["d"][0], d_N_ub=s["J_N"]["d"][1],
                   J_N_lb=s["J_N"]["J"][0], J_N_ub=s["J_N"]["J"][1], J_N_s=s["J_N"]["s"])
    if "tau" in s:
        out["tau"] = s["tau"]["tau"]
    if "tightened" in s:
        out.update(status="draws running", tightened_s=s["tightened"]["s"])
        dp = os.path.join(state, "draws.jsonl")
        rows = []
        if os.path.exists(dp):
            for line in open(dp):
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
        dec = [decide(r, s["J_N"]["d"]) for r in rows]
        out.update(draws_done=len(rows), above=dec.count(1), below=dec.count(0), undecided=dec.count(None),
                   loop_s=sum(r["s"] for r in rows), ip_calls=sum(r["ip_calls"] for r in rows),
                   ip_s=sum(r["ip_s"] for r in rows), columns=sum(r["columns"] for r in rows))
    gp = os.path.join(state, "segments.jsonl")
    if os.path.exists(gp):
        segs = [json.loads(x) for x in open(gp) if x.strip()]
        out.update(segments=len(segs), cpus="; ".join(sorted({g["cpu"] for g in segs})))
    return out


def main():
    rows = [row(c) for c in CELLS]
    with open(os.path.join(HERE, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("  ".join(f"{k}={r[k]:.6g}" if isinstance(r[k], float) else f"{k}={r[k]}" for k in COLS if k in r))


if __name__ == "__main__":
    main()
