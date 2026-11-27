"""numba's disk cache (solver/defaults.py, NUMBA_CACHE): our 100-draw test (bootstrap_fast.py, the reference draws,
16 workers) in a new process with the cache off (SARP_RUM_NUMBA_CACHE=0: the main process and every worker compile)
and on (they load the compiled code from __pycache__), and that both give the same draws.

Usage (from analysis/): python -I numba_cache.py <input_dir> <out_json> [--reps=100] [--workers=16]
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time


def run(inp, reps, workers, cache, tmp, name):
    out = os.path.join(tmp, name + ".json")
    env = dict(os.environ, SARP_RUM_NUMBA_CACHE="1" if cache else "0")
    subprocess.run([sys.executable, "-I", "bootstrap_fast.py", inp, out, "--draws=reference", f"--reps={reps}",
                    f"--workers={workers}"], check=True, env=env, stdout=subprocess.DEVNULL)
    with open(out) as f:
        return json.load(f)


def main():
    a = sys.argv[1:]
    inp, out = a[0], a[1]
    opt = {k[2:]: v for k, _, v in (x.partition("=") for x in a if x.startswith("--") and "=" in x)}
    reps, workers = int(opt.get("reps", 100)), int(opt.get("workers", 16))
    tmp = tempfile.mkdtemp(prefix="nbcache_")
    try:
        run(inp, reps, workers, True, tmp, "fill")                  # make sure the cache holds every kernel
        off = run(inp, reps, workers, False, tmp, "off")
        on = run(inp, reps, workers, True, tmp, "on")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    same = [q[:5] for q in off["per_draw"]] == [q[:5] for q in on["per_draw"]]
    rec = {"instance": off["instance"], "reps": reps, "workers": workers, "machine": on["machine"],
           "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "same_draws": same,
           "off": {"times": off["times"]}, "on": {"times": on["times"]}}
    with open(out, "w", newline="\n") as f:
        json.dump(rec, f, indent=1)
    print(f"cache off: compile {off['times']['compile']:.2f} s, whole test {off['times']['total']:.2f} s; "
          f"on: compile {on['times']['compile']:.2f} s, whole test {on['times']['total']:.2f} s; same draws {same}")


if __name__ == "__main__":
    main()
