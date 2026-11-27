# analysis/

The scripts behind the experiments this repository keeps, and behind their pages. Run them from this folder.
Their results as CSV, one folder per experiment as in d-rum-testing-gpu: [`../final_results/`](../final_results/)
(`Numerical1/`, the KS bootstrap test: steps 1–8).
They need Python 3.10 or newer, numpy, scipy and numba; gurobipy for SCD's method (step 1); CuPy and an NVIDIA GPU
for step 6, which must run alone on the GPU. Every script writes to [`../final_results/flow_results/`](../final_results/flow_results/).

The scripts and records of the earlier studies (the patch construction, the solver profiles, the device rule, the
earlier 1,000-draw bootstrap runs, the what-if runs) are in the repository's history at commit 5ea6c7d.

## The KS bootstrap test: SCD's method against ours, 100 draws (ours also 1,000)

The KS data 1975–1999 with 3 goods ([`../data/ks_fes/`](../data/ks_fes/)), the first 100 bootstrap draws of the
reference streams (seed 0), and for ours all 1,000. The report is [`../docs/speedup.html`](../docs/speedup.html); the
runs as CSV, one row each, are in [`../final_results/Numerical1/`](../final_results/Numerical1/).

    INPUT=../data/ks_fes

| step | command | writes | what it does |
|---|---|---|---|
| 1 | `python -I scd_bootstrap.py "$INPUT" ../final_results/flow_results/scd_method_ks3_keep_all_100.json --pricing=scd --keep=all --threads=16 --reps=100 --tau-reps=1000 --verify=0` | `scd_method_ks3_keep_all_100.json`, `.log` | SCD's exact method (`../existing_methods/scd_test.py`; `scd_bootstrap.py` is its old name): their best-insertion heuristic, then their integer program in Gurobi on 16 threads, every column kept, their stops. About 13 minutes. Run before the shared steps were made faster |
| 2 | `python -I bootstrap_fast.py "$INPUT" ../final_results/flow_results/bootstrap_fast_reference_w16_100.json --draws=reference --reps=100 --workers=16` | `bootstrap_fast_reference_w16_100.json`, `.log` | Ours on 16 worker processes: the enter-only master, the lower-bound stop, a fixed warm start, the draws in parallel. Same decisions as step 1 on every draw. Run before the shared steps were made faster; step 4 checks against it |
| 3 | `python -I shared_steps.py "$INPUT" ../final_results/flow_results/shared_steps.json` | `shared_steps.json` | The steps both methods share (τ's re-estimates, the tightening set, the estimator), before and after their speed-ups, against the plain port kept in `../tests/test_existing_methods.py` |
| 4 | `python -I profile_compare.py "$INPUT" ../final_results/flow_results/profile_compare.json` (`--only=B`: ours alone, keeping the SCD part) | `profile_compare.json` | Both methods on the same 100 draws with timers around their pieces: A = SCD's method; B1 = ours in one process with timers, B0 = without, B2 = on 16 processes. Checks that each timed run reproduces its untimed run draw for draw. About 15 minutes |
| 5 | `python -I numba_cache.py "$INPUT" ../final_results/flow_results/numba_cache.json` | `numba_cache.json` | Ours (step 2's configuration) in a new process with numba's disk cache off (`SARP_RUM_NUMBA_CACHE=0`) and on, and that both give the same draws |
| 6 | `python -I bootstrap_fast.py "$INPUT" ../final_results/flow_results/bootstrap_fast_reference_gpu_100.json --draws=reference --reps=100 --workers=16 --device=gpu > ../final_results/flow_results/bootstrap_fast_reference_gpu_100.log` | `bootstrap_fast_reference_gpu_100.json`, `.log` | Ours with every pricing call on the GPU, in the main process (the only GPU user), so the draws are solved there one after another; the workers re-estimate pihat on the CPU. The same J*, stop and columns as step 4's B2 on every draw. Documentation only: on this small graph a GPU call costs 0.6 ms against 0.02 ms on a CPU core |
| 6b | `python -I bootstrap_fast.py "$INPUT" ../final_results/flow_results/bootstrap_fast_reference_w16_1000.json --draws=reference --reps=1000 --workers=16 > ../final_results/flow_results/bootstrap_fast_reference_w16_1000.log`; then `... ../final_results/flow_results/bootstrap_fast_reference_w0_1000.json --draws=reference --reps=1000 --workers=0 > ../final_results/flow_results/bootstrap_fast_reference_w0_1000.log` | `bootstrap_fast_reference_w16_1000.json`, `bootstrap_fast_reference_w0_1000.json`, their logs | Ours on all 1,000 reference draws (the size of SCD's Table II test), on 16 processes (6.1 s, the loop 3.0 s) and in one process (49 s, the loop 36 s), on solver 0.1.6: the same J*, stop and columns on every draw, the first 100 draws those of step 4's B2, p = 0.501. SCD's method was not run for 1,000 draws (projected 3.8–11 h on this machine; their published loop: 58,225 s) |
| 7 | `python -I make_final_results.py` | `../final_results/Numerical1/*.csv` | One row per run of steps 1–6b (status `measured`), one for the cluster run of SCD's method with a lower bound on all 1,000 draws when `../final_results/IP_results/results/ks3.json` is there, three rows for SCD's method at 1,000 draws (projected on this machine from step 4's timed run, low and high, its draws in one process with Gurobi on 16 threads; and as published), and the timed pieces of step 4. The solver's certificate of J_N (flow_cg's engine, cone master, abs_tol 1e-10) is read from `../final_results/flow_results/ks3_certificate.json`; `--recompute-certificate` computes it again (under a second on the CPU) |
| 8 | `python -I build_speedup_page.py` | `../docs/speedup.html` | Fills `speedup_template.html` from the records of steps 1–6b |

`master_whatif.py` and `profile_bootstrap.py` provide the enter-only master, the lower-bound stop and the warm-start
snapshot that `bootstrap_fast.py` and `profile_compare.py` import; their own studies (200 and 1,000 draws) are in
the history at commit 5ea6c7d.
