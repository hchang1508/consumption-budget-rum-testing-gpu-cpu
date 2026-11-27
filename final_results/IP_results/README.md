# IP_results

SCD's method (Smeulders, Cherchye and De Rock 2021: column generation, pricing by their best-insertion heuristic and
then their integer program) on the data set of Numerical1, on the cluster: the distance to the random utility model
and Kitamura and Stoye's bootstrap p-value from 1,000 draws. One data set per job. The runs
are set up so that they can be compared with the flow methods: the same test, the same draws and the same stops.

`ks3` is run by `run_scd_bootstrap.py` with the cone distance.

| cell | data | J | I | N |
|---|---|---|---|---|
| `ks3` | Numerical1: KS data 1975–1999, 3 goods | 25 | 715 | 26,341 households |

## Files

| file | what it is |
|---|---|
| `run_scd_bootstrap.py` | the driver of `ks3` (the cone): `python -u run_scd_bootstrap.py ks3`; its docstring has every option |
| `run_cell.sbatch` | one cell as one job |
| `submit_all.sh` | `./submit_all.sh` submits `ks3`; `LINKS=3 ./submit_all.sh ks3` three 24 h jobs in a chain |
| `collect.py` | `python collect.py` writes `summary.csv`, one row per cell, finished or not |
| `results/<cell>.json` | a finished cell's record (written once all 1,000 draws are done) |
| `state/<cell>/`, `logs/` | the run's state and the job logs; not in the repository |

## The method

SCD's, as ported in [`../../existing_methods/`](../../existing_methods/README.md):

- **Pricing**: best insertion over 10 random orders; their integer program (Gurobi for CPLEX, relative MIP gap
  10⁻⁴, 24 threads) only when the heuristic finds no type scoring target + 10⁻⁶.
- **Master**: Lawson–Hanson on the cone over every column kept so far.
- **Bootstrap**: one master for all draws, from no columns, every column kept for the later draws. The draws are
  therefore solved one after another, in one process.

Added, for the comparison with the flow methods:

- **A lower bound.** Each integer program returns Gurobi's bound on the best type's score, which gives the same
  polar-cone lower bound on the distance d that the flow methods take from their exact sweep
  (`solver.flow_cg.engine.lower_bound`). The heuristic gives no bound, so the lower bound moves only when the integer
  program runs. It starts at |π⁻|, the norm of the negative part of the point projected, which needs no pricing.
- **The stops.** Every solve (J_N's, the tightened one, each draw) ends at UB − LB ≤ 5 × 10⁻⁴ on d. A draw also ends
  as soon as its comparison with J_N is certain: `below` once UB² < LB_N² and `above` once LB² > UB_N², where
  [LB_N, UB_N] is J_N's certified bracket on d. SCD's own stops remain (`priced`, `repeat`).
- **A distance of 0.** J_N's solve stops at UB − LB ≤ 5 × 10⁻⁴ only once its lower bound is positive. While the
  lower bound is 0 it goes on until UB ≤ 10⁻⁷ (`--zero_tol`). If the lower bound is still 0 there (end `zero`), the
  data are rationalizable to that tolerance: J_N = 0, every J* ≥ J_N, so p = 1, and the bootstrap (τ, the tightened
  solve, the draws) is skipped; the record has `bootstrap: "skipped: ..."`, `p_value` 1 and no draws. SCD's entry
  threshold (target + 10⁻⁶) would end such a solve near UB = 10⁻⁶, so while the lower bound is 0 a type enters at
  target + 10⁻¹². The tightened solve and the draws keep the 5 × 10⁻⁴ rule.
- **The integer program's objective** is u / max |u| (unscaled, late residuals are small against Gurobi's
  tolerances).

The test: the cone statistic J = N d², τ from 1,000 resamples, 1,000
tightening types, draw m projects π̂*(m) − π̂ + ν_tight. The random streams are the flow methods' (the
reference streams of `scd_test.py` and `bootstrap_fast.py --draws=reference`), so both methods see the same draws. A draw whose bracket still overlaps J_N's is undecided: the record gives the
p-value as an interval (`p_interval`) and as the comparison of the upper bounds (`p_value`).

## Hardware

One problem instance per job. Each job has exclusive access to a dual-socket Intel Xeon Gold node (Cascade Lake 6240
or Ice Lake 6342) of the `day` partition, with resources limited to 24 CPU cores and 96 GB of RAM (`srun
--cpu-bind=cores`, Gurobi on 24 threads). Environment: `module load Gurobi/12.0.1-GCCcore-13.3.0` and the venv
`~/.venvs/rum_cgip` (Python 3.12, numpy, scipy, numba). Every job writes its host and CPU model to its log and to the
record (`segments`, `cpus`), since the two CPU types differ in speed.

## Time limit and restarts

A job has 24 hours. Everything finished is kept in `state/<cell>/`: the stages (`stages.json`), each draw as one line
(`draws.jsonl`), and the columns of both masters, saved again every 10 minutes during a solve. Submitting a cell again
continues it: finished stages and draws are not repeated, and a solve that was cut starts its master from the saved
columns and adds its seconds to those saved. The times in the record are sums over the jobs of the solves' own
seconds (`test_s` = J_N + τ + the tightening set + the tightened solve + the draws' π̂ + the loop); building the
instance and the integer program is in `setup`, once.

A continued run is the same test with the same draws and stops, but not bit for bit the uninterrupted run: the
master restarts from the saved columns without its last active set, and the heuristic's random orders start a new
stream at each solve.

`--tag=_x` starts a separate run (its own state and record). `state/<cell>/` belongs to one set of settings; the
driver refuses to continue it with others.

## Checks made (2026-11-17, one core of a Cascade Lake node)

- `ks3` with 20 draws: J_N's upper end is 165.98 (55.33 on SCD's scale, as published), τ = 0.05942 as the reference
  run's, and the 20 decisions J* ≥ J_N equal those of SCD's method without the lower bound
  (`../flow_results/scd_method_ks3_keep_all_100.json`): 11 `above`, 9 `below`, none undecided.
- The integer program built here returns the same optimum as `existing_methods/scd_pricing.py`'s on random
  objectives.
- A run killed during J_N and again during the draws finished with every draw decided.
