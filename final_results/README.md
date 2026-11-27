# final_results

The numbers behind the numerical tests this repository keeps, one row per run, in the layout of
d-rum-testing-gpu's `final_results/`: one folder per test, each with its CSV files and a README on the test. The
columns of every file are below. Two folders hold the raw records the CSV files are built from:

- [`flow_results/`](flow_results/): the runs on the desktop machine, one JSON and its log per run, written by the
  scripts in [`../analysis/`](../analysis/) (ours, and SCD's method on the first 100 draws);
- [`IP_results/`](IP_results/README.md): SCD's integer-program method on all 1,000 draws, run on a cluster, with
  its scripts and its record `results/ks3.json`.

Writing the CSV files computes nothing again:

    cd analysis
    python -I make_final_results.py          # Numerical1/ (J_N's certificate is read from final_results/flow_results/ks3_certificate.json;
                                             #   --recompute-certificate computes it again, under a second on the CPU)

| folder | the test | data | files | methods |
|---|---|---|---|---|
| [`Numerical1/`](Numerical1/README.md) | Kitamura and Stoye's bootstrap test as Smeulders, Cherchye and De Rock (SCD) run it for their Table II: the first 100 draws for both methods, all 1,000 for ours | KS data 1975–1999, 3 goods: J = 25 budgets, I = 715 patches, N = 26,341 households ([`../data/ks_fes/`](../data/ks_fes/)) | `results_bootstrap_ks3.csv`, `results_pieces_ks3.csv` | SCD's method (best insertion, then their integer program in Gurobi); ours (flow_cg's longest path on the CPU, or on the GPU) |

Machine: AMD Ryzen 9 9950X (16 cores), 64 GB of RAM, NVIDIA GeForce RTX 5090 (32 GB), Windows 11.

## The headline numbers

**Numerical1, the KS test (25 budgets, 3 goods).** The whole test, from the data to the p-value:

| draws | SCD's method | ours, 1 process | ours, 16 processes |
|---|---|---|---|
| the first 100 (both run) | 757.0 s (p = 0.58) | 10.97 s | 2.86 s (p = 0.58, the same 100 decisions) |
| all 1,000 | projected 3.8–11.0 h on this machine, its draws in 1 process (Gurobi on 16 threads); measured 34,642 s (9.62 h, p = 0.501) on a cluster node with a lower bound added (Intel Xeon Gold 6342, 24 cores); published 58,225 s for its loop on SCD's machine | 49.0 s (p = 0.501) | 6.12 s (p = 0.501) |

## Status of a row

Every row has a `status`. Measured rows are runs on the machine above, except the cluster run of
`Numerical1/results_bootstrap_ks3.csv` (its `hardware` says so). Rows
with `projected (not run)` are times computed from measured runs; their `note` says how.
`published (their machine)` is SCD's own number.

## Columns: `Numerical1/results_bootstrap_ks3.csv`

- `experiment`, `data`, `years`, `goods`, `J`, `I`, `N`, `reps` (bootstrap draws: 100 or 1,000), `draws` (the random
  streams: the reference streams with seed 0, or SCD's own draws for the published row)
- `headline`: 1 for the rows of the headline tables in [`Numerical1/README.md`](Numerical1/README.md)
- `status`: `measured`, `projected (not run)` (SCD's method at 1,000 draws, two rows: low and high) or
  `published (their machine)` (SCD's Table II)
- `method`, `pricing`, `device`; `loop_processes` (processes that solve the draws; SCD's method solves them one after
  another in one process, since every draw reuses the columns of the draws before it), `other_processes`
  (processes for the pihat re-estimates of τ and of the draws), `gurobi_threads` (SCD's method), `variant`
- `J_N`, `J_N_published` (J_N / 3, SCD's scale): each method's statistic, an upper bound (the distance of its last
  master)
- `J_N_lb`, `J_N_ub`, `dist_lb`, `dist_ub`: the solver's certificate for the statistic on the same pihat,
  J_N = N · dist², dist the distance to the cone of rational types: column generation of `flow_cg` with the cone
  master to abs_tol 1e-10 (KS's pihat does not sum to 1 on a budget, so `make_final_results.py` calls flow_cg's
  engine directly; `calculate_distance` checks the sums). The true J_N lies in [J_N_lb, J_N_ub]; each method's J_N
  is at most 3.3e-9 (relative) above J_N_ub (the cluster run, which stops at UB − LB ≤ 5 × 10⁻⁴: 1.6e-7). Recorded in `final_results/flow_results/ks3_certificate.json`
- `tau`, `n_min`: KS's tightening parameter and the smallest effective sample size it comes from; `J_tight`: the
  tightened statistic
- `p_value`; `same_decisions_as_scd`: 1 when every draw's decision J* ≥ J_N equals that of SCD's method (the
  1,000-draw rows: on the first 100 draws, the only ones SCD's method was run on)
- `draws_lb_stop`, `draws_distance_stop`, `draws_priced`: how the draws ended. Both methods stop a draw once its
  distance is below the threshold (`distance`). SCD's method solves the others to the optimum (`priced`); ours
  stops them at the first lower bound above J_N (`lb`). The cluster run of SCD's method with a lower bound: draws
  that ended above J_N's bracket (`draws_lb_stop`) and below it (`draws_distance_stop`); the rest ended at
  UB − LB ≤ 5 × 10⁻⁴ undecided, and its `note` gives their number and the interval of p
- `columns`: columns added in the loop; `pricing_calls`, `loop_pricing_s`: the loop's pricing calls and their
  seconds, where the record has them (SCD's method; ours with GPU pricing)
- Seconds per step: `compile_s` (numba; SCD's method: timed before its clock and included in `total_s`; ours: the
  disk cache's load), `setup_pihat_s` (data, patches, graph, pricer, pihat), `J_N_s`, `tau_set_s` (the 1,000
  tightening types), `tau_s` (τ from 1,000 pihat re-estimates), `tightened_s`, `draws_pihat_s` (the draws' pihat
  re-estimates), `bootstrap_loop_s` (one distance solve per draw), `total_s` (the whole test, also starting and
  stopping the workers). The projected rows take every step but the loop from the timed run they come from, the
  draws' pihat scaled to 1,000 draws
- `hardware`, `record` (the JSON in `final_results/flow_results/`, `#key` inside it; the cluster run's is in `final_results/IP_results/results/`),
  `when` (when the run started), `note`

Blank cells: not recorded by that run (the numba-cache record keeps only times), or not reported (SCD's whole test).

## Columns: `Numerical1/results_pieces_ks3.csv`

`run`, `stage` (`J_N`, `tightened` or `draw`, the bootstrap loop), `piece` (a timer's path: `master/lawson_hanson`
lies inside `master`), `calls`, `self_s` (inside the timer, its children excluded, as recorded),
`with_children_s`. The timers cost about 5 % in one process for ours, within 0.5 % for SCD's method.
