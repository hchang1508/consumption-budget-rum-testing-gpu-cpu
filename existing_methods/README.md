# existing_methods/

The methods of the literature that the solver is compared with, ported so that you can run them yourself on the
same machine and data. Each module names its sources (the paper and the original code) and what differs from the
original.

| Method | Call | Computes | Source |
|---|---|---|---|
| Kitamura and Stoye (2018): every rational type, then one QP | `ks.ks_distance(inst)` | the distance (KS's J<sub>N</sub> problem, on the cone) | KS (2018) and their Matlab replication files |
| Smeulders, Cherchye and De Rock (2021): column generation, pricing by their heuristic and then their integer program | `scd_test.scd_distance(inst, pihat)` | the same distance, by SCD's algorithm and stop | SCD (2021) and their C++ code |
| SCD (2021): the bootstrap test of their Table II | `scd_test.scd_bootstrap_test(input_dir)` | J<sub>N</sub>, τ, the tightening and 1,000 bootstrap draws, the p-value | the same |
| SCD's pricing alone | `scd_pricing.SCDPricer(inst)` | `.heuristic(u)` (best insertion), `.ip(u)` (their IP), `.price_target(u, target)` (their Algorithm 3) | the same |

The solver also has two of these built in, with its own certificate: `SarpRUM(inst).calculate_distance(method="ks_qp")`
(KS's enumeration) and `method="ip_cg"` (SCD's integer program at every column, solved by HiGHS; no heuristic).

## How to call

```python
import sys
sys.path.insert(0, "path/to/sarp-rum-solver")      # the repository root
from solver import Instance, SarpRUM
from existing_methods.ks import ks_distance
from existing_methods.scd_test import scd_distance, scd_bootstrap_test

inst = Instance(prices, pihat)                      # as for the solver (../README.md)
ours = SarpRUM(inst).calculate_distance(master="cone")
ks = ks_distance(inst)                              # small blocks only: it lists every rational type
scd = scd_distance(inst, inst.pihat, threads=16)    # their pricing; dict: distance_sq, columns, time, pricing counts

if __name__ == "__main__":
    rec = scd_bootstrap_test("data/ks_fes", "final_results/flow_results/scd_method.json", threads=16, workers=16)   # hours: Table II
```

From the command line, at the repository root:

    python -m existing_methods.scd_test data/ks_fes final_results/flow_results/scd_method.json --pricing=scd --keep=all --threads=16 --workers=16

`--pricing=flow` runs the same test with our longest-path pricing instead (what `analysis/scd_bootstrap.py`, the
same module under its old name, does by default), and `--keep=support` our column store; `analysis/README.md`
lists the runs behind the results.

## What is ported

From SCD's code (github.com/BSmeulders/RandomUtilitywithCG, `C++ Source/`, commit 919ba91 of 2020-06-16), step by
step:

| Step | Their function | Here |
|---|---|---|
| KS's endogenous series estimator of π̂ (polynomial degree 3, control function, truncation) | `Endogenous_PiHat` | `scd_test.pihat_endogenous` |
| J<sub>N</sub> = N · min over the cone of the squared distance, by column generation until no type scores target + 1e-6 or the distance is ≤ 1e-8 | `QP_CG_Untightened` | `scd_test.cg` |
| τ from 1,000 bootstrap π̂ | `compute_tau`, `variance_pi_hat` | `scd_test.compute_tau` |
| The tightening set: 1,000 random rational types, repaired budget by budget | `Generate_Tau_Set`, `Generate_Pattern`, `change_budget` | `scd_test.tau_types` |
| The tightening as a shift of π̂ (their Lemma 2) | `Tighten` | in `scd_test.run` |
| The bootstrap: one master for all draws, every column kept, a draw ended once its distance is below J<sub>N</sub>/N − 1e-7 | `QP_CG_Bootstrap` | `scd_test.run` (`keep="all"`) |
| Pricing: best insertion over 10 random orders, then the IP when it finds nothing | `Best_Insertion_Heur`, `IP_Model2`/`IP_Model3` | `scd_pricing` |

The settings are those of their Matlab driver (`RUMCG_00_Main.m`: 1,000 bootstrap draws, 1,000 tightening types)
and of their Table II configuration "Heur.–Upper Bounds". On the KS data the port reproduces their published J<sub>N</sub>
on 20 blocks (3, 4 and 5 goods), for example 55.33 for 1975–1999 with 3 goods.

## What differs from the original

- **The integer program** is solved by Gurobi (a licence is needed) instead of CPLEX 12.8, with its defaults
  (relative MIP gap 1e-4, as CPLEX's) and `threads` threads (16 by default, as our 16 worker processes; 0 lets
  Gurobi use every logical CPU).
- **The restricted master** (the QP over the stored columns) is solved by the solver's Lawson–Hanson cone master
  (`solver/master.py`, exact), instead of CPLEX's QP.
- **Random numbers** come from numpy instead of C `rand()`, so τ, the tightening set, the bootstrap draws and the
  heuristic's orders are the same in distribution, not bit for bit. J<sub>N</sub> does not depend on them.
- **Language**: Python, with the heuristic compiled by numba, instead of C++.
- **J<sub>N</sub>'s scale**: KS's Matlab code, kept by SCD, multiplies the squared distance by N/3 (N divided by the
  polynomial degree); SCD's C++ multiplies by N. The records give both; neither the p-value nor the stops depend on it.
- **Speed, not results**, in the steps around the bootstrap loop:
  - `pihat_draws` makes the π̂ re-estimates (τ's 1,000 and the draws') on `workers` processes
    (`scd_bootstrap_test(..., workers=16)`, `--workers=16`). The main process steps the one random stream through each
    resample and hands its state to a worker, which redraws the same households.
  - `tau_types` runs the tightening set's cycle checks (scipy's strong-components algorithm, ported) and repairs
    compiled, with numpy's random draws in the same order.
  - `pihat_endogenous` calls LAPACK directly (the routines and workspace sizes scipy uses) and compiles its sort and
    running sum.

  All three give the plain port's numbers bit for bit (`tests/test_existing_methods.py`); `analysis/shared_steps.py`
  measures them.

## On our machine

SCD's exact method (their pricing with Gurobi on 16 threads, every column kept, their stops) against ours (the
speed-ups of `analysis/bootstrap_fast.py`, 16 worker processes), on the KS data 1975–1999 with 3 goods, the same
first 100 bootstrap draws, one AMD Ryzen 9 9950X. Both use the faster shared steps above on 16 processes. Profiled
piece by piece in `final_results/flow_results/profile_compare.json` (`analysis/profile_compare.py`; `docs/speedup.html`, section 3):

| | SCD's method | Ours | Ours faster by |
|---|---|---|---|
| The 100-draw bootstrap loop | 723.8 s | 0.39 s | 1,879× |
| The whole test, from start to p (compiling included) | 757.0 s | 8.87 s | 85× |
| p | 0.580 | 0.580 | the same decision on all 100 draws |

Their loop's time is the master over every kept column (536 s, of which 445 s is Lawson–Hanson's gradient over
the stored columns; a draw takes 3.7 s at first and 10 s by the 100th) and pricing (184 s: their integer programs
1.6 s each, the heuristic 2 ms per call). Before the shared steps were made faster (`final_results/flow_results/scd_method_ks3_keep_all_100.json`,
`final_results/flow_results/bootstrap_fast_reference_w16_100.json`) the whole tests took 771.5 s and 26.4 s: τ and the tightening set
took 18 s in both.

## References

- Kitamura, Y. and Stoye, J. (2018). Nonparametric analysis of random utility models. *Econometrica* 86(6),
  1883–1909. doi:10.3982/ECTA14478.
- Smeulders, B., Cherchye, L. and De Rock, B. (2021). Nonparametric analysis of random utility models: computational
  tools for statistical testing. *Econometrica* 89(1), 437–455. doi:10.3982/ECTA17605. Code and data:
  <https://github.com/BSmeulders/RandomUtilitywithCG>.
- Martí, R. and Reinelt, G. (2011). *The Linear Ordering Problem: Exact and Heuristic Methods in Combinatorial
  Optimization*. Springer. (The best-insertion heuristic that SCD adapt.)

SCD's repository has no licence file; this port is kept for comparison in this private repository.
