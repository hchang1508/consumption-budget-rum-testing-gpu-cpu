# Testing the Random Utility Model on Consumer Budgets

**Author:** Haoge Chang and Mingxi Zhu

**Version:** 0.0.0.2000 **Last updated:** November 27, 2026

**Beta software.** The solver has been checked against Kitamura and Stoye's and Smeulders, Cherchye and De Rock's
methods, which are ported in this repository, and passes its test suite. That said, the package is still at an
early stage. Please report any issues on GitHub. If you are using it in your research, please let us know and we
will greatly appreciate your feedback.

**Note.** This package was prepared with the help of Claude.

> **Credit to Smeulders, Cherchye and De Rock (2021).** The integer-program method (`ip_cg`, and SCD's full
> bootstrap test in [`existing_methods/`](existing_methods/README.md)) is ported from their replication code, which
> also supplies the KS data in [`data/ks_fes/`](data/README.md):
> [github.com/BSmeulders/RandomUtilitywithCG](https://github.com/BSmeulders/RandomUtilitywithCG).


## Introduction 

A CPU/GPU solver for the distance in Kitamura and Stoye's (2018) test of the random utility model on consumer
budgets, based on Chang, Saito and Zhu (2026), *Alternative Computational Formulations for Testing Discrete-Choice
Random Utility Models: Half-Space and Network-Flow Formulations* ([arXiv:2611.19177](https://arxiv.org/abs/2611.19177)).
Following Kitamura and Stoye, the test is of the Strong Axiom of
Revealed Preference (SARP), and intersection patches are excluded.

The solver computes the distance only. Kitamura and Stoye's bootstrap inference (the tightening, τ, the bootstrap
draws and the p-value), as implemented by Smeulders, Cherchye and De Rock (2021), is built on top of it: with our
method in [`analysis/bootstrap_fast.py`](analysis/bootstrap_fast.py), and with SCD's in
[`existing_methods/scd_test.py`](existing_methods/scd_test.py).

## What the solver does

The solver ([`solver/`](solver/); full reference in [`solver/README.md`](solver/README.md)) works in two steps:

1. **Build the instance** (`Instance`, then `SarpRUM`): the patches of each budget from the prices, the probability π̂
   of each patch from the choice data, and the multi-arc flow graph from the patches. Done once per set of prices.
2. **Solve the distance** (`calculate_distance`): the distance from π̂ to the mixtures of rational types, returned
   as a certified bracket `lb ≤ dist ≤ ub`. The graph layout and the device (CPU or GPU) are chosen automatically.
   It can be called again with another π̂ on the same prices.

## Input data

- **Prices**: a J × K array of positive prices, one row per budget (J budgets, K goods).
- **Spending**: each budget's total expenditure, J positive numbers; budget j is the plane p_jᵀy = spending_j. For
  prices already divided by expenditure, pass `spending=[1] * J`.
- **Choice data**: each household's budget shares w (the fraction of its expenditure spent on each good), one
  N_j × K array per budget. `Instance.from_shares` turns them into π̂:
  1. the household's bundle on budget j is y = w · spending_j / p_j (good by good);
  2. its patch label has, for each other budget l, `1` if p_lᵀy ≤ spending_l (affordable there) and `0` otherwise;
  3. π̂ of a patch is the fraction of budget j's households whose bundle has its label.

A patch is named by its budget and a label of J characters: `1` if the patch lies below that budget (affordable at
its prices), `0` if above, `-` at its own budget. `inst.labels` lists every patch, and `inst.pihat` holds their
probabilities in that order.

## Example

3 budgets of 3 goods, 5 households on each. `prices`, `spending` and `shares` are required. Every argument of
`calculate_distance` is optional and is shown at its default, so `rum.calculate_distance()` gives the same result.

```python
from solver import Instance, SarpRUM

prices   = [[1, 2, 3], [3, 1, 2], [2, 3, 1]]     # J = 3 budgets x K = 3 goods
spending = [12, 12, 12]                          # total expenditure of each budget
shares = [[[0.10, 0.60, 0.30], [0.15, 0.75, 0.10], [0.18, 0.77, 0.05], [0.09, 0.61, 0.30], [0.80, 0.05, 0.15]],  # budget 1
          [[0.15, 0.05, 0.80], [0.16, 0.07, 0.77], [0.14, 0.04, 0.82], [0.18, 0.09, 0.73], [0.05, 0.85, 0.10]],  # budget 2
          [[0.70, 0.20, 0.10], [0.74, 0.11, 0.15], [0.65, 0.22, 0.13], [0.70, 0.23, 0.07], [0.20, 0.50, 0.30]]]  # budget 3

inst = Instance.from_shares(prices=prices, shares=shares, spending=spending)   # step 1: the 12 patches and pihat
# pihat: 0.8 on patches ('1', '-10'), ('2', '0-1'), ('3', '10-'); 0.2 on ('1', '-00'), ('2', '0-0'), ('3', '00-')
rum = SarpRUM(inst)                                  # the flow graph is built on the first call, then kept
res = rum.calculate_distance(                        # step 2
    method="flow_cg",      # the algorithm: "flow_cg", "ks_qp", "ip_cg" or "flow_qp"
    master="simplex",      # the set of mixtures: "simplex" (weights sum to 1) or "cone" (KS's J_N)
    abs_tol=1e-5,          # stop when ub - lb <= abs_tol ...
    rel_tol=1e-4,          # ... or when (ub - lb) / lb <= rel_tol
    max_time=3600,         # time limit in seconds; the bracket found so far is returned
)
res.lb, res.ub                                       # the certified bracket: 0.3266 and 0.3266 (squared: 0.1067)
res.eta, res.types, res.weights                      # the closest mixture, its rational types and their weights
```

The data reject the random utility model. On each budget, 80% of the households buy a bundle that was affordable on
the next budget (1 → 2 → 3 → 1). Any two budgets are consistent (WARP holds), but the three choices form a cycle of
revealed preferences (SARP fails). A rational type can make at most two of them, so the closest mixture puts 2/3 on
each of these patches instead of 0.8.

**π̂ already computed.** Pass it to `Instance` directly, as a dict `{(budget, label): probability}` (patches left out
get 0) or as a vector in the order of `inst.labels`. With the π̂ of the example:

```python
pihat = {("1", "-00"): 0.2, ("1", "-10"): 0.8,
         ("2", "0-0"): 0.2, ("2", "0-1"): 0.8,
         ("3", "00-"): 0.2, ("3", "10-"): 0.8}
inst = Instance(prices, pihat, spending=spending)

pihat = [0.2, 0.0, 0.8, 0.0,   0.2, 0.8, 0.0, 0.0,   0.2, 0.0, 0.8, 0.0]   # the same, in the order of inst.labels
inst = Instance(prices, pihat, spending=spending)

res = SarpRUM(inst).calculate_distance()             # res.ub = 0.3266, as from the shares
```

**From files.** `Instance.from_csv("prices.csv", "pihat.csv")`: a prices file with one row per budget (a name, one
column per good, and a `spending` column), and a π̂ file with the columns `budget`, `label` and `pi`.

In the bootstrap test, π̂ is Kitamura and Stoye's smoothed estimator rather than the raw frequencies
(`pihat_endogenous` in [`existing_methods/scd_test.py`](existing_methods/scd_test.py)).

## Methods and masters

| `method` | |
|---|---|
| `flow_cg` (default) | column generation with longest-path pricing on the multi-arc flow graph, on the CPU or the GPU |
| `ks_qp` | Kitamura and Stoye's: every rational type, then one QP |
| `ip_cg` | Smeulders, Cherchye and De Rock's: column generation with integer-program pricing |
| `flow_qp` | the arc-flow QP, in Gurobi |

The master is the set of mixtures: `simplex` (weights sum to 1; the default) or `cone` (any non-negative weights;
KS's J_N). The distance is Euclidean, or weighted by a diagonal Ω (`omega`). Every method returns a certified
bracket `lb ≤ dist ≤ ub`.

## Requirements and tests

numpy, scipy (1.15 or later), numba; CuPy for the GPU; gurobipy (optional) for `flow_qp` and `ks_qp`'s Gurobi
backend. Tests: `python tests/test_cpu.py`, `python tests/test_gpu.py`, and `python tests/test_existing_methods.py`
for the ported methods.

## Layout

```
solver/            the package: Instance, SarpRUM, the methods, the masters, the graph, the patch construction
existing_methods/  KS's and SCD's methods, ported for comparison on the same machine
data/              ks_fes/: the KS data (UK FES 1975-1999, 3-5 goods) as SCD distribute it; see data/README.md
analysis/          the scripts of the experiments (steps in analysis/README.md)
final_results/     the results (columns in final_results/README.md):
                     Numerical1/    the KS bootstrap test, as CSV
                     flow_results/  the raw records of the analysis/ scripts, one JSON and log per run
                     IP_results/    SCD's integer-program method on all 1,000 draws on a cluster: scripts and record
tests/             test_cpu.py, test_gpu.py, test_existing_methods.py; fixtures/ holds their reference data
docs/              the HTML pages
```

## References

- Chang, H., Saito, K. and Zhu, M. (2026), "Alternative Computational Formulations for Testing Discrete-Choice Random
  Utility Models: Half-Space and Network-Flow Formulations", arXiv:2611.19177,
  [https://arxiv.org/abs/2611.19177](https://arxiv.org/abs/2611.19177).
- Kitamura, Y. and Stoye, J. (2018), "Nonparametric Analysis of Random Utility Models", *Econometrica* 86(6),
  1883–1909.
- Smeulders, B., Cherchye, L. and De Rock, B. (2021), "Nonparametric Analysis of Random Utility Models:
  Computational Tools for Statistical Testing", *Econometrica* 89(1), 437–455.
