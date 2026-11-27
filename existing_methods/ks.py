"""Kitamura and Stoye's (2018) method for the distance: list every rational type, then solve one QP over all of them.

    from solver import Instance
    from existing_methods.ks import ks_distance
    res = ks_distance(Instance(prices, pihat, spending=m))  # KS's J_N problem: the cone, Euclidean distance
    res.exit_flag, res.lb, res.ub                          # the distance |pihat - A nu|, certified bracket

The enumeration is solver/types.py (a depth-first search that lists every rational type) and the QP an active set
over all of them (solver/other_pricers.py, EnumPricer), both reached through
SarpRUM.calculate_distance(method="ks_qp"). It is exact but lists every type, so it stops (exit -3) beyond
max_types: on the KS data it handles the 7- and 8-year blocks of KS's application, not 25 years (the 3-good graph
there has about 10^33 paths).

Source: Kitamura, Y. and Stoye, J. (2018), "Nonparametric Analysis of Random Utility Models", Econometrica 86(6),
1883-1909, doi:10.3982/ECTA14478, and their Matlab replication files (Econometrica's supplementary material). KS's
statistic uses the cone (no sum constraint on the type weights), and their code multiplies the squared distance by
N divided by the polynomial degree of their estimator (see scd_test.py).
"""
from solver import SarpRUM


def ks_distance(inst, pihat=None, master="cone", max_types=10_000_000, max_time=None, **kw):
    """The distance by KS's enumeration (SarpRUM.calculate_distance, method="ks_qp"). master="cone" is KS's J_N
    problem; "simplex" the mixtures that sum to one. Extra keywords go to calculate_distance (abs_tol, rel_tol, ...).
    Returns the solver's Result."""
    return SarpRUM(inst).calculate_distance(method="ks_qp", master=master, pihat=pihat, max_time=max_time,
                                            method_args={"max_types": max_types}, **kw)
