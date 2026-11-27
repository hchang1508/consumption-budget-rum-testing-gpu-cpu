"""Methods from the literature, ported so that they run on the same machine and data as the solver (README.md):

    ks           Kitamura and Stoye (2018): every rational type, then one QP          ks_distance
    scd_pricing  Smeulders, Cherchye and De Rock (2021): their pricing                 SCDPricer
                 (best-insertion heuristic, then their integer program, in Gurobi)
    scd_test     SCD's column generation and their bootstrap test (their Table II)     scd_distance, scd_bootstrap_test

Each module cites its sources and says what differs from the original code.
"""
