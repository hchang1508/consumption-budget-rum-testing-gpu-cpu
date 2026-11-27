"""SARP-RUM distance solvers: how far are observed patch probabilities pihat from the random-utility (KS)
polytope of consumer budgets? See sarp_rum.py for the class, docs/solver.html for how it is organised (with a
profile of flow_cg) and docs/plan.html for the design and its decisions."""
from .instance import Instance, InputError  # noqa: F401
from .sarp_rum import METHODS, Result, SarpRUM  # noqa: F401

__version__ = "0.0.0.2000"
