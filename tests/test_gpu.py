"""GPU tests: the CuPy pricers (sparse, dense and fly layouts) return the same value and the same type as the CPU
pricers, and a whole flow_cg run on the GPU gives the CPU's bracket. Skipped when no GPU is usable.

Run: python tests/test_gpu.py        (one process at a time on the GPU)
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from solver import Instance, SarpRUM, machine  # noqa: E402
from solver.flow_cg import pricing as PR  # noqa: E402


def compensated(J, K, rng):
    """Budgets tangent to one Cobb-Douglas indifference surface: every pair crosses, every subset is reachable."""
    U = rng.uniform(0.5, 1.5, size=(J, K))
    m = K * (10 / 3) * np.exp(np.log(U).mean(1))
    return U / m[:, None]


def jitter(J, K, rng):
    U = rng.uniform(0.5, 1.5, size=(J, K))
    pts = (10 / 3) * (1 + 0.15 * rng.uniform(-1, 1, size=(J, K)))
    return U / (U * pts).sum(1)[:, None]


def cases():
    rng = np.random.default_rng(1)
    d = json.load(open(os.path.join(ROOT, "tests/fixtures/fes_walkthrough.json")))
    return [("toy", np.array([[2 / 9, 1 / 9], [1 / 8, 1 / 6], [1 / 12, 1 / 3]])), ("FES 1975-81", np.array(d["prices"])),
            ("jitter J=15", jitter(15, 3, rng)), ("compensated J=12", compensated(12, 3, rng))]


def test_pricers_agree():
    if not machine.gpu():
        return
    rng = np.random.default_rng(2)
    for name, P in cases():
        inst = Instance(P, None, spending=np.ones(len(P)))
        rum = SarpRUM(inst)
        g, fg = rum.sparse_graph(), rum.fly_graph()
        prs = [PR.SparseCPU(g), PR.SparseGPU(g), PR.DenseCPU(inst.masks, inst.offs, inst.J),
               PR.DenseGPU(inst.masks, inst.offs, inst.J), PR.FlyCPU(fg, inst.masks, inst.offs),
               PR.FlyGPU(fg, inst.masks, inst.offs)]
        w = Instance(P, None, spending=np.ones(len(P)), wide=True)                       # the same prices with two-word masks (0.1.4)
        wg = SarpRUM(w).fly_graph()
        prs += [PR.FlyCPU(wg, w.masks, w.offs), PR.FlyGPU(wg, w.masks, w.offs)]
        for _t in range(10):
            u = rng.standard_normal(inst.I)
            v0, r0 = prs[0].price(u)
            assert abs(u[r0].sum() - v0) < 1e-9
            for p in prs[1:]:
                v, r = p.price(u)
                assert abs(v - v0) < 1e-12 and np.array_equal(r, r0), (name, p.name, v, v0)


def test_flow_cg_gpu_equals_cpu():
    if not machine.gpu():
        return
    rng = np.random.default_rng(3)
    for name, P in cases()[1:]:
        inst = Instance(P, None, spending=np.ones(len(P)))
        rum = SarpRUM(inst)
        # near the polytope, like real data: 10 random rational types mixed, plus 5 % noise
        pr = PR.SparseCPU(rum.sparse_graph())
        eta = np.zeros(inst.I)
        for wgt in rng.dirichlet(np.ones(10)):
            eta[pr.price(rng.standard_normal(inst.I))[1]] += wgt
        p = 0.95 * eta + 0.05 * np.concatenate([rng.dirichlet(np.ones(n)) for n in inst.I_j])
        for master in ("simplex", "cone"):
            rs = [rum.calculate_distance(pihat=p, master=master, method="flow_cg",
                                         method_args={"device": dv, "layout": ly})
                  for dv, ly in (("cpu", "sparse"), ("gpu", "sparse"), ("gpu", "dense"), ("cpu", "fly"),
                                 ("gpu", "fly"))]
            for r in rs:
                assert r.exit_flag in (1, 2, 3), (name, master, r.method_args, r.message)
            assert max(abs(r.ub - rs[0].ub) for r in rs) < 1e-12, (name, master, [r.ub for r in rs])
            assert len({r.iterations for r in rs}) == 1, (name, master, [r.iterations for r in rs])


if __name__ == "__main__":
    if not machine.gpu():
        print("skipped: no usable GPU")
        sys.exit(0)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
