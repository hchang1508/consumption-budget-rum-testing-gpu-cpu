"""CPU tests: the examples of the pages, every method and master, against exact or independent references.

Run: python tests/test_cpu.py        (or pytest tests/)
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from solver import Instance, InputError, SarpRUM  # noqa: E402
from solver.types import count_types, enumerate_types  # noqa: E402


def FES_SPENDING(d):
    """The FES fixtures' prices are already divided by each year's median total expenditure: spending 1."""
    return np.ones(len(d["prices"]))


TOY_PRICES, TOY_SPEND = [[2, 1], [3, 4], [1, 4]], [9, 24, 12]
TOY_PI_Y1 = [0.2, 0.5, 0.3, 0.4, 0.4, 0.2, 0.3, 0.3, 0.4]          # the understanding page, line (y1) order
CPU_METHODS = [("flow_cg", {"device": "cpu", "layout": "sparse"}), ("flow_cg", {"device": "cpu", "layout": "dense"}),
               ("ks_qp", {}), ("ip_cg", {})]


def fes_block():
    d = json.load(open(os.path.join(ROOT, "tests/fixtures/fes_walkthrough.json")))
    years = [str(1900 + y) for y in d["years"]]
    pih = {}
    for j, y in enumerate(d["per_year"]):
        for p in y["patches"]:
            lab = "".join("-" if l == j else ("1" if p["mask"] >> l & 1 else "0") for l in range(len(years)))
            pih[(years[j], lab)] = p["households"] / y["households"]
    return Instance(d["prices"], pih, spending=FES_SPENDING(d), budgets=years, goods=d["goods"])


def gurobi_ok():
    from solver import machine
    return machine.gurobi()


def test_toy_all_methods():
    inst = Instance(TOY_PRICES, TOY_PI_Y1, order="y1", spending=TOY_SPEND)
    assert inst.I_j == [3, 3, 3]
    rum = SarpRUM(inst)
    methods = CPU_METHODS + ([("ks_qp", {"qp_backend": "gurobi"}), ("flow_qp", {})] if gurobi_ok() else [])
    for master in ("simplex", "cone"):
        for method, args in methods:
            r = rum.calculate_distance(method=method, master=master, method_args=args)
            assert r.exit_flag in (1, 2, 3), (method, master, r.exit_flag, r.message)
            assert abs(r.ub ** 2 - 0.03) < 1e-9 and r.lb <= r.ub, (method, master, r.ub, r.lb)
    r = rum.calculate_distance(method="flow_cg", method_args={"device": "cpu"}, abs_tol=1e-12, rel_tol=1e-12)
    # the projection of the understanding page, in KS order
    assert np.allclose(r.eta, [0.30, 0.45, 0.25, 0.45, 0.25, 0.30, 0.40, 0.30, 0.30], atol=1e-9)
    mix = {tuple(t): w for t, w in zip(r.types, r.weights)}
    assert abs(mix[("-00", "1-0", "01-")] - 0.30) < 1e-9 and abs(mix[("-11", "0-1", "00-")] - 0.25) < 1e-9


def test_orders_and_labels():
    inst = Instance(TOY_PRICES, TOY_PI_Y1, order="y1", spending=TOY_SPEND)
    assert [lab for _b, lab in inst.labels] == ["-00", "-10", "-11", "0-0", "0-1", "1-0", "00-", "01-", "11-"]
    ks = [0.2, 0.5, 0.3, 0.4, 0.2, 0.4, 0.4, 0.3, 0.3]
    assert np.allclose(inst.pihat, ks)
    assert np.allclose(Instance(TOY_PRICES, ks, spending=TOY_SPEND).pihat, ks)          # KS order by default
    lab = {(b, l): v for (b, l), v in zip(inst.labels, ks)}
    assert np.allclose(Instance(TOY_PRICES, lab, spending=TOY_SPEND).pihat, ks)
    scd = [0.3, 0.5, 0.2, 0.2, 0.4, 0.4, 0.3, 0.3, 0.4]                                     # descending mask
    assert np.allclose(Instance(TOY_PRICES, scd, order="scd_cpp", spending=TOY_SPEND).pihat, ks)


def test_input_checks():
    def raises(fn, text):
        try:
            fn()
        except InputError as e:
            assert text in str(e), str(e)
            return
        raise AssertionError("no error")
    bad = {("1", "-00"): 0.2, ("1", "-10"): 0.5, ("1", "-11"): 0.3, ("2", "1-1"): 1.0,
           ("3", "00-"): 0.4, ("3", "01-"): 0.3, ("3", "11-"): 0.3}
    raises(lambda: Instance(TOY_PRICES, bad, spending=TOY_SPEND), "no patch has label 1-1")
    raises(lambda: Instance(TOY_PRICES, None, spending=None), "spending is required")
    raises(lambda: Instance(TOY_PRICES, None, spending=[9, 24]), "one positive number per budget")
    try:
        Instance(TOY_PRICES, None)
    except TypeError as e:
        assert "spending" in str(e)
    else:
        raise AssertionError("an Instance without spending was accepted")
    raises(lambda: Instance([[2, 1], [3, 4], [4, 2]], None, spending=[9, 24, 18]), "same normalized prices")
    raises(lambda: Instance(TOY_PRICES, TOY_PI_Y1[:8], spending=TOY_SPEND), "the prices give 9 patches")
    raises(lambda: Instance(TOY_PRICES, [0.2, 0.5, 0.25] + TOY_PI_Y1[3:], spending=TOY_SPEND), "sum to 0.95")
    part = {k: v for k, v in zip(Instance(TOY_PRICES, None, spending=TOY_SPEND).labels,
                                 [0.2, 0.5, 0.3, 0.4, 0.2, 0.4, 0.4, 0.6, 0.0]) if v > 0}
    inst = Instance(TOY_PRICES, part, spending=TOY_SPEND)
    assert any("not in the input" in m for k, m in inst.report)


def test_three_goods_example():
    inst = Instance([[1, 1, 1], [1, 1, 2], [1, 2, 1]], None, spending=[6, 8, 11])
    labs = [lab for _b, lab in inst.labels]
    assert labs == ["-01", "-10", "-11", "0-0", "0-1", "1-1", "00-", "01-", "11-"], labs


def test_fes_block():
    inst = fes_block()
    assert inst.I_j == [5, 5, 6, 5, 4, 4, 7]
    assert count_types(inst.masks, inst.offs, inst.J) == 6409                     # KS Table 4
    rum = SarpRUM(inst)
    st = rum.sparse_graph().stats()
    assert (st["nodes"], st["edges"], st["arcs"]) == (22, 39, 107)
    methods = CPU_METHODS + ([("flow_qp", {})] if gurobi_ok() else [])
    for master, ref in (("simplex", 0.008524202695), ("cone", 0.008517763988)):
        for method, args in methods:
            r = rum.calculate_distance(method=method, master=master, method_args=args, abs_tol=1e-10, rel_tol=1e-8)
            assert r.exit_flag in (1, 2, 3), (method, master, r.exit_flag, r.message)
            assert abs(r.ub - ref) < 1e-11 and r.lb <= r.ub + 1e-15, (method, master, r.ub)


def test_ks32_against_scipy():
    from scipy.optimize import minimize, nnls
    P = np.array([[1 / 2, 1 / 4, 1 / 4], [1 / 4, 1 / 2, 1 / 4], [1 / 4, 1 / 4, 1 / 2]])
    inst = Instance(P, None, spending=np.ones(len(P)))
    assert inst.I_j == [4, 4, 4]                                                       # degenerate prices
    T = enumerate_types(inst.masks, inst.offs, 3)
    assert T.shape[0] == 25                                                            # 25 of 64 rational
    A = np.zeros((inst.I, T.shape[0]))
    for a in range(T.shape[0]):
        A[T[a], a] = 1.0
    rng = np.random.default_rng(5)
    rum = SarpRUM(inst)
    for trial in range(15):
        p = np.concatenate([rng.dirichlet(np.ones(n)) for n in inst.I_j])
        w = rng.uniform(0.5, 2.0, inst.I) if trial % 3 == 2 else np.ones(inst.I)
        sw = np.sqrt(w)
        ref_c = nnls(A * sw[:, None], p * sw)[1]
        H = A.shape[1]
        s = minimize(lambda v: (w * (A @ v - p) ** 2).sum(), np.full(H, 1 / H),
                     jac=lambda v: 2 * A.T @ (w * (A @ v - p)), method="SLSQP", bounds=[(0, None)] * H,
                     constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1}], options={"ftol": 1e-15, "maxiter": 2000})
        ref_s = np.sqrt(max(s.fun, 0.0))
        for method, args in CPU_METHODS:
            kw = dict(pihat=p, omega=w, method=method, method_args=args, abs_tol=1e-10, rel_tol=1e-9)
            rc = rum.calculate_distance(master="cone", **kw)
            rs = rum.calculate_distance(master="simplex", **kw)
            assert abs(rc.ub - ref_c) < 1e-7 and abs(rs.ub - ref_s) < 1e-7, (method, rc.ub, ref_c, rs.ub, ref_s)
            assert rc.ub <= rs.ub + 1e-12                                # the simplex lies in the cone
            assert rc.lb <= rc.ub and rs.lb <= rs.ub


def test_fes_1975_1999():
    """The full FES block (25 budgets, 3 goods, 715 patches, the households' own frequencies). Solver 0.1's simplex
    master cycled here and the call failed (exit -5 after 1,057 columns); the ratio-test master certifies it."""
    d = json.load(open(os.path.join(ROOT, "tests/fixtures/fes_1975_1999_3goods.json")))
    pih = {(b["year"], lab): c / b["households"] for b in d["budgets"] for lab, c in b["patches"]}
    inst = Instance(d["prices"], pih, spending=FES_SPENDING(d), budgets=d["years"])
    assert inst.I == d["I"] == 715
    ref = d["reference_simplex"]
    res = SarpRUM(inst).calculate_distance(method="flow_cg", method_args={"device": "cpu", "layout": "sparse"})
    assert res.exit_flag in (1, 2, 3), (res.exit_flag, res.message)
    assert res.lb <= ref["ub"] + 1e-12 and ref["lb"] <= res.ub + 1e-12, (res.lb, res.ub, ref)


def test_enter_only_master():
    """method_args enter_only=True (only the priced type enters the master): the same certified distance as the
    full master, for the simplex and the cone, on the toy and on the full FES block 1975-1999 (3 goods)."""
    d = json.load(open(os.path.join(ROOT, "tests/fixtures/fes_1975_1999_3goods.json")))
    pih = {(b["year"], lab): c / b["households"] for b in d["budgets"] for lab, c in b["patches"]}
    fes = Instance(d["prices"], pih, spending=FES_SPENDING(d), budgets=d["years"])
    toy = Instance([[2, 1], [3, 4], [1, 4]], [0.2, 0.5, 0.3, 0.4, 0.4, 0.2, 0.3, 0.3, 0.4], order="y1",
                   spending=[9, 24, 12])
    for inst in (toy, fes):
        for master in ("simplex", "cone"):
            res = {}
            for eo in (False, True):
                res[eo] = SarpRUM(inst).calculate_distance(
                    method="flow_cg", master=master,
                    method_args={"device": "cpu", "layout": "sparse", "enter_only": eo})
                assert res[eo].exit_flag in (1, 2, 3), (master, eo, res[eo].exit_flag, res[eo].message)
            a, b = res[False], res[True]
            assert a.lb <= b.ub + 1e-12 and b.lb <= a.ub + 1e-12, (master, a.lb, a.ub, b.lb, b.ub)
            assert b.info.get("enter_only") is True


def test_fly_layout_cpu():
    """layout="fly" (0.1.3: the reachable nodes and edges, the arcs found on the fly): the same nodes and edges as
    the stored graph, the same value and type as SparseCPU (random and tied weights), and the same flow_cg run
    (columns and bracket), on the toy and the full FES block 1975-1999 (3 goods)."""
    from solver.flow_cg import pricing as PR
    d = json.load(open(os.path.join(ROOT, "tests/fixtures/fes_1975_1999_3goods.json")))
    pih = {(b["year"], lab): c / b["households"] for b in d["budgets"] for lab, c in b["patches"]}
    fes = Instance(d["prices"], pih, spending=FES_SPENDING(d), budgets=d["years"])
    toy = Instance([[2, 1], [3, 4], [1, 4]], [0.2, 0.5, 0.3, 0.4, 0.4, 0.2, 0.3, 0.3, 0.4], order="y1",
                   spending=[9, 24, 12])
    rng = np.random.default_rng(5)
    for inst in (toy, fes):
        rum = SarpRUM(inst)
        sg, fg = rum.sparse_graph(), rum.fly_graph()
        assert sg.n_nodes == fg.n_nodes and sg.n_edges == fg.n_edges
        for k in ("node_mask", "layer_ptr", "edge_ptr", "edge_tail", "edge_budget"):
            assert np.array_equal(getattr(sg, k), getattr(fg, k)), k
        ref, fly = PR.SparseCPU(sg), PR.FlyCPU(fg, inst.masks, inst.offs)
        us = [rng.standard_normal(inst.I) for _ in range(20)] + \
             [rng.integers(-2, 3, inst.I).astype(np.float64) for _ in range(10)]     # ties
        for u in us:
            (v0, r0), (v1, r1) = ref.price(u), fly.price(u)
            assert v0 == v1 and np.array_equal(r0, r1), (v0, v1)
        for master in ("simplex", "cone"):
            a = rum.calculate_distance(method="flow_cg", master=master, method_args={"device": "cpu", "layout": "sparse"})
            b = rum.calculate_distance(method="flow_cg", master=master, method_args={"device": "cpu", "layout": "fly"})
            assert a.exit_flag in (1, 2, 3) and b.exit_flag == a.exit_flag, (a.message, b.message)
            assert (a.iterations, a.lb, a.ub) == (b.iterations, b.lb, b.ub), (master, a.iterations, b.iterations)
            assert b.info["graph"]["layout"] == "fly" and b.method_args["layout"] == "fly"


def test_fly_layout_auto_and_checks():
    """layout="auto" takes the fly layout when the stored graph is too large and J > 30 (here forced by a tiny
    sparse_max_nodes on 32 nested budgets, whose graph is a chain); an unknown layout is refused."""
    import solver.defaults as D
    P = [[1.0 + 0.01 * j, 1.0 + 0.01 * j, 1.0 + 0.01 * j] for j in range(32)]     # nested: one patch per budget
    inst = Instance(P, np.ones(32), spending=np.ones(32))
    keep = D.AUTO["sparse_max_nodes"]
    D.AUTO["sparse_max_nodes"] = 2
    try:
        res = SarpRUM(inst).calculate_distance(method="flow_cg", method_args={"device": "cpu"})
    finally:
        D.AUTO["sparse_max_nodes"] = keep
    assert res.method_args["layout"] == "fly" and res.exit_flag in (1, 2, 3), (res.method_args, res.message)
    assert res.ub < 1e-12 and res.info["graph"]["nodes"] == 33
    # the density rule: the FES block 1975-1999 (10 arcs per edge) keeps its stored arcs; with the threshold at 1
    # arc per edge it is "dense", and auto finds its arcs on the fly (on the CPU: far fewer than 1.5M edges)
    d = json.load(open(os.path.join(ROOT, "tests/fixtures/fes_1975_1999_3goods.json")))
    pih = {(b["year"], lab): c / b["households"] for b in d["budgets"] for lab, c in b["patches"]}
    fes = Instance(d["prices"], pih, spending=FES_SPENDING(d), budgets=d["years"])
    a = SarpRUM(fes).calculate_distance(method="flow_cg", method_args={"device": "cpu"})
    assert a.method_args["layout"] == "sparse", a.auto_reason
    keep = D.AUTO["fly_min_arcs_per_edge"]
    D.AUTO["fly_min_arcs_per_edge"] = 1
    try:
        rum = SarpRUM(fes)
        b = rum.calculate_distance(method="flow_cg")
    finally:
        D.AUTO["fly_min_arcs_per_edge"] = keep
    assert b.method_args == {**a.method_args, "layout": "fly", "device": "cpu"}, (b.method_args, b.auto_reason)
    assert abs(rum.density() - 21281 / 2122) < 1e-12, rum.density()        # exact: fewer than 20,000 edges
    assert (a.iterations, a.lb, a.ub) == (b.iterations, b.lb, b.ub)
    try:
        SarpRUM(inst).calculate_distance(method="flow_cg", method_args={"layout": "Sparse"})
    except ValueError as e:
        assert "layout must be" in str(e)
    else:
        raise AssertionError("an unknown layout was accepted")
    # beyond the fly layout's caps with J > 30 no layout fits: auto refuses before solving
    keep = (D.AUTO["sparse_max_nodes"], D.AUTO["fly_max_nodes"])
    D.AUTO["sparse_max_nodes"], D.AUTO["fly_max_nodes"] = 2, 2
    try:
        SarpRUM(inst).calculate_distance(method="flow_cg", method_args={"device": "cpu"})
    except RuntimeError as e:
        assert "too large for the fly layout" in str(e)
    else:
        raise AssertionError("auto accepted a graph beyond every layout")
    finally:
        D.AUTO["sparse_max_nodes"], D.AUTO["fly_max_nodes"] = keep


def test_init_types():
    """method_args init_types (0.1.5): a run started from a stopped run's columns certifies the same distance in
    fewer iterations; a row with two patches of a budget, or of the wrong width, is refused."""
    from solver.instance import InputError
    d = json.load(open(os.path.join(ROOT, "tests/fixtures/fes_1975_1999_3goods.json")))
    pih = {(b["year"], lab): c / b["households"] for b in d["budgets"] for lab, c in b["patches"]}
    rum = SarpRUM(Instance(d["prices"], pih, spending=FES_SPENDING(d), budgets=d["years"]))
    args = {"device": "cpu", "layout": "sparse"}
    a = rum.calculate_distance(method="flow_cg", method_args=dict(args, max_iters=30))
    rows = np.array(rum._run.types)                     # the stopped run's mixture
    b = rum.calculate_distance(method="flow_cg", method_args=dict(args, init_types=rows))
    c = rum.calculate_distance(method="flow_cg", method_args=args)
    assert a.exit_flag == -1 and b.exit_flag in (1, 2, 3) and c.exit_flag in (1, 2, 3)
    assert abs(b.ub - c.ub) <= 1e-5 and b.lb <= c.ub + 1e-9 and c.lb <= b.ub + 1e-9 and b.iterations < c.iterations
    bad = rows.copy()
    bad[0, 0] = bad[0, 1]
    for x in (bad, rows[:, :5]):
        try:
            rum.calculate_distance(method="flow_cg", method_args=dict(args, init_types=x))
        except InputError:
            continue
        raise AssertionError("init_types accepted a bad row")


def test_two_word_masks():
    """Two-word below-set masks (since 0.1.4, needed from 64 budgets): forced on the toy and on the full FES block
    1975-1999, they give the one-word form's labels, pihat, fly graph, density, pricing and flow_cg run exactly; a
    70-budget instance (nested budgets, one patch each) takes them by itself and runs on the fly layout."""
    from solver.flow_cg import pricing as PR
    d = json.load(open(os.path.join(ROOT, "tests/fixtures/fes_1975_1999_3goods.json")))
    pih = {(b["year"], lab): c / b["households"] for b in d["budgets"] for lab, c in b["patches"]}
    pairs = [(Instance([[2, 1], [3, 4], [1, 4]], [0.2, 0.5, 0.3, 0.4, 0.4, 0.2, 0.3, 0.3, 0.4], order="y1",
                       spending=[9, 24, 12], wide=w) for w in (False, True)),
             (Instance(d["prices"], pih, spending=FES_SPENDING(d), budgets=d["years"], wide=w) for w in (False, True))]
    rng = np.random.default_rng(9)
    for n, w in ((next(p), next(p)) for p in pairs):
        assert not n.wide and w.wide and w.masks.shape == (n.I, 2)
        assert n.labels == w.labels and np.array_equal(n.pihat, w.pihat)
        assert np.array_equal(n.masks, w.masks[:, 0]) and not w.masks[:, 1].any()
        rn, rw = SarpRUM(n), SarpRUM(w)
        fn, fw = rn.fly_graph(), rw.fly_graph()
        assert np.array_equal(fn.node_mask, fw.node_lo) and not fw.node_hi.any()
        for k in ("layer_ptr", "edge_ptr", "edge_tail", "edge_budget"):
            assert np.array_equal(getattr(fn, k), getattr(fw, k)), k
        assert rn.density() == rw.density()
        a, b = PR.FlyCPU(fn, n.masks, n.offs), PR.FlyCPU(fw, w.masks, w.offs)
        for u in [rng.standard_normal(n.I) for _ in range(10)] + [rng.integers(-2, 3, n.I).astype(float)]:
            (v0, r0), (v1, r1) = a.price(u), b.price(u)
            assert v0 == v1 and np.array_equal(r0, r1)
        x = rn.calculate_distance(method_args={"device": "cpu", "layout": "fly"})
        y = rw.calculate_distance(method_args={"device": "cpu"})                     # wide: auto takes fly
        assert y.method_args["layout"] == "fly" and (x.iterations, x.lb, x.ub) == (y.iterations, y.lb, y.ub)
        assert y.info["graph"]["mask_words"] == 2
    P = [[1.0 + 0.01 * j] * 3 for j in range(70)]                                   # 70 nested budgets
    big = Instance(P, np.ones(70), spending=np.ones(70))
    assert big.wide and big.masks.shape == (70, 2)
    assert int(big.masks[69, 0]) == (1 << 64) - 1 and int(big.masks[69, 1]) == (1 << 5) - 1   # below 0-68
    res = SarpRUM(big).calculate_distance()
    assert res.method_args["layout"] == "fly" and res.exit_flag in (1, 2, 3) and res.ub < 1e-12
    assert res.info["graph"]["nodes"] == 71
    for method in ("ks_qp", "flow_qp"):
        try:
            SarpRUM(big).calculate_distance(method=method)
        except RuntimeError as e:
            assert "one-word masks" in str(e)
        else:
            raise AssertionError(method + " accepted 70 budgets")


def test_factor_kernels():
    """The master's factor kernels since 0.1.6 (parallel solves from PAR_MIN columns, deletes row by row) against
    0.1.5's sequential kernels, copied here: the same bits in the solutions, the factor's lower triangle and the kept
    forward solves, below and above PAR_MIN, over a chain of deletes and adds; and SimplexMaster above PAR_MIN
    reaches the active-set optimum (every multiplier of a column out of use >= -tol)."""
    from numba import njit
    import solver.master as M
    from solver import defaults as D

    @njit(cache=False)
    def fwd(L, b, k):
        y = np.empty(k)
        for i in range(k):
            s = b[i]
            for j in range(i):
                s -= L[i, j] * y[j]
            y[i] = s / L[i, i]
        return y

    @njit(cache=False)
    def fwd2(L, b1, b2, k):
        y1, y2 = np.empty(k), np.empty(k)
        for i in range(k):
            s1, s2 = b1[i], b2[i]
            for j in range(i):
                s1 -= L[i, j] * y1[j]
                s2 -= L[i, j] * y2[j]
            y1[i], y2[i] = s1 / L[i, i], s2 / L[i, i]
        return y1, y2

    @njit(cache=False)
    def bwd2(L, y1, y2, k):
        x1, x2 = y1.copy(), y2.copy()
        for i in range(k - 1, -1, -1):
            x1[i] /= L[i, i]
            x2[i] /= L[i, i]
            a, b = x1[i], x2[i]
            for j in range(i):
                x1[j] -= L[i, j] * a
                x2[j] -= L[i, j] * b
        return x1, x2

    @njit(cache=False)
    def remove_y(L, p, k, Y):                       # 0.1.5: column pair by column pair over all rows
        for i in range(p, k - 1):
            for j in range(k):
                L[i, j] = L[i + 1, j]
        for j in range(k):
            L[k - 1, j] = 0.0
        for r in range(p, k - 1):
            a, b = L[r, r], L[r, r + 1]
            rho = np.sqrt(a * a + b * b)
            if rho == 0.0:
                continue
            c, s = a / rho, b / rho
            for i in range(r, k - 1):
                x, y = L[i, r], L[i, r + 1]
                L[i, r] = c * x + s * y
                L[i, r + 1] = -s * x + c * y
            for t in range(Y.shape[0]):
                x, y = Y[t, r], Y[t, r + 1]
                Y[t, r] = c * x + s * y
                Y[t, r + 1] = -s * x + c * y
        for i in range(k):
            L[i, k - 1] = 0.0
        for t in range(Y.shape[0]):
            Y[t, k - 1] = 0.0

    rng = np.random.default_rng(16)
    for k in (300, M.PAR_MIN + 277):
        A = rng.standard_normal((k, k + 20)) / np.sqrt(k)
        L0 = np.zeros((k + 64, k + 64))
        L0[:k, :k] = np.linalg.cholesky(A @ A.T + 1e-3 * np.eye(k))
        iu = np.triu_indices(k, 1)                      # above-diagonal values, as deletes leave them: never read
        sel = rng.random(iu[0].size) < 0.01
        L0[iu[0][sel], iu[1][sel]] = 1e-17
        b1, b2 = rng.standard_normal(k), rng.standard_normal(k)
        keep = D.AUTO["master_threads"]
        try:
            for threads in (keep, 3, None):             # the thread count does not change the numbers
                D.AUTO["master_threads"] = threads
                assert np.array_equal(M._fwd(L0, b1, k), fwd(L0, b1, k))
                for got, ref in ((M._fwd2(L0, b1, b2, k), fwd2(L0, b1, b2, k)),
                                 (M._bwd2(L0, b1, b2, k), bwd2(L0, b1, b2, k))):
                    assert np.array_equal(got[0], ref[0]) and np.array_equal(got[1], ref[1])
        finally:
            D.AUTO["master_threads"] = keep
        La, Lb = L0.copy(), L0.copy()
        Ya = np.zeros((2, L0.shape[0]))
        Ya[:, :k] = rng.standard_normal((2, k))
        Yb = Ya.copy()
        kk = k
        for step in range(24):
            if step % 3 < 2:                            # deletes: the top, the bottom, anywhere
                p = (0, kk - 1, int(rng.integers(0, kk)))[step % 3 if step < 3 else 2]
                remove_y(La, p, kk, Ya)
                M._remove_y(Lb, p, kk, Yb)
                kk -= 1
            else:                                       # an add: the new row L^-1 q
                q = rng.standard_normal(kk) * 0.01
                la, lb = fwd(La, q, kk), M._fwd(Lb, q, kk)
                assert np.array_equal(la, lb)
                La[kk, :kk], Lb[kk, :kk] = la, lb
                La[kk, kk] = Lb[kk, kk] = 1.0
                kk += 1
            assert np.array_equal(np.tril(La[:kk, :kk]), np.tril(Lb[:kk, :kk]))
            assert np.array_equal(Ya[:, :kk], Yb[:, :kk])
            got, ref = M._bwd2(Lb, Yb[0, :kk].copy(), Yb[1, :kk].copy(), kk), bwd2(La, Ya[0, :kk].copy(),
                                                                                  Ya[1, :kk].copy(), kk)
            assert np.array_equal(got[0], ref[0]) and np.array_equal(got[1], ref[1])
        Lc = L0.copy()                                  # the delete without Y: the same factor
        M._remove(Lc, 5, k)
        Ld, Yd = L0.copy(), np.zeros((2, L0.shape[0]))
        remove_y(Ld, 5, k, Yd)
        assert np.array_equal(np.tril(Lc[:k - 1, :k - 1]), np.tril(Ld[:k - 1, :k - 1]))
    # SimplexMaster with more than PAR_MIN columns in use: a Gram matrix of random 0/1 columns and h = Q x0 for an
    # x0 > 0 on the simplex, so x0 is the optimum (every column in use); started from one column, then from all
    K, n = M.PAR_MIN + 400, 3000
    B = (rng.random((n, K)) < 0.02).astype(float)
    x0 = rng.random(K) + 0.5
    x0 /= x0.sum()
    Q = B.T @ B
    h = Q @ x0
    for init in (None, list(range(K))):
        sm = M.SimplexMaster()
        x, support = sm.solve(Q, h, init=init)
        x = M.feasible("simplex", x)
        assert len(support) == K and abs(x.sum() - 1.0) < 1e-12
        assert float(np.abs(x - x0).max()) < 1e-8 * float(x0.max()), float(np.abs(x - x0).max())
        assert np.array_equal(sm.ch.working(), np.array(sm.ch.idx))   # the array copy of the working set
    ch = M.IncChol(1e-12)                               # a renumbering by assignment (scd_test's compact)
    for j in (4, 9, 2):
        ch.add(Q, j)
    ch.idx = [0, 1, 2]
    assert ch.idx == [0, 1, 2] and np.array_equal(ch.working(), [0, 1, 2])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
