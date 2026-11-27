"""Patch construction by the LP tree (lp_tree): for budget j, a depth-first search over the budgets whose plane
crosses budget j's simplex, above then below, keeping a branch only when an LP finds a strict margin.

For budget j the patches are the cells that the other budget planes p_l'y = 1 cut out of the simplex
{y >= 0 : p_j'y = 1}. A label is a bitmask over budgets: bit l is 1 when the patch lies strictly below budget l
(affordable at l's prices). build_patches returns each budget's labels in KS order (the label read as a string,
budget 1 first, 0 before 1), with a witness bundle strictly inside each patch.

Mask words (since 0.1.4): up to 63 budgets a label is one uint64 (the arrays are 1-D); from 64 budgets, up to 127, it
is two (the arrays are N x 2: column 0 holds budgets 0-63, column 1 budgets 64-127). The LP tree works on Python
integers. wide=True forces the two-word form below 64 budgets too (the tests compare the two forms).

lp_tree needs SciPy >= 1.15 (scipy.optimize._highspy).
"""
import numpy as np
from scipy.optimize import linprog

LP_TOL = 1e-9       # the LP tree's strict margin


def margin(P, j, above, below):
    """max t s.t. p_j'y = 1, y >= 0, p_l'y >= 1 + t (l above), p_l'y <= 1 - t (l below)."""
    K = P.shape[1]
    c = np.zeros(K + 1)
    c[-1] = -1.0
    rows, rhs = [], []
    for l in above:
        rows.append(np.r_[-P[l], 1.0])
        rhs.append(-1.0)
    for l in below:
        rows.append(np.r_[P[l], 1.0])
        rhs.append(1.0)
    res = linprog(c, A_ub=np.array(rows) if rows else None, b_ub=np.array(rhs) if rows else None,
                  A_eq=np.r_[P[j], 0.0][None, :], b_eq=[1.0],
                  bounds=[(0, None)] * K + [(None, 1.0)], method="highs")
    return -res.fun if res.status == 0 else -np.inf


INHERIT = 1e-6      # the fast LP tree skips a child's LP when the parent's point is inside it by more than this


def lp_tree(P, j):
    """The LP tree with one persistent HiGHS model (since 0.1.4; the same patches as patches_of_budget, about 8x
    faster on degenerate prices): the model holds y (>= 0), t (<= 1), the budget row and the fixed rows, and two rows
    per crossing budget l, p_l'y - t >= 1 (above) and p_l'y + t <= 1 (below), inactive until the depth-first search
    sets one; each step changes one row's bounds and HiGHS re-solves from the last basis. A child whose side holds the
    parent's optimal point with slack above INHERIT (far above LP_TOL) is feasible with no LP and inherits the point.
    Returns (labels as Python integers, witnesses strictly inside the patches, LPs solved)."""
    from scipy.optimize._highspy import _core
    J, K = P.shape
    fixed_above, fixed_below, cross = [], [], []
    for l in range(J):
        if l == j:
            continue
        r = P[l] / P[j]
        if r.min() > 1 + 1e-12:
            fixed_above.append(l)
        elif r.max() < 1 - 1e-12:
            fixed_below.append(l)
        else:
            cross.append(l)
    h = _core._Highs()
    h.setOptionValue("output_flag", False)
    inf = h.getInfinity()
    h.addVars(K + 1, np.r_[np.zeros(K), -inf], np.r_[np.full(K, inf), 1.0])
    h.changeColCost(K, 1.0)
    h.changeObjectiveSense(_core.ObjSense.kMaximize)
    idx = np.arange(K + 1, dtype=np.int32)

    def row(coef, lo, hi):
        h.addRow(lo, hi, K + 1, idx, coef)
        return h.getNumRow() - 1

    row(np.r_[P[j], 0.0], 1.0, 1.0)
    for l in fixed_above:
        row(np.r_[P[l], -1.0], 1.0, inf)
    for l in fixed_below:
        row(np.r_[P[l], 1.0], -inf, 1.0)
    ra = [row(np.r_[P[l], -1.0], -inf, inf) for l in cross]
    rb = [row(np.r_[P[l], 1.0], -inf, inf) for l in cross]
    nlp = 0

    def solve():
        nonlocal nlp
        nlp += 1
        h.run()
        if h.getModelStatus() != _core.HighsModelStatus.kOptimal:
            return -np.inf, None
        x = np.array(h.getSolution().col_value)
        return float(x[K]), x[:K]

    out = []

    def rec(k, y, ty, mask):
        if k == len(cross):
            out.append((mask, y))
            return
        l = cross[k]
        g = float(P[l] @ y) - 1.0
        for side in (0, 1):                                     # above, then below, as patches_of_budget
            if side == 0:
                h.changeRowBounds(ra[k], 1.0, inf)
            else:
                h.changeRowBounds(rb[k], -inf, 1.0)
            s = g if side == 0 else -g
            if min(ty, s) > INHERIT:
                rec(k + 1, y, min(ty, s), mask | (side << l))
            else:
                t2, y2 = solve()
                if t2 > LP_TOL:
                    rec(k + 1, y2, t2, mask | (side << l))
            if side == 0:
                h.changeRowBounds(ra[k], -inf, inf)
            else:
                h.changeRowBounds(rb[k], -inf, inf)

    t0, y0 = solve()
    if t0 > LP_TOL:
        rec(0, y0, t0, sum(1 << l for l in fixed_below))
    return [m for m, _y in out], [y for _m, y in out], nlp


def patches_of_budget(args):
    """All sign vectors (as the set of budgets the patch lies strictly below) of budget j's patches, one scipy
    linprog per node (the reference for lp_tree, which budget_patches uses)."""
    P, j = args
    J = P.shape[0]
    # range of p_l'y over the simplex {y >= 0, p_j'y = 1}: vertices e_k / p_jk
    fixed_above, fixed_below, cross = [], [], []
    for l in range(J):
        if l == j:
            continue
        r = P[l] / P[j]
        if r.min() > 1 + 1e-12:
            fixed_above.append(l)          # budget j lies entirely above budget l
        elif r.max() < 1 - 1e-12:
            fixed_below.append(l)          # budget j lies entirely below budget l
        else:
            cross.append(l)
    out = []
    nlp = 1

    def rec(k, above, below, m):
        nonlocal nlp
        if k == len(cross):
            out.append((sorted(fixed_below + below), m))
            return
        l = cross[k]
        for side in (0, 1):
            a2 = above + [l] if side == 0 else above
            b2 = below + [l] if side == 1 else below
            nlp += 1
            m2 = margin(P, j, fixed_above + a2, fixed_below + b2)
            if m2 > LP_TOL:
                rec(k + 1, a2, b2, m2)

    m0 = margin(P, j, fixed_above, fixed_below)
    if m0 > LP_TOL:
        rec(0, [], [], m0)
    return j, out, nlp, fixed_above, fixed_below, cross


def ks_key(mask, J):
    """Sort key of the KS order: the label read left to right (budget 1 first) as a binary number."""
    return sum(((int(mask) >> l) & 1) << (J - 1 - l) for l in range(J))


def mask_words(labels, wide):
    """Python-integer labels as the label array: 1-D uint64, or N x 2 uint64 (budgets 0-63, then 64-127)."""
    if not wide:
        return np.array(labels, dtype=np.uint64)
    out = np.zeros((len(labels), 2), dtype=np.uint64)
    for i, m in enumerate(labels):
        out[i, 0] = m & 0xFFFFFFFFFFFFFFFF
        out[i, 1] = m >> 64
    return out


def mask_int(m):
    """One label of either array form as a Python integer."""
    return int(m) if np.ndim(m) == 0 else int(m[0]) | (int(m[1]) << 64)


def budget_patches(P, j, seed=0, wide=False):
    """Labels of budget j's patches (KS order), a witness bundle strictly inside each, and statistics, by the LP tree.
    wide: two-word masks (needed from 64 budgets on), the labels as an N x 2 array. seed is not used (kept for the
    callers; it was the vertex method's random direction)."""
    J, K = P.shape
    labels, wit, nlp = lp_tree(P, j)
    info = {"fallback": False, "lp_tree": True, "lps": nlp}
    return _ks_sorted(labels, wit, J, K, wide, j) + (info,)


def _ks_sorted(labels, wit, J, K, wide, j):
    """The labels (Python integers) and their witnesses in KS order, as the label array and an N x K array."""
    if len(set(labels)) != len(labels):
        raise RuntimeError(f"budget {j + 1}: a patch label was emitted twice; the prices are numerically degenerate")
    order = sorted(range(len(labels)), key=lambda i: ks_key(labels[i], J))
    return mask_words([labels[i] for i in order], wide), np.array([wit[i] for i in order]).reshape(len(labels), K)


def build_patches(P, seed=0, wide=None):
    """All budgets' patches: (list of label arrays in KS order, list of witness arrays, list of info dicts).
    wide=None: one-word masks up to 63 budgets, two-word masks from 64 to 127."""
    P = np.ascontiguousarray(P, dtype=np.float64)
    if P.shape[0] > 127:
        raise ValueError(f"at most 127 budgets (labels are at most two 64-bit words); got {P.shape[0]}")
    wide = P.shape[0] >= 64 if wide is None else bool(wide)
    if P.shape[0] >= 64 and not wide:
        raise ValueError(f"{P.shape[0]} budgets need two-word masks (wide=True)")
    res = [budget_patches(P, j, seed, wide) for j in range(P.shape[0])]
    return [r[0] for r in res], [r[1] for r in res], [r[2] for r in res]
