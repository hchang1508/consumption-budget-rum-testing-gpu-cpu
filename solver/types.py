"""Every rational type, for ks_qp (Kitamura and Stoye's method: list every type, then solve one QP).

A type picks one patch per budget. It is rational (SARP) when its revealed-preference graph is acyclic: an edge
l -> j whenever the patch picked on budget j lies below budget l. Depth-first over budgets 1..J, keeping for each
placed budget the set of budgets it reaches, as in analysis/sarp_data_stats.count_types at commit 5ea6c7d (which
reproduces KS Tables 4-5); written iteratively for numba. Two passes: count, then fill.
"""
import numpy as np
from numba import njit

from .defaults import NUMBA_CACHE


@njit(cache=NUMBA_CACHE)
def _types(masks, offs, J, fill, out, limit):
    one = np.uint64(1)
    reach_stack = np.zeros((J + 1, J), np.uint64)
    choice = np.zeros(J, np.int64)
    chosen = np.zeros(J, np.uint64)
    H = 0
    d = 0
    choice[0] = offs[0] - 1
    while d >= 0:
        choice[d] += 1
        if choice[d] >= offs[d + 1]:
            d -= 1
            continue
        L = masks[choice[d]]
        reach = reach_stack[d].copy()
        below_mask = (one << np.uint64(d)) - one
        lin = L & below_mask                    # edges l -> d from placed budgets
        lout = np.uint64(0)                     # edges d -> m: m's patch lies below budget d
        for m in range(d):
            if (chosen[m] >> np.uint64(d)) & one:
                lout |= one << np.uint64(m)
        down = np.uint64(0)
        for m in range(d):
            if (lout >> np.uint64(m)) & one:
                down |= reach[m] | (one << np.uint64(m))
        if down & lin:
            continue                            # a cycle: try the next patch
        reach[d] = down
        for l in range(d):
            if (reach[l] | (one << np.uint64(l))) & lin:
                reach[l] |= (one << np.uint64(d)) | down
        chosen[d] = L
        if d == J - 1:
            if fill:
                for b in range(J):
                    out[H, b] = choice[b]
            H += 1
            if H > limit:                       # more than the caller can use: stop counting
                return H
            continue
        reach_stack[d + 1] = reach
        d += 1
        choice[d] = offs[d] - 1
    return H


def count_types(masks, offs, J, limit=2 ** 62):
    """The number of rational types, or limit + 1 as soon as there are more than limit (on long blocks the count is
    astronomically large and a full count would never end)."""
    return int(_types(np.asarray(masks, np.uint64), np.asarray(offs, np.int64), J, False,
                      np.zeros((1, J), np.int32), limit))


def enumerate_types(masks, offs, J, max_types=10_000_000):
    """All rational types as an H x J array of patch rows (row index in KS order, one per budget)."""
    H = count_types(masks, offs, J, limit=max_types)
    if H > max_types:
        raise MemoryError(f"more than max_types = {max_types:,} rational types (the count stopped there); KS's method "
                          f"lists every one, so it cannot run here: use flow_cg")
    out = np.zeros((H, J), np.int32)
    H2 = _types(np.asarray(masks, np.uint64), np.asarray(offs, np.int64), J, True, out, H)
    assert H2 == H
    return out
