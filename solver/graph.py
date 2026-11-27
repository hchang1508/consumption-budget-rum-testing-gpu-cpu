"""The multi-arc flow graph of the note (Theorem 2), built from the patch labels.

A node is a set S of budgets already placed (ranked above the rest). Patch (j, i) labels the arc
S -> S + {j} when its below-set lies inside S, i.e. (mask & ~S) == 0. Paths from the empty set to the full set
are (rational type, ranking) pairs, and every reachable node can be completed to the full set.

Sparse layout (SparseGraph): only the nodes reachable from the empty set, layer by layer (layer k = k budgets
placed), with every node's incoming edges (tail node, budget) and each edge's arcs (the patch rows allowed).
Nodes are numbered layer by layer, so one pass in index order respects every arc.

Dense layout: all 2^J subsets, arcs found on the fly from the masks (no graph is stored); see flow_cg/pricing.py.

Fly layout (FlyGraph, since 0.1.3): the reachable nodes and their incoming edges, as in the sparse layout, but no
arcs: an arc of edge (U, j) is a patch q of budget j with (mask_q & ~U) == 0, which the pricer tests on the fly, as
the dense layout does. A stored graph needs 8 bytes per arc; this one needs none, which is what makes graphs with
billions of arcs fit. Whether
budget j can be added at U only needs j's minimal masks (a mask inside U exists iff a minimal one does), so the
node and edge passes run on those, one numba thread per node of a layer.
"""
import numpy as np
from numba import njit, prange

from .defaults import NUMBA_CACHE


@njit(cache=NUMBA_CACHE)
def _expand(layer, masks, offs, J):
    """Candidate nodes of the next layer (unsorted, with repeats): U + {j} for every j that has a patch whose
    below-set lies inside U."""
    out = np.empty(layer.shape[0] * J, np.uint64)
    n = 0
    one = np.uint64(1)
    for t in range(layer.shape[0]):
        U = layer[t]
        for j in range(J):
            if (U >> np.uint64(j)) & one:
                continue
            for q in range(offs[j], offs[j + 1]):
                if masks[q] & ~U == 0:
                    out[n] = U | (one << np.uint64(j))
                    n += 1
                    break
    return out[:n]


@njit(cache=NUMBA_CACHE)
def _edges(node_mask, layer_ptr, masks, offs, J, count_only, edge_ptr, edge_tail, edge_budget, arc_ptr, arc_row):
    """Incoming edges and arcs of every node (two passes: count, then fill)."""
    ne = 0
    na = 0
    one = np.uint64(1)
    for k in range(1, J + 1):
        lo, hi = layer_ptr[k - 1], layer_ptr[k]
        prev = node_mask[lo:hi]
        for t in range(layer_ptr[k], layer_ptr[k + 1]):
            T = node_mask[t]
            if not count_only:
                edge_ptr[t] = ne
            for j in range(J):
                if not (T >> np.uint64(j)) & one:
                    continue
                U = T ^ (one << np.uint64(j))
                pos = np.searchsorted(prev, U)
                if pos >= prev.shape[0] or prev[pos] != U:
                    continue
                first = True
                for q in range(offs[j], offs[j + 1]):
                    if masks[q] & ~U == 0:
                        if first:
                            if not count_only:
                                edge_tail[ne] = lo + pos
                                edge_budget[ne] = j
                                arc_ptr[ne] = na
                            ne += 1
                            first = False
                        if not count_only:
                            arc_row[na] = q
                        na += 1
    if not count_only:
        edge_ptr[node_mask.shape[0]] = ne
        arc_ptr[ne] = na
    return ne, na


class TooDense(RuntimeError):
    """The reachable graph is too large to store; use the dense layout."""


class SparseGraph:
    """Reachable nodes and their incoming edges and arcs, as flat arrays (CSR by head node)."""

    def __init__(self, masks, offs, J, max_nodes=5_000_000, max_arcs=200_000_000):
        masks = np.ascontiguousarray(masks, dtype=np.uint64)
        offs = np.ascontiguousarray(offs, dtype=np.int64)
        mm, moffs = minimal_masks(masks, offs, J)           # the nodes need only these (since 0.1.3; same nodes)
        mm, moffs = np.ascontiguousarray(mm), np.ascontiguousarray(moffs)
        layers = [np.zeros(1, dtype=np.uint64)]
        total = 1
        for _k in range(J):
            nxt = np.unique(_expand(layers[-1], mm, moffs, J))
            total += nxt.shape[0]
            if total > max_nodes:
                raise TooDense(f"more than {max_nodes:,} reachable nodes")
            layers.append(nxt)
        self.J = J
        self.node_mask = np.concatenate(layers)
        self.layer_ptr = np.zeros(J + 2, dtype=np.int64)
        for k, L in enumerate(layers):
            self.layer_ptr[k + 1] = self.layer_ptr[k] + L.shape[0]
        n = self.node_mask.shape[0]
        z = np.zeros(1, dtype=np.int64)
        ne, na = _edges(self.node_mask, self.layer_ptr, masks, offs, J, True, z, z, z, z, z)
        if na > max_arcs:
            raise TooDense(f"{na:,} arcs (more than {max_arcs:,})")
        self.edge_ptr = np.zeros(n + 1, dtype=np.int64)
        self.edge_tail = np.zeros(ne, dtype=np.int64)
        self.edge_budget = np.zeros(ne, dtype=np.int64)
        self.arc_ptr = np.zeros(ne + 1, dtype=np.int64)
        self.arc_row = np.zeros(na, dtype=np.int64)
        _edges(self.node_mask, self.layer_ptr, masks, offs, J, False, self.edge_ptr, self.edge_tail,
               self.edge_budget, self.arc_ptr, self.arc_row)
        assert layers[-1].shape[0] == 1 and int(layers[-1][0]) == (1 << J) - 1, "the full set is not reachable"
        self.n_nodes, self.n_edges, self.n_arcs = n, int(ne), int(na)
        self.widths = [int(L.shape[0]) for L in layers]

    def stats(self):
        return {"layout": "sparse", "nodes": self.n_nodes, "nodes_of": 2 ** self.J, "edges": self.n_edges,
                "arcs": self.n_arcs, "widest_layer": max(self.widths)}


def all_subsets_reachable(masks, offs, J):
    """True when every budget has a patch above all others (label all 0): then every subset is a node."""
    return all(any(not np.any(masks[q]) for q in range(offs[j], offs[j + 1])) for j in range(J))


# ---------------------------------------------------------------------------------------------------- fly layout
@njit(cache=NUMBA_CACHE)
def minimal_masks(masks, offs, J):
    """Per budget, the patch masks with no other mask of the same budget inside them (fewest bits first)."""
    out = np.empty(masks.shape[0], np.uint64)
    moffs = np.zeros(J + 1, np.int64)
    n = 0
    for j in range(J):
        a, b = offs[j], offs[j + 1]
        start = n
        cand = masks[a:b].copy()
        pc = np.zeros(b - a, np.int64)
        for t in range(b - a):
            x = cand[t]
            c = 0
            while x:
                x &= x - np.uint64(1)
                c += 1
            pc[t] = c
        order = np.argsort(pc, kind="mergesort")
        for t in order:
            m = cand[t]
            dominated = False
            for s in range(start, n):
                if out[s] & ~m == 0:
                    dominated = True
                    break
            if not dominated:
                out[n] = m
                n += 1
        moffs[j + 1] = n
    return out[:n], moffs


@njit(parallel=True, cache=NUMBA_CACHE)
def _expand_par(layer, mm, moffs, J, count_only, ptr, out, cnt):
    """_expand with one thread per node: count the budgets each node can take next, or write U + {j} for them."""
    one = np.uint64(1)
    for t in prange(layer.shape[0]):
        U = layer[t]
        n = 0
        base = 0 if count_only else ptr[t]
        for j in range(J):
            if (U >> np.uint64(j)) & one:
                continue
            for q in range(moffs[j], moffs[j + 1]):
                if mm[q] & ~U == 0:
                    if not count_only:
                        out[base + n] = U | (one << np.uint64(j))
                    n += 1
                    break
        if count_only:
            cnt[t] = n


@njit(parallel=True, cache=NUMBA_CACHE)
def _in_edges(node_mask, lo_prev, hi_prev, lo, hi, mm, moffs, J, count_only, edge_ptr, edge_tail, edge_budget, cnt):
    """The incoming edges of the nodes lo..hi-1 of a layer (tail in the previous layer, budget j ascending): count
    them, or write them from edge_ptr."""
    prev = node_mask[lo_prev:hi_prev]
    one = np.uint64(1)
    for i in prange(hi - lo):
        t = lo + i
        T = node_mask[t]
        n = 0
        base = 0 if count_only else edge_ptr[t]
        for j in range(J):
            if not (T >> np.uint64(j)) & one:
                continue
            U = T ^ (one << np.uint64(j))
            pos = np.searchsorted(prev, U)
            if pos >= prev.shape[0] or prev[pos] != U:
                continue
            for q in range(moffs[j], moffs[j + 1]):
                if mm[q] & ~U == 0:
                    if not count_only:
                        edge_tail[base + n] = lo_prev + pos
                        edge_budget[base + n] = j
                    n += 1
                    break
        if count_only:
            cnt[i] = n


@njit(cache=NUMBA_CACHE)
def _arc_counts(node_mask, edge_tail, edge_budget, masks, offs, idx, out):
    for i in range(idx.shape[0]):
        e = idx[i]
        U = node_mask[edge_tail[e]]
        j = edge_budget[e]
        c = 0
        for q in range(offs[j], offs[j + 1]):
            if masks[q] & ~U == 0:
                c += 1
        out[i] = c


def arcs_per_edge(g, masks, offs, sample=20_000, seed=0):
    """The graph's density: the mean number of arcs on an edge of g (a FlyGraph), exact for up to `sample` edges,
    else from `sample` edges drawn at random (with replacement, a fixed seed)."""
    ne = g.n_edges
    if ne == 0:
        return 0.0
    idx = np.arange(ne, dtype=np.int64) if ne <= sample else \
        np.sort(np.random.default_rng(seed).integers(0, ne, sample)).astype(np.int64)
    out = np.zeros(idx.shape[0], np.int64)
    masks = np.asarray(masks, np.uint64)
    offs = np.ascontiguousarray(offs, np.int64)
    if g.wide:
        _arc_counts_w(g.node_lo, g.node_hi, g.edge_tail, g.edge_budget, np.ascontiguousarray(masks[:, 0]),
                      np.ascontiguousarray(masks[:, 1]), offs, idx, out)
    else:
        _arc_counts(g.node_mask, g.edge_tail, g.edge_budget, np.ascontiguousarray(masks), offs, idx, out)
    return float(out.mean())


# ---------------------------------------------------------------------------------------------------- two-word masks
# From 64 budgets (up to 127) a set of budgets is two uint64 words: lo = budgets 0-63, hi = budgets 64-127. A layer's
# nodes are sorted by (hi, lo), which for one-word data is the order above, so the two forms number the nodes alike.
@njit(cache=NUMBA_CACHE)
def minimal_masks_w(lo, hi, offs, J):
    """minimal_masks for two-word masks: (lo, hi, offsets)."""
    olo = np.empty(lo.shape[0], np.uint64)
    ohi = np.empty(lo.shape[0], np.uint64)
    moffs = np.zeros(J + 1, np.int64)
    n = 0
    for j in range(J):
        a, b = offs[j], offs[j + 1]
        start = n
        pc = np.zeros(b - a, np.int64)
        for t in range(b - a):
            c = 0
            x = lo[a + t]
            while x:
                x &= x - np.uint64(1)
                c += 1
            x = hi[a + t]
            while x:
                x &= x - np.uint64(1)
                c += 1
            pc[t] = c
        order = np.argsort(pc, kind="mergesort")
        for t in order:
            mlo, mhi = lo[a + t], hi[a + t]
            dominated = False
            for s in range(start, n):
                if olo[s] & ~mlo == 0 and ohi[s] & ~mhi == 0:
                    dominated = True
                    break
            if not dominated:
                olo[n] = mlo
                ohi[n] = mhi
                n += 1
        moffs[j + 1] = n
    return olo[:n], ohi[:n], moffs


@njit(parallel=True, cache=NUMBA_CACHE)
def _expand_par_w(Llo, Lhi, mlo, mhi, moffs, J, count_only, ptr, olo, ohi, cnt):
    """_expand_par for two-word node and patch masks."""
    one = np.uint64(1)
    for t in prange(Llo.shape[0]):
        Ulo = Llo[t]
        Uhi = Lhi[t]
        n = 0
        base = 0 if count_only else ptr[t]
        for j in range(J):
            if j < 64:
                if (Ulo >> np.uint64(j)) & one:
                    continue
            elif (Uhi >> np.uint64(j - 64)) & one:
                continue
            for q in range(moffs[j], moffs[j + 1]):
                if mlo[q] & ~Ulo == 0 and mhi[q] & ~Uhi == 0:
                    if not count_only:
                        if j < 64:
                            olo[base + n] = Ulo | (one << np.uint64(j))
                            ohi[base + n] = Uhi
                        else:
                            olo[base + n] = Ulo
                            ohi[base + n] = Uhi | (one << np.uint64(j - 64))
                    n += 1
                    break
        if count_only:
            cnt[t] = n


def _unique_w(lo, hi):
    """The distinct (lo, hi) pairs, sorted by hi then lo."""
    if lo.shape[0] == 0:
        return lo, hi
    order = np.lexsort((lo, hi))
    lo, hi = lo[order], hi[order]
    keep = np.ones(lo.shape[0], dtype=np.bool_)
    keep[1:] = (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
    return np.ascontiguousarray(lo[keep]), np.ascontiguousarray(hi[keep])


@njit(cache=NUMBA_CACHE)
def _find_w(plo, phi, xlo, xhi):
    """The position of (xlo, xhi) in arrays sorted by (hi, lo), or -1."""
    a, b = 0, plo.shape[0]
    while a < b:
        m = (a + b) // 2
        if phi[m] < xhi or (phi[m] == xhi and plo[m] < xlo):
            a = m + 1
        else:
            b = m
    if a < plo.shape[0] and plo[a] == xlo and phi[a] == xhi:
        return a
    return -1


@njit(parallel=True, cache=NUMBA_CACHE)
def _in_edges_w(nlo, nhi, lo_prev, hi_prev, lo, hi, mlo, mhi, moffs, J, count_only, edge_ptr, edge_tail, edge_budget,
                cnt):
    """_in_edges for two-word node and patch masks."""
    plo = nlo[lo_prev:hi_prev]
    phi = nhi[lo_prev:hi_prev]
    one = np.uint64(1)
    for i in prange(hi - lo):
        t = lo + i
        Tlo = nlo[t]
        Thi = nhi[t]
        n = 0
        base = 0 if count_only else edge_ptr[t]
        for j in range(J):
            if j < 64:
                if not (Tlo >> np.uint64(j)) & one:
                    continue
                Ulo = Tlo ^ (one << np.uint64(j))
                Uhi = Thi
            else:
                if not (Thi >> np.uint64(j - 64)) & one:
                    continue
                Ulo = Tlo
                Uhi = Thi ^ (one << np.uint64(j - 64))
            pos = _find_w(plo, phi, Ulo, Uhi)
            if pos < 0:
                continue
            for q in range(moffs[j], moffs[j + 1]):
                if mlo[q] & ~Ulo == 0 and mhi[q] & ~Uhi == 0:
                    if not count_only:
                        edge_tail[base + n] = lo_prev + pos
                        edge_budget[base + n] = j
                    n += 1
                    break
        if count_only:
            cnt[i] = n


@njit(cache=NUMBA_CACHE)
def _arc_counts_w(nlo, nhi, edge_tail, edge_budget, lo, hi, offs, idx, out):
    for i in range(idx.shape[0]):
        e = idx[i]
        Ulo = nlo[edge_tail[e]]
        Uhi = nhi[edge_tail[e]]
        j = edge_budget[e]
        c = 0
        for q in range(offs[j], offs[j + 1]):
            if lo[q] & ~Ulo == 0 and hi[q] & ~Uhi == 0:
                c += 1
        out[i] = c


class FlyGraph:
    """Reachable nodes and their incoming edges as flat arrays (CSR by head node), no arcs (the fly layout).

    The same nodes, edge order and edges as SparseGraph (edge_tail as int32, edge_budget as uint8); the arcs of an
    edge are found by the pricer. Layers are expanded in chunks of `chunk` nodes, so a wide layer's candidates never
    sit in memory at once."""

    def __init__(self, masks, offs, J, max_nodes=200_000_000, max_edges=2_000_000_000, chunk=4_000_000):
        masks = np.ascontiguousarray(masks, dtype=np.uint64)
        offs = np.ascontiguousarray(offs, dtype=np.int64)
        self.wide = masks.ndim == 2
        if self.wide:
            self._build_wide(masks, offs, J, max_nodes, max_edges, chunk)
            return
        mm, moffs = minimal_masks(masks, offs, J)
        mm, moffs = np.ascontiguousarray(mm), np.ascontiguousarray(moffs)
        z, zu = np.zeros(1, np.int64), np.zeros(1, np.uint64)
        layers = [np.zeros(1, dtype=np.uint64)]
        total = 1
        for _k in range(J):
            cur, parts = layers[-1], []
            for a in range(0, cur.shape[0], chunk):
                L = np.ascontiguousarray(cur[a:a + chunk])
                cnt = np.zeros(L.shape[0], np.int64)
                _expand_par(L, mm, moffs, J, True, z, zu, cnt)
                ptr = np.zeros(L.shape[0] + 1, np.int64)
                np.cumsum(cnt, out=ptr[1:])
                out = np.empty(int(ptr[-1]), np.uint64)
                _expand_par(L, mm, moffs, J, False, ptr, out, cnt)
                parts.append(np.unique(out))
            nxt = parts[0] if len(parts) == 1 else np.unique(np.concatenate(parts))
            total += nxt.shape[0]
            if total > max_nodes:
                raise TooDense(f"more than {max_nodes:,} reachable nodes")
            layers.append(nxt)
        self.J = J
        self.node_mask = np.concatenate(layers)
        self.layer_ptr = np.zeros(J + 2, dtype=np.int64)
        for k, L in enumerate(layers):
            self.layer_ptr[k + 1] = self.layer_ptr[k] + L.shape[0]
        n = self.node_mask.shape[0]
        assert n < 2 ** 31, "node indices are int32"
        self.edge_ptr = np.zeros(n + 1, dtype=np.int64)
        zi, zb = np.zeros(1, np.int32), np.zeros(1, np.uint8)
        for k in range(1, J + 1):
            lo, hi = int(self.layer_ptr[k]), int(self.layer_ptr[k + 1])
            cnt = np.zeros(hi - lo, np.int64)
            _in_edges(self.node_mask, int(self.layer_ptr[k - 1]), lo, lo, hi, mm, moffs, J, True, z, zi, zb, cnt)
            self.edge_ptr[lo + 1:hi + 1] = self.edge_ptr[lo] + np.cumsum(cnt)
        ne = int(self.edge_ptr[-1])
        if ne > max_edges:
            raise TooDense(f"{ne:,} edges (more than {max_edges:,})")
        self.edge_tail = np.empty(ne, dtype=np.int32)
        self.edge_budget = np.empty(ne, dtype=np.uint8)
        for k in range(1, J + 1):
            lo, hi = int(self.layer_ptr[k]), int(self.layer_ptr[k + 1])
            _in_edges(self.node_mask, int(self.layer_ptr[k - 1]), lo, lo, hi, mm, moffs, J, False, self.edge_ptr,
                      self.edge_tail, self.edge_budget, z)
        assert layers[-1].shape[0] == 1 and int(layers[-1][0]) == (1 << J) - 1, "the full set is not reachable"
        self.n_nodes, self.n_edges = n, ne
        self.n_minimal_masks = int(mm.shape[0])
        self.widths = [int(L.shape[0]) for L in layers]

    def _build_wide(self, masks, offs, J, max_nodes, max_edges, chunk):
        """The same construction with two-word masks: node_lo, node_hi in place of node_mask."""
        mlo, mhi, moffs = minimal_masks_w(np.ascontiguousarray(masks[:, 0]), np.ascontiguousarray(masks[:, 1]), offs, J)
        mlo, mhi, moffs = np.ascontiguousarray(mlo), np.ascontiguousarray(mhi), np.ascontiguousarray(moffs)
        z, zu = np.zeros(1, np.int64), np.zeros(1, np.uint64)
        layers = [(np.zeros(1, dtype=np.uint64), np.zeros(1, dtype=np.uint64))]
        total = 1
        for _k in range(J):
            clo, chi = layers[-1]
            plo, phi = [], []
            for a in range(0, clo.shape[0], chunk):
                Llo, Lhi = np.ascontiguousarray(clo[a:a + chunk]), np.ascontiguousarray(chi[a:a + chunk])
                cnt = np.zeros(Llo.shape[0], np.int64)
                _expand_par_w(Llo, Lhi, mlo, mhi, moffs, J, True, z, zu, zu, cnt)
                ptr = np.zeros(Llo.shape[0] + 1, np.int64)
                np.cumsum(cnt, out=ptr[1:])
                olo, ohi = np.empty(int(ptr[-1]), np.uint64), np.empty(int(ptr[-1]), np.uint64)
                _expand_par_w(Llo, Lhi, mlo, mhi, moffs, J, False, ptr, olo, ohi, cnt)
                ulo, uhi = _unique_w(olo, ohi)
                plo.append(ulo)
                phi.append(uhi)
            nlo, nhi = (plo[0], phi[0]) if len(plo) == 1 else _unique_w(np.concatenate(plo), np.concatenate(phi))
            total += nlo.shape[0]
            if total > max_nodes:
                raise TooDense(f"more than {max_nodes:,} reachable nodes")
            layers.append((nlo, nhi))
        self.J = J
        self.node_mask = None
        self.node_lo = np.ascontiguousarray(np.concatenate([L[0] for L in layers]))
        self.node_hi = np.ascontiguousarray(np.concatenate([L[1] for L in layers]))
        self.layer_ptr = np.zeros(J + 2, dtype=np.int64)
        for k, L in enumerate(layers):
            self.layer_ptr[k + 1] = self.layer_ptr[k] + L[0].shape[0]
        n = self.node_lo.shape[0]
        assert n < 2 ** 31, "node indices are int32"
        self.edge_ptr = np.zeros(n + 1, dtype=np.int64)
        zi, zb = np.zeros(1, np.int32), np.zeros(1, np.uint8)
        for k in range(1, J + 1):
            lo, hi = int(self.layer_ptr[k]), int(self.layer_ptr[k + 1])
            cnt = np.zeros(hi - lo, np.int64)
            _in_edges_w(self.node_lo, self.node_hi, int(self.layer_ptr[k - 1]), lo, lo, hi, mlo, mhi, moffs, J, True,
                        z, zi, zb, cnt)
            self.edge_ptr[lo + 1:hi + 1] = self.edge_ptr[lo] + np.cumsum(cnt)
        ne = int(self.edge_ptr[-1])
        if ne > max_edges:
            raise TooDense(f"{ne:,} edges (more than {max_edges:,})")
        self.edge_tail = np.empty(ne, dtype=np.int32)
        self.edge_budget = np.empty(ne, dtype=np.uint8)
        for k in range(1, J + 1):
            lo, hi = int(self.layer_ptr[k]), int(self.layer_ptr[k + 1])
            _in_edges_w(self.node_lo, self.node_hi, int(self.layer_ptr[k - 1]), lo, lo, hi, mlo, mhi, moffs, J, False,
                        self.edge_ptr, self.edge_tail, self.edge_budget, z)
        full_lo, full_hi = ((1 << J) - 1) & 0xFFFFFFFFFFFFFFFF, ((1 << J) - 1) >> 64
        last = layers[-1]
        assert last[0].shape[0] == 1 and int(last[0][0]) == full_lo and int(last[1][0]) == full_hi, \
            "the full set is not reachable"
        self.n_nodes, self.n_edges = n, ne
        self.n_minimal_masks = int(mlo.shape[0])
        self.widths = [int(L[0].shape[0]) for L in layers]

    def stats(self):
        return {"layout": "fly", "nodes": self.n_nodes, "nodes_of": 2 ** self.J, "edges": self.n_edges,
                "arcs": "found on the fly", "widest_layer": max(self.widths), "minimal_masks": self.n_minimal_masks,
                "mask_words": 2 if self.wide else 1}
