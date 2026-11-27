"""Pricing for flow_cg: the best rational type for weights u is the longest path through the multi-arc graph,

    V(empty) = 0,   V(T) = max over j in T of  V(T - j) + max{ u[q] : q a patch of j with mask_q inside T - j },

one sweep layer by layer (layer k = k budgets placed). This is d-rum's Bellman-Ford sweep (flow_cg/bf_pricing.py)
with the sum over menus replaced by a max over one budget's patches. Every pricer returns (V of the full set,
the type's patch rows, one per budget, ascending).

    SparseCPU, SparseGPU   the reachable nodes only, with stored incoming arcs (graph.SparseGraph)
    DenseCPU, DenseGPU     all 2^J subsets, arcs found on the fly from the masks (J <= 30); unreachable nodes
                           keep the sentinel NEG
    FlyCPU, FlyGPU         the reachable nodes and their stored incoming edges (graph.FlyGraph), arcs found on the
                           fly from the masks (since 0.1.3). Once per call each budget's patches are sorted by u
                           (descending, ties by row), so an edge's first admissible patch is its best and the scan
                           of that edge stops there

Ties go to the first maximum (budgets in increasing order, patches in KS order) in all six, so they return the
same type. Values are float64 throughout.
"""
import math

import numpy as np
from numba import njit, prange

from ..defaults import NUMBA_CACHE

NEG = -1e300


@njit(cache=NUMBA_CACHE)
def _sweep_sparse(u, edge_ptr, edge_tail, arc_ptr, arc_row, n_nodes, V, pe, pa):
    V[0] = 0.0
    for t in range(1, n_nodes):
        best = NEG
        be = -1
        ba = -1
        for e in range(edge_ptr[t], edge_ptr[t + 1]):
            wb = NEG
            ab = -1
            for a in range(arc_ptr[e], arc_ptr[e + 1]):
                w = u[arc_row[a]]
                if w > wb:
                    wb = w
                    ab = a
            c = V[edge_tail[e]] + wb
            if c > best:
                best = c
                be = e
                ba = ab
        V[t] = best
        pe[t] = be
        pa[t] = ba


def _back_sparse(g, pe, pa):
    rows = []
    t = g.n_nodes - 1
    while t != 0:
        rows.append(int(g.arc_row[pa[t]]))
        t = int(g.edge_tail[pe[t]])
    return np.array(sorted(rows), dtype=np.int64)


class SparseCPU:
    name = "sparse, CPU"

    def __init__(self, g):
        self.g = g
        self.V = np.zeros(g.n_nodes)
        self.pe = np.zeros(g.n_nodes, np.int64)
        self.pa = np.zeros(g.n_nodes, np.int64)

    def price(self, u):
        g = self.g
        _sweep_sparse(np.ascontiguousarray(u, np.float64), g.edge_ptr, g.edge_tail, g.arc_ptr, g.arc_row,
                      g.n_nodes, self.V, self.pe, self.pa)
        return float(self.V[-1]), _back_sparse(g, self.pe, self.pa)


@njit(cache=NUMBA_CACHE)
def _sweep_dense(u, masks, offs, J, V, pred):
    n = 1 << J
    V[0] = 0.0
    for T in range(1, n):
        best = NEG
        bj = 255
        for j in range(J):
            if not (T >> j) & 1:
                continue
            U = T ^ (1 << j)
            vu = V[U]
            if vu <= NEG * 0.5:
                continue
            w = NEG
            Uu = np.uint64(U)
            for q in range(offs[j], offs[j + 1]):
                if masks[q] & ~Uu == 0:
                    if u[q] > w:
                        w = u[q]
            if w > NEG * 0.5 and vu + w > best:
                best = vu + w
                bj = j
        V[T] = best
        pred[T] = bj


def _best_patch(masks, offs, u, j, U):
    best, row = NEG, -1
    for q in range(int(offs[j]), int(offs[j + 1])):
        if int(masks[q]) & ~U == 0 and u[q] > best:
            best, row = u[q], q
    return row


def _back_dense(J, pred, masks, offs, u):
    rows = []
    T = (1 << J) - 1
    while T:
        j = int(pred(T)) if callable(pred) else int(pred[T])
        U = T ^ (1 << j)
        rows.append(_best_patch(masks, offs, u, j, U))
        T = U
    return np.array(sorted(rows), dtype=np.int64)


@njit(parallel=True, cache=NUMBA_CACHE)
def _sweep_fly(su, smask, offs, node_mask, layer_ptr, edge_ptr, edge_tail, edge_budget, J, V, pe, pq):
    """The sparse sweep over stored edges, each edge's best arc found by scanning its budget's patches in the order
    of su (u sorted descending within each budget): the first admissible patch is the best. One thread per node."""
    V[0] = 0.0
    for k in range(1, J + 1):
        lo, hi = layer_ptr[k], layer_ptr[k + 1]
        for t in prange(lo, hi):
            best = NEG
            be = -1
            bq = -1
            for e in range(edge_ptr[t], edge_ptr[t + 1]):
                tail = edge_tail[e]
                j = edge_budget[e]
                nU = ~node_mask[tail]
                for q in range(offs[j], offs[j + 1]):
                    if smask[q] & nU == 0:
                        c = V[tail] + su[q]
                        if c > best:
                            best = c
                            be = e
                            bq = q
                        break
            V[t] = best
            pe[t] = be
            pq[t] = bq


@njit(parallel=True, cache=NUMBA_CACHE)
def _sweep_fly_w(su, slo, shi, offs, node_lo, node_hi, layer_ptr, edge_ptr, edge_tail, edge_budget, J, V, pe, pq):
    """_sweep_fly with two-word node and patch masks (from 64 budgets)."""
    V[0] = 0.0
    for k in range(1, J + 1):
        lo, hi = layer_ptr[k], layer_ptr[k + 1]
        for t in prange(lo, hi):
            best = NEG
            be = -1
            bq = -1
            for e in range(edge_ptr[t], edge_ptr[t + 1]):
                tail = edge_tail[e]
                j = edge_budget[e]
                nlo = ~node_lo[tail]
                nhi = ~node_hi[tail]
                for q in range(offs[j], offs[j + 1]):
                    if slo[q] & nlo == 0 and shi[q] & nhi == 0:
                        c = V[tail] + su[q]
                        if c > best:
                            best = c
                            be = e
                            bq = q
                        break
            V[t] = best
            pe[t] = be
            pq[t] = bq


class _FlySort:
    """Per call: the patches' order by budget, then u descending, then row (stable), as host or device arrays."""

    def _key(self, offs):
        self.bud = np.repeat(np.arange(len(offs) - 1), np.diff(offs))
        self.rowidx = np.arange(int(offs[-1]))


class FlyCPU(_FlySort):
    name = "fly, CPU"

    def __init__(self, g, masks, offs):
        self.g = g
        self.masks, self.offs = np.ascontiguousarray(masks, np.uint64), np.ascontiguousarray(offs, np.int64)
        self.wide = self.masks.ndim == 2
        if self.wide:
            self.mlo, self.mhi = np.ascontiguousarray(self.masks[:, 0]), np.ascontiguousarray(self.masks[:, 1])
        self._key(self.offs)
        self.V = np.zeros(g.n_nodes)
        self.pe = np.zeros(g.n_nodes, np.int64)
        self.pq = np.zeros(g.n_nodes, np.int64)

    def price(self, u):
        g = self.g
        u = np.ascontiguousarray(u, np.float64)
        perm = np.lexsort((self.rowidx, -u, self.bud))
        if self.wide:
            _sweep_fly_w(np.ascontiguousarray(u[perm]), np.ascontiguousarray(self.mlo[perm]),
                         np.ascontiguousarray(self.mhi[perm]), self.offs, g.node_lo, g.node_hi, g.layer_ptr, g.edge_ptr,
                         g.edge_tail, g.edge_budget, g.J, self.V, self.pe, self.pq)
        else:
            _sweep_fly(np.ascontiguousarray(u[perm]), np.ascontiguousarray(self.masks[perm]), self.offs, g.node_mask,
                       g.layer_ptr, g.edge_ptr, g.edge_tail, g.edge_budget, g.J, self.V, self.pe, self.pq)
        rows = []
        t = g.n_nodes - 1
        while t != 0:
            rows.append(int(perm[self.pq[t]]))
            t = int(g.edge_tail[self.pe[t]])
        return float(self.V[-1]), np.array(sorted(rows), dtype=np.int64)


class DenseCPU:
    name = "dense, CPU"

    def __init__(self, masks, offs, J):
        if J > 30:
            raise ValueError("the dense layout holds at most J = 30 budgets")
        self.masks, self.offs, self.J = np.asarray(masks, np.uint64), np.asarray(offs, np.int64), J
        self.V = np.zeros(1 << J)
        self.pred = np.zeros(1 << J, np.uint8)

    def price(self, u):
        u = np.ascontiguousarray(u, np.float64)
        _sweep_dense(u, self.masks, self.offs, self.J, self.V, self.pred)
        return float(self.V[-1]), _back_dense(self.J, self.pred, self.masks, self.offs, u)


# ---------------------------------------------------------------------------------------------------- GPU
_SPARSE_SRC = r'''
extern "C" __global__ void sweep_layer(double* V, long long* pe, long long* pa, const double* __restrict__ u,
        const long long* __restrict__ edge_ptr, const long long* __restrict__ edge_tail,
        const long long* __restrict__ arc_ptr, const long long* __restrict__ arc_row,
        const long long lo, const long long hi)
{
    long long t = lo + (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= hi) return;
    double best = -1e300;
    long long be = -1, ba = -1;
    for (long long e = edge_ptr[t]; e < edge_ptr[t + 1]; ++e) {
        double wb = -1e300;
        long long ab = -1;
        for (long long a = arc_ptr[e]; a < arc_ptr[e + 1]; ++a) {
            double w = u[arc_row[a]];
            if (w > wb) { wb = w; ab = a; }
        }
        double c = V[edge_tail[e]] + wb;
        if (c > best) { best = c; be = e; ba = ab; }
    }
    V[t] = best; pe[t] = be; pa[t] = ba;
}
'''

_DENSE_SRC = r'''
extern "C" __global__ void dense_layer(double* V, unsigned char* pred, const unsigned long long* __restrict__ masks,
        const double* __restrict__ u, const long long* __restrict__ offs, const unsigned int* __restrict__ states,
        const long long count)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    unsigned int T = states[idx];
    double best = -1e300;
    int bj = 255;
    unsigned int S = T;
    while (S) {
        unsigned int bit = S & (~S + 1u);
        int j = __ffs(bit) - 1;
        unsigned int U = T ^ bit;
        double vu = V[U];
        if (vu > -0.5e300) {
            double w = -1e300;
            unsigned long long nU = ~((unsigned long long)U);
            for (long long q = offs[j]; q < offs[j + 1]; ++q) {
                if ((masks[q] & nU) == 0ULL) { double x = u[q]; if (x > w) w = x; }
            }
            if (w > -0.5e300 && vu + w > best) { best = vu + w; bj = j; }
        }
        S ^= bit;
    }
    V[T] = best;
    pred[T] = (unsigned char)bj;
}

extern "C" __global__ void unrank_layer(unsigned int* __restrict__ out, const unsigned long long* __restrict__ binom,
        const int n, const int k, const unsigned long long count)
{
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= count) return;
    unsigned long long rr = r;
    unsigned int mask = 0u;
    int b = n - 1;
    for (int t = k; t >= 1; --t) {
        while (binom[b * (n + 1) + t] > rr) --b;
        mask |= (1u << b);
        rr -= binom[b * (n + 1) + t];
        --b;
    }
    out[r] = mask;
}
'''


_FLY_SRC = r'''
extern "C" __global__ void fly_layer(double* V, long long* pe, int* pq,
        const unsigned long long* __restrict__ node_mask, const long long* __restrict__ edge_ptr,
        const int* __restrict__ edge_tail, const unsigned char* __restrict__ edge_budget,
        const unsigned long long* __restrict__ smask, const double* __restrict__ su,
        const long long* __restrict__ offs, const long long lo, const long long hi)
{
    long long t = lo + (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= hi) return;
    double best = -1e300;
    long long be = -1;
    int bq = -1;
    for (long long e = edge_ptr[t]; e < edge_ptr[t + 1]; ++e) {
        const int tail = edge_tail[e];
        const int j = edge_budget[e];
        const unsigned long long nU = ~node_mask[tail];
        for (long long q = offs[j]; q < offs[j + 1]; ++q) {
            if ((smask[q] & nU) == 0ULL) {
                const double c = V[tail] + su[q];
                if (c > best) { best = c; be = e; bq = (int)q; }
                break;
            }
        }
    }
    V[t] = best; pe[t] = be; pq[t] = bq;
}

extern "C" __global__ void fly_layer_w(double* V, long long* pe, int* pq,
        const unsigned long long* __restrict__ node_lo, const unsigned long long* __restrict__ node_hi,
        const long long* __restrict__ edge_ptr, const int* __restrict__ edge_tail,
        const unsigned char* __restrict__ edge_budget, const unsigned long long* __restrict__ slo,
        const unsigned long long* __restrict__ shi, const double* __restrict__ su,
        const long long* __restrict__ offs, const long long lo, const long long hi)
{
    long long t = lo + (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= hi) return;
    double best = -1e300;
    long long be = -1;
    int bq = -1;
    for (long long e = edge_ptr[t]; e < edge_ptr[t + 1]; ++e) {
        const int tail = edge_tail[e];
        const int j = edge_budget[e];
        const unsigned long long nlo = ~node_lo[tail], nhi = ~node_hi[tail];
        for (long long q = offs[j]; q < offs[j + 1]; ++q) {
            if ((slo[q] & nlo) == 0ULL && (shi[q] & nhi) == 0ULL) {
                const double c = V[tail] + su[q];
                if (c > best) { best = c; be = e; bq = (int)q; }
                break;
            }
        }
    }
    V[t] = best; pe[t] = be; pq[t] = bq;
}

extern "C" __global__ void fly_back(const long long* __restrict__ pe, const int* __restrict__ pq,
        const int* __restrict__ edge_tail, const long long* __restrict__ perm, const long long sink,
        long long* __restrict__ rows, const int J)
{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    long long t = sink;
    int k = 0;
    while (t != 0 && k < J) { rows[k++] = perm[pq[t]]; t = edge_tail[pe[t]]; }
}
'''


def _cupy():
    import cupy as cp
    return cp


class SparseGPU:
    name = "sparse, GPU"

    def __init__(self, g):
        cp = _cupy()
        self.cp, self.g = cp, g
        self.kern = cp.RawKernel(_SPARSE_SRC, "sweep_layer")
        self.d = {k: cp.asarray(getattr(g, k)) for k in ("edge_ptr", "edge_tail", "arc_ptr", "arc_row")}
        self.V = cp.zeros(g.n_nodes, dtype=cp.float64)
        self.pe = cp.zeros(g.n_nodes, dtype=cp.int64)
        self.pa = cp.zeros(g.n_nodes, dtype=cp.int64)
        self.bytes = sum(int(a.nbytes) for a in self.d.values()) + 24 * g.n_nodes

    def price(self, u):
        cp, g = self.cp, self.g
        du = cp.asarray(np.ascontiguousarray(u, np.float64))
        self.V[0] = 0.0
        threads = 256
        for k in range(1, g.J + 1):
            lo, hi = int(g.layer_ptr[k]), int(g.layer_ptr[k + 1])
            if hi <= lo:
                continue
            grid = (hi - lo + threads - 1) // threads
            self.kern((grid,), (threads,), (self.V, self.pe, self.pa, du, self.d["edge_ptr"], self.d["edge_tail"],
                                            self.d["arc_ptr"], self.d["arc_row"], np.int64(lo), np.int64(hi)))
        v = float(self.V[-1].get())
        return v, _back_sparse(g, cp.asnumpy(self.pe), cp.asnumpy(self.pa))


class FlyGPU(_FlySort):
    name = "fly, GPU"

    def __init__(self, g, masks, offs):
        cp = _cupy()
        self.cp, self.g = cp, g
        mod = cp.RawModule(code=_FLY_SRC)
        masks = np.ascontiguousarray(masks, np.uint64)
        self.wide = masks.ndim == 2
        self.kern = mod.get_function("fly_layer_w" if self.wide else "fly_layer")
        self.back = mod.get_function("fly_back")
        offs = np.ascontiguousarray(offs, np.int64)
        self._key(offs)
        nodes = ("node_lo", "node_hi") if self.wide else ("node_mask",)
        self.d = {k: cp.asarray(getattr(g, k)) for k in nodes + ("edge_ptr", "edge_tail", "edge_budget")}
        if self.wide:
            self.mlo = cp.asarray(np.ascontiguousarray(masks[:, 0]))
            self.mhi = cp.asarray(np.ascontiguousarray(masks[:, 1]))
            self.masks = None
        else:
            self.masks = cp.asarray(masks)
        self.offs = cp.asarray(offs)
        self.bud_d = cp.asarray(self.bud.astype(np.float64))
        self.row_d = cp.asarray(self.rowidx.astype(np.float64))
        self.V = cp.zeros(g.n_nodes, dtype=cp.float64)
        self.pe = cp.zeros(g.n_nodes, dtype=cp.int64)
        self.pq = cp.zeros(g.n_nodes, dtype=cp.int32)
        self.rows = cp.zeros(g.J, dtype=cp.int64)
        self.bytes = (sum(int(a.nbytes) for a in self.d.values()) + 20 * g.n_nodes +
                      (int(self.mlo.nbytes) + int(self.mhi.nbytes) if self.wide else int(self.masks.nbytes)))

    def price(self, u):
        cp, g, d = self.cp, self.g, self.d
        du = cp.asarray(np.ascontiguousarray(u, np.float64))
        perm = cp.lexsort(cp.stack([self.row_d, -du, self.bud_d]))      # budget, then u descending, then row
        su = du[perm]
        if self.wide:
            head = (self.V, self.pe, self.pq, d["node_lo"], d["node_hi"], d["edge_ptr"], d["edge_tail"],
                    d["edge_budget"], self.mlo[perm], self.mhi[perm], su, self.offs)
        else:
            head = (self.V, self.pe, self.pq, d["node_mask"], d["edge_ptr"], d["edge_tail"], d["edge_budget"],
                    self.masks[perm], su, self.offs)
        self.V[0] = 0.0
        threads = 128
        for k in range(1, g.J + 1):
            lo, hi = int(g.layer_ptr[k]), int(g.layer_ptr[k + 1])
            grid = (hi - lo + threads - 1) // threads
            self.kern((grid,), (threads,), head + (np.int64(lo), np.int64(hi)))
        self.back((1,), (1,), (self.pe, self.pq, d["edge_tail"], perm, np.int64(g.n_nodes - 1), self.rows,
                                np.int32(g.J)))
        v = float(self.V[g.n_nodes - 1].get())
        return v, np.sort(cp.asnumpy(self.rows))


def _binom_table(n):
    tab = np.zeros((n + 1) * (n + 1), dtype=np.uint64)
    for b in range(n + 1):
        for t in range(b + 1):
            tab[b * (n + 1) + t] = math.comb(b, t)
    return tab


class DenseGPU:
    name = "dense, GPU"

    def __init__(self, masks, offs, J):
        if J > 30:
            raise ValueError("the dense layout holds at most J = 30 budgets")
        cp = _cupy()
        self.cp, self.J = cp, J
        mod = cp.RawModule(code=_DENSE_SRC)
        self.kern, self.unrank = mod.get_function("dense_layer"), mod.get_function("unrank_layer")
        self.masks_h, self.offs_h = np.asarray(masks, np.uint64), np.asarray(offs, np.int64)
        self.masks, self.offs = cp.asarray(self.masks_h), cp.asarray(self.offs_h)
        self.binom = cp.asarray(_binom_table(J))
        self.V = cp.zeros(1 << J, dtype=cp.float64)
        self.pred = cp.zeros(1 << J, dtype=cp.uint8)
        self.buf = cp.empty(math.comb(J, J // 2), dtype=cp.uint32)
        self.bytes = 9 * (1 << J) + 4 * math.comb(J, J // 2)

    def price(self, u):
        cp, J = self.cp, self.J
        uh = np.ascontiguousarray(u, np.float64)
        du = cp.asarray(uh)
        self.V[0] = 0.0
        threads = 256
        for k in range(1, J + 1):
            count = math.comb(J, k)
            view = self.buf[:count]
            grid = (count + threads - 1) // threads
            self.unrank((grid,), (threads,), (view, self.binom, np.int32(J), np.int32(k), np.uint64(count)))
            self.kern((grid,), (threads,), (self.V, self.pred, self.masks, du, self.offs, view, np.int64(count)))
        v = float(self.V[-1].get())
        pred = self.pred
        return v, _back_dense(J, lambda T: int(pred[T].get()), self.masks_h, self.offs_h, uh)
