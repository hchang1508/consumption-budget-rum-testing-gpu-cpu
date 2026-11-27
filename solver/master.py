"""The restricted master QPs on (Q, h): minimize 1/2 x'Qx - h'x over the weights x of the current types.

    simplex   x >= 0, sum x = 1     a primal active set with a ratio test, on Cholesky updates; its multipliers
                                    from the type rows (gram_times), its forward solves kept up to date
    cone      x >= 0                Lawson-Hanson non-negative least squares on the Gram matrix

With Q = A'WA and h = A'W pihat (W the diagonal weights), 1/2 x'Qx - h'x = 1/2 |Ax - pihat|_W^2 - const.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

MASTERS = ("simplex", "cone")


def project_simplex(y):
    """Euclidean projection onto {x >= 0, sum x = 1} (sort-based)."""
    n = y.size
    u = np.sort(y)[::-1]
    css = np.cumsum(u) - 1.0
    cond = u - css / np.arange(1, n + 1) > 0
    if not cond.any():
        return np.ones(n) / n
    rho = int(np.where(cond)[0][-1] + 1)
    tau = css[rho - 1] / rho
    return np.maximum(y - tau, 0.0)


def solve_simplex(Q, h, A_init=None, max_outer=None, tol=1e-10, reg=1e-12):
    """The simplex master from scratch (SimplexMaster below: a primal active set with a ratio test), started
    from the columns A_init. Returns (x, support)."""
    return SimplexMaster(tol, reg, cap=max_outer).solve(Q, h, init=A_init)


def _solve_passive(Q, h, idx, reg):
    Qp = Q[np.ix_(idx, idx)] + reg * np.eye(len(idx))
    try:
        return cho_solve(cho_factor(Qp, lower=True, check_finite=False), h[idx], check_finite=False)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(Qp, h[idx], rcond=None)[0]


def solve_cone(Q, h, P_init=None, tol=1e-12, reg=1e-13, max_iter=None):
    """Lawson-Hanson NNLS on (Q, h): min 1/2 x'Qx - h'x, x >= 0. Returns (x, support)."""
    n = len(h)
    max_iter = max_iter or 3 * n + 100
    scale = max(1.0, float(np.abs(h).max())) if n else 1.0
    x = np.zeros(n)
    P = np.zeros(n, dtype=bool)
    if P_init is not None and len(P_init) > 0:
        idx = np.array(sorted(set(int(i) for i in P_init if 0 <= i < n)), dtype=np.int64)
        if len(idx):
            z = _solve_passive(Q, h, idx, reg)
            if np.all(z > 0):
                P[idx] = True
                x[idx] = z
    w = h - Q @ x
    banned = np.zeros(n, dtype=bool)
    for _ in range(max_iter):
        cand = (~P) & (~banned) & (w > tol * scale)
        if not cand.any():
            break
        j = int(np.argmax(np.where(cand, w, -np.inf)))
        P[j] = True
        entered = False
        while P.any():
            idx = np.nonzero(P)[0]
            z = np.zeros(n)
            z[idx] = _solve_passive(Q, h, idx, reg)
            if np.all(z[idx] > 0):
                x = z
                entered = True
                break
            neg = idx[z[idx] <= 0]
            alpha = float(np.min(x[neg] / (x[neg] - z[neg])))
            x = x + alpha * (z - x)
            P &= x > 1e-15
            x[~P] = 0.0
            if not P[j]:
                break
        if entered:
            banned[:] = False
        else:
            banned[j] = True                  # j could not enter (numerically dependent); try the others
        w = h - Q @ x
    x = np.maximum(x, 0.0)
    return x, [int(i) for i in range(n) if x[i] > 1e-12]


def solve_master(master, Q, h, init=None, tight=False):
    """tight=True: tolerances near machine precision, used when the loop would otherwise stall."""
    ts, rs = (1e-14, 1e-15) if tight else (1e-10, 1e-12)
    tc, rc = (1e-16, 1e-16) if tight else (1e-12, 1e-13)
    if master == "simplex":
        return solve_simplex(Q, h, init, tol=ts, reg=rs)
    if master == "cone":
        return solve_cone(Q, h, init, tol=tc, reg=rc)
    raise ValueError(f"master must be one of {MASTERS}; got {master!r}")


def feasible(master, x):
    """The nearest weights that satisfy the master's constraints exactly (rounding is cleaned up here)."""
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    if master == "simplex":
        return project_simplex(x)
    return x


def gram_times(Q, A, xa, idx, rows=None):
    """(Q x)[idx], for the weights x that are xa on the columns A and 0 elsewhere.

    rows=None: from the Gram matrix, Q[idx, A] @ xa, which reads a len(idx) x len(A) block of Q.
    rows=(types, w, I): from the type structure. types() returns the J patch rows of every column (one row of J
    indices per type), w the weights (the diagonal of Omega) and I the number of patches. With
    eta = sum over a in A of xa_a * (type a's rows), (Qx)_i = sum over type i's J rows of w * eta: a bincount of
    len(A) * J entries and a sum of J entries per output. The same numbers up to rounding (the profile measured
    15-50x less time on the master's largest step). w and I may be callables (read at each call): the column-
    generation loop numbers only the patches its columns use (0.1.6), so the bincount is that long, not I."""
    if rows is None:
        return Q[np.ix_(idx, A)] @ xa
    types, w, I = rows
    T = types()
    w = w() if callable(w) else w
    I = I() if callable(I) else I
    J = T.shape[1]
    weta = w * np.bincount(T[A].ravel(), weights=np.repeat(xa, J), minlength=I)
    return weta[T[idx]].sum(axis=1)


# ------------------------------------------------------------------------------------------------------------
# Persistent masters for the column-generation loop: the Cholesky factor of the working set is updated one
# column at a time (O(k^2) per add or remove, instead of O(k^3) per refactor) and kept from one iteration to the
# next, where the only change is one new column. Same equations as solve_simplex and solve_cone above.
#
# From PAR_MIN columns (0.1.6) the triangular solves run on all threads (_fwd_p, _fwd2_p, _bwd2_p) and below it as
# before (_fwd_s, _fwd2_s, _bwd2_s); a delete (_remove, _remove_y) walks the factor row by row. Each element is
# computed with the same operations in the same order as in the sequential kernels, so the factor's lower triangle
# and every solution are the same bits (tests/test_cpu.py test_factor_kernels).
from numba import get_num_threads, njit, prange, set_num_threads  # noqa: E402

from .defaults import AUTO, NUMBA_CACHE  # noqa: E402

PAR_MIN = 1024   # columns in the working set from which the triangular solves run in parallel
_G = 8           # rows interleaved (independent chains) in the parallel forward solves and in a delete
_BK = 256        # rows per block of the parallel solves


def _par(f, *args):
    """f(*args, threads) on AUTO["master_threads"] threads at most (the solves are bound by memory, and more
    threads only add synchronization); the thread count does not change the numbers."""
    n = get_num_threads()
    m = AUTO.get("master_threads")
    m = n if not m else max(1, min(n, int(m)))
    if m == n:
        return f(*args, m)
    set_num_threads(m)
    try:
        return f(*args, m)
    finally:
        set_num_threads(n)


@njit(cache=NUMBA_CACHE)
def _fwd_s(L, b, k):
    """Solve L y = b for the k x k lower-left block of the buffer (no copies)."""
    y = np.empty(k)
    for i in range(k):
        s = b[i]
        for j in range(i):
            s -= L[i, j] * y[j]
        y[i] = s / L[i, i]
    return y


@njit(parallel=True, cache=NUMBA_CACHE)
def _fwd_p(L, b, k, nth):
    """_fwd_s by blocks of _BK rows: a block's sums over the rows solved before it in parallel (groups of _G rows,
    interleaved), then its own triangle in order. Row i's sum is b_i - L_i0 y_0 - L_i1 y_1 - ... as in _fwd_s.
    nth: the threads (_par), unused here."""
    y = np.empty(k)
    s = np.empty(k)
    for i in range(k):
        s[i] = b[i]
    i0 = 0
    while i0 < k:
        i1 = min(i0 + _BK, k)
        if i0 > 0:
            for g in prange((i1 - i0 + _G - 1) // _G):
                r0 = i0 + g * _G
                nb = min(_G, i1 - r0)
                acc = np.empty(_G)
                for t in range(nb):
                    acc[t] = s[r0 + t]
                for j in range(i0):
                    yj = y[j]
                    for t in range(nb):
                        acc[t] -= L[r0 + t, j] * yj
                for t in range(nb):
                    s[r0 + t] = acc[t]
        for i in range(i0, i1):
            v = s[i]
            for j in range(i0, i):
                v -= L[i, j] * y[j]
            y[i] = v / L[i, i]
        i0 = i1
    return y


def _fwd(L, b, k):
    return _par(_fwd_p, L, b, k) if k >= PAR_MIN else _fwd_s(L, b, k)


@njit(cache=NUMBA_CACHE)
def _bwd(L, y, k):
    """Solve L' x = y."""
    x = y.copy()
    for i in range(k - 1, -1, -1):
        x[i] /= L[i, i]
        xi = x[i]
        for j in range(i):
            x[j] -= L[i, j] * xi
    return x


@njit(cache=NUMBA_CACHE)
def _fwd2_s(L, b1, b2, k):
    """Solve L y = b for two right-hand sides in one pass over the factor."""
    y1 = np.empty(k)
    y2 = np.empty(k)
    for i in range(k):
        s1 = b1[i]
        s2 = b2[i]
        for j in range(i):
            lij = L[i, j]
            s1 -= lij * y1[j]
            s2 -= lij * y2[j]
        y1[i] = s1 / L[i, i]
        y2[i] = s2 / L[i, i]
    return y1, y2


@njit(parallel=True, cache=NUMBA_CACHE)
def _fwd2_p(L, b1, b2, k, nth):
    """_fwd2_s in _fwd_p's blocks."""
    y1 = np.empty(k)
    y2 = np.empty(k)
    s1 = np.empty(k)
    s2 = np.empty(k)
    for i in range(k):
        s1[i] = b1[i]
        s2[i] = b2[i]
    i0 = 0
    while i0 < k:
        i1 = min(i0 + _BK, k)
        if i0 > 0:
            for g in prange((i1 - i0 + _G - 1) // _G):
                r0 = i0 + g * _G
                nb = min(_G, i1 - r0)
                a1 = np.empty(_G)
                a2 = np.empty(_G)
                for t in range(nb):
                    a1[t] = s1[r0 + t]
                    a2[t] = s2[r0 + t]
                for j in range(i0):
                    u1 = y1[j]
                    u2 = y2[j]
                    for t in range(nb):
                        lij = L[r0 + t, j]
                        a1[t] -= lij * u1
                        a2[t] -= lij * u2
                for t in range(nb):
                    s1[r0 + t] = a1[t]
                    s2[r0 + t] = a2[t]
        for i in range(i0, i1):
            v1 = s1[i]
            v2 = s2[i]
            for j in range(i0, i):
                lij = L[i, j]
                v1 -= lij * y1[j]
                v2 -= lij * y2[j]
            y1[i] = v1 / L[i, i]
            y2[i] = v2 / L[i, i]
        i0 = i1
    return y1, y2


def _fwd2(L, b1, b2, k):
    return _par(_fwd2_p, L, b1, b2, k) if k >= PAR_MIN else _fwd2_s(L, b1, b2, k)


@njit(cache=NUMBA_CACHE)
def _bwd2_s(L, y1, y2, k):
    """Solve L' x = y for two right-hand sides in one pass over the factor."""
    x1 = y1.copy()
    x2 = y2.copy()
    for i in range(k - 1, -1, -1):
        x1[i] /= L[i, i]
        x2[i] /= L[i, i]
        a = x1[i]
        b = x2[i]
        for j in range(i):
            lij = L[i, j]
            x1[j] -= lij * a
            x2[j] -= lij * b
    return x1, x2


@njit(parallel=True, cache=NUMBA_CACHE)
def _bwd2_p(L, y1, y2, k, nth):
    """_bwd2_s by blocks of _BK rows from the bottom: a block's own triangle in order, then its updates to every
    entry above the block in parallel over chunks of entries (nth chunks at most, nth the threads). Each entry takes
    its updates in _bwd2_s's order (rows descending)."""
    x1 = y1.copy()
    x2 = y2.copy()
    i1 = k
    while i1 > 0:
        i0 = i1 - _BK if i1 > _BK else 0
        for i in range(i1 - 1, i0 - 1, -1):
            x1[i] /= L[i, i]
            x2[i] /= L[i, i]
            a = x1[i]
            b = x2[i]
            for j in range(i0, i):
                lij = L[i, j]
                x1[j] -= lij * a
                x2[j] -= lij * b
        if i0 > 0:
            nch = min(nth, (i0 + 255) // 256)
            for c in prange(nch):
                c0 = (i0 * c) // nch
                c1 = (i0 * (c + 1)) // nch
                for i in range(i1 - 1, i0 - 1, -1):
                    a = x1[i]
                    b = x2[i]
                    for j in range(c0, c1):
                        lij = L[i, j]
                        x1[j] -= lij * a
                        x2[j] -= lij * b
        i1 = i0
    return x1, x2


def _bwd2(L, y1, y2, k):
    return _par(_bwd2_p, L, y1, y2, k) if k >= PAR_MIN else _bwd2_s(L, y1, y2, k)


@njit(cache=NUMBA_CACHE)
def _rot_rows(L, p, k, Y):
    """Delete row and column p of the factor, then restore triangularity with the Givens rotations r = p..k-2 on
    the column pairs (r, r+1), applied to the rows of Y too (forward solves L y = b kept up to date: after the row
    of p is deleted, L G = [L_new, 0], so y_new = (G'y)[:k-1]). Row by row, _G rows interleaved: row i (the old row
    i+1) takes rotations p..i in order, and rotation i is set by row i itself, which then holds rotations p..i-1;
    the same numbers as rotating column pair by column pair over all rows (0.1.5), which strode across the buffer.
    A row is copied up to its diagonal: nothing reads above it."""
    m = k - 1
    n = max(m, 1)
    cs = np.zeros(n)
    sn = np.zeros(n)
    ok = np.zeros(n, dtype=np.bool_)
    i0 = p
    while i0 < m:
        i1 = min(i0 + _G, m)
        for i in range(i0, i1):
            for j in range(i + 2):
                L[i, j] = L[i + 1, j]
        for r in range(p, i0):
            if ok[r]:
                c = cs[r]
                s = sn[r]
                for i in range(i0, i1):
                    x = L[i, r]
                    y = L[i, r + 1]
                    L[i, r] = c * x + s * y
                    L[i, r + 1] = -s * x + c * y
        for i in range(i0, i1):
            for r in range(i0, i):
                if ok[r]:
                    c = cs[r]
                    s = sn[r]
                    x = L[i, r]
                    y = L[i, r + 1]
                    L[i, r] = c * x + s * y
                    L[i, r + 1] = -s * x + c * y
            a = L[i, i]
            b = L[i, i + 1]
            rho = np.sqrt(a * a + b * b)
            if rho == 0.0:
                continue
            c = a / rho
            s = b / rho
            cs[i] = c
            sn[i] = s
            ok[i] = True
            L[i, i] = c * a + s * b
            L[i, i + 1] = -s * a + c * b
            for t in range(Y.shape[0]):
                x = Y[t, i]
                y = Y[t, i + 1]
                Y[t, i] = c * x + s * y
                Y[t, i + 1] = -s * x + c * y
        i0 = i1
    for j in range(k):
        L[m, j] = 0.0
    for i in range(k):
        L[i, m] = 0.0
    for t in range(Y.shape[0]):
        Y[t, m] = 0.0


_NOY = np.zeros((0, 1))


def _remove(L, p, k):
    """Delete row and column p of the factor, then restore triangularity with Givens rotations (_rot_rows)."""
    _rot_rows(L, p, k, _NOY)


def _remove_y(L, p, k, Y):
    """_remove, with the same Givens rotations applied to the rows of Y (_rot_rows)."""
    _rot_rows(L, p, k, Y)


class IncChol:
    """Cholesky factor of Q[idx][:, idx] + reg I under single-index additions and removals, O(k^2) each, kept
    in one buffer (numba triangular solves and Givens deletes, no copies of the factor)."""

    def __init__(self, reg):
        self.ia = np.zeros(64, dtype=np.int64)          # idx as an array (0.1.6: no list conversion per step)
        self.reg, self.idx, self.k = reg, [], 0
        self.L = np.zeros((64, 64))

    @property
    def idx(self):
        """The working set's column numbers in factor order (a list; ia holds the same as an array)."""
        return self._idx

    @idx.setter
    def idx(self, v):                                   # a caller may renumber the columns (scd_test's compact)
        v = [int(i) for i in v]
        if len(v) > self.ia.shape[0]:
            self.ia = np.zeros(2 * len(v), dtype=np.int64)
        self.ia[:len(v)] = v
        self._idx = v

    def working(self):
        """The working set in factor order, as a new array (idx's values)."""
        return self.ia[:self.k].copy()

    def add(self, Q, j):
        k = self.k
        if k + 1 > self.L.shape[0]:
            L2 = np.zeros((2 * self.L.shape[0],) * 2)
            L2[:k, :k] = self.L[:k, :k]
            self.L = L2
            ia2 = np.zeros(self.L.shape[0], dtype=np.int64)
            ia2[:k] = self.ia[:k]
            self.ia = ia2
        d2 = Q[j, j] + self.reg
        if k:
            # row j of the symmetric Q (one stretch of memory; column j strides across the buffer)
            l = _fwd(self.L, np.ascontiguousarray(Q[j, self.ia[:k]], dtype=np.float64), k)
            self.L[k, :k] = l
            d2 -= float(l @ l)
        self.L[k, k] = np.sqrt(max(d2, self.reg))
        self.idx.append(int(j))
        self.ia[k] = int(j)
        self.k += 1

    def _drop(self, p):
        k = self.k
        self.ia[p:k - 1] = self.ia[p + 1:k]
        del self.idx[p]
        self.k -= 1

    def remove(self, p):
        _remove(self.L, int(p), self.k)
        self._drop(p)

    def solve(self, b):
        k = self.k
        return _bwd(self.L, _fwd(self.L, np.ascontiguousarray(b, dtype=np.float64), k), k)

    def solve2(self, b1, b2):
        """Two solves with one pass over the factor for each triangle (the factor is read twice, not four times)."""
        k = self.k
        y1, y2 = _fwd2(self.L, np.ascontiguousarray(b1, dtype=np.float64),
                       np.ascontiguousarray(b2, dtype=np.float64), k)
        return _bwd2(self.L, y1, y2, k)


class IncCholRHS(IncChol):
    """IncChol that also keeps the forward solves L y = b of two right-hand sides up to date, b = (h, 1) on the
    working set: O(k) per add (the new entry, from the factor's new row) and per remove (the factor's rotations,
    applied to y). A solve then needs only the backward pass. hval(j) gives h of column j (h never changes for a
    column already in the loop). The vectors are recomputed from scratch every REFRESH changes, against drift."""

    REFRESH = 256

    def __init__(self, reg, hval):
        super().__init__(reg)
        self.hval, self.Y, self.changes = hval, np.zeros((2, 64)), 0

    def add(self, Q, j):
        k = self.k
        super().add(Q, j)
        if self.Y.shape[1] < self.k:
            Y2 = np.zeros((2, 2 * self.Y.shape[1]))
            Y2[:, :k] = self.Y[:, :k]
            self.Y = Y2
        l, d = self.L[k, :k], self.L[k, k]
        self.Y[0, k] = (self.hval(j) - float(l @ self.Y[0, :k])) / d
        self.Y[1, k] = (1.0 - float(l @ self.Y[1, :k])) / d
        self.changes += 1

    def remove(self, p):
        _remove_y(self.L, int(p), self.k, self.Y)
        self._drop(p)
        self.changes += 1

    def refresh(self, h):
        k = self.k
        A = self.working()
        self.Y[0, :k], self.Y[1, :k] = _fwd2(self.L, np.ascontiguousarray(h[A], dtype=np.float64), np.ones(k), k)
        self.changes = 0

    def solve_h1(self, h):
        """(Q_AA + reg)^-1 h_A and (Q_AA + reg)^-1 1, from the kept forward solves."""
        if self.changes >= self.REFRESH:
            self.refresh(h)
        k = self.k
        return _bwd2(self.L, self.Y[0, :k].copy(), self.Y[1, :k].copy(), k)


class SimplexMaster:
    """A primal active set over the simplex {x >= 0, sum x = 1} with a ratio test, warm-started from the last
    solution, with the working set's Cholesky factor kept across calls.

    At the top of every step x is optimal on its working set A (x_A > 0 solves the equality-constrained QP on A).
    The column with the most negative multiplier nu_i = (Qx)_i - h_i + mu enters. Then, until the equality-
    constrained solution z on A is > 0: x moves toward z until a weight reaches 0 (the ratio test), and that column
    leaves. The objective never goes up. A column that cannot enter is banned until another one does, as in
    Lawson-Hanson. (Version 0.1 copied d-rum's rule, which drops the most negative weight without a ratio test: on
    FES 1975-1999 it cycled until its step cap, about 10,000 steps, then failed.)

    rows=(types, w, I) gives the multipliers from the type structure (gram_times) instead of a block of Q; the
    column-generation loop passes it. Without it (a bare Q, h) the master reads Q. The factor (IncCholRHS) keeps
    the forward solves of h and 1 up to date as columns enter and leave, so a step costs one backward pass."""

    def __init__(self, tol=1e-10, reg=1e-12, cap=None, rows=None):
        self._h = np.zeros(0)
        self.tol, self.x, self.cap, self.rows = tol, np.zeros(0), cap, rows
        self.ch = IncCholRHS(reg, lambda j: float(self._h[j]))
        self.steps = 0

    def _eq(self, h):
        """The working set, the equality-constrained solution z on it, and the multiplier mu of sum x = 1. The
        factor keeps the forward solves of h and 1 up to date, so this is one backward pass (two right-hand
        sides)."""
        A = self.ch.working()
        zh, ze = self.ch.solve_h1(h)
        eQe = float(ze.sum())
        mu = (float(zh.sum()) - 1.0) / eQe if abs(eQe) > 1e-30 else 0.0
        return A, zh - mu * ze, mu

    def _nu(self, Q, h, A, xa, mu, idx):
        """The multipliers nu_i = (Qx)_i - h_i + mu of the columns idx outside the working set."""
        return gram_times(Q, A, xa, idx, self.rows) + mu - h[idx]

    def _cold(self, Q, h, x, init):
        """A first feasible point: the equality-constrained solution on init when it is > 0 (columns whose weight
        is not are dropped and the rest re-solved, a few times; the main loop lets any column back in), else the
        best single column."""
        ch = self.ch
        idx = sorted(set(int(i) for i in (init or []) if 0 <= int(i) < len(h)))
        if idx:
            for i in idx:
                ch.add(Q, i)
            for _try in range(8):
                A, z, _mu = self._eq(h)
                if np.all(z > 0):
                    x[A] = z
                    return
                for p in range(A.shape[0] - 1, -1, -1):
                    if z[p] <= 0:
                        ch.remove(p)
                if not ch.k:
                    break
            for p in range(ch.k - 1, -1, -1):
                ch.remove(p)
        j = int(np.argmin(0.5 * np.diag(Q) - h))
        ch.add(Q, j)
        x[j] = 1.0

    def _enter(self, Q, h, x, j):
        """Column j enters; then, until the equality-constrained solution z on the working set is > 0, x moves
        toward z until a weight reaches 0 (the ratio test) and that column leaves. Returns the steps taken and the
        final working set, its solution and multiplier (_eq), as the caller's loop continues from them."""
        ch = self.ch
        ch.add(Q, j)
        steps = 0
        while True:
            steps += 1
            A, z, mu = self._eq(h)
            if np.all(z > 0):
                x[A] = z
                return steps, A, z, mu
            xa = x[A]
            neg = z <= 0
            alpha = float(np.min(xa[neg] / (xa[neg] - z[neg])))
            x[A] = xa + alpha * (z - xa)
            for p in range(A.shape[0] - 1, -1, -1):
                if x[A[p]] <= 1e-15:
                    x[A[p]] = 0.0
                    ch.remove(p)

    def solve(self, Q, h, init=None, enter=None):
        """enter=j: only column j may enter (if its multiplier is negative), then the ratio steps; the other
        columns are not scanned (column_generation's enter_only mode). enter=None: the full active set."""
        K, ch = len(h), self.ch
        self._h = h
        x = np.zeros(K)
        if ch.k:
            x[:self.x.shape[0]] = self.x
            ch.refresh(h)                      # the kept forward solves start each call exact
        else:
            self._cold(Q, h, x, init)
        banned = np.zeros(K, dtype=bool)
        cap = self.cap or max(500, 10 * K + 100)
        steps = 0
        A, z, mu = self._eq(h)
        if enter is not None:
            j = int(enter)
            if j not in ch.idx and self._nu(Q, h, A, x[A], mu, np.array([j], dtype=np.int64))[0] < -self.tol:
                steps = self._enter(Q, h, x, j)[0]
            self.steps = steps
            self.x = x.copy()
            return x, np.nonzero(x > 1e-12)[0].tolist()
        while steps < cap:
            if K <= A.shape[0]:
                break
            mask = ~banned
            mask[A] = False
            inact = np.nonzero(mask)[0]
            if inact.shape[0] == 0:
                break
            nu = self._nu(Q, h, A, x[A], mu, inact)
            i = int(np.argmin(nu))
            if nu[i] >= -self.tol:
                break
            j = int(inact[i])
            n, A, z, mu = self._enter(Q, h, x, j)
            steps += n
            if j in ch.idx:
                banned[:] = False
            else:
                banned[j] = True
        self.steps = steps
        self.x = x.copy()
        return x, np.nonzero(x > 1e-12)[0].tolist()


class ConeMaster:
    """Lawson-Hanson NNLS with the passive set's factor kept across calls. rows: as for SimplexMaster (the gradient
    h - Qx from the type structure instead of a product with all of Q)."""

    def __init__(self, tol=1e-12, reg=1e-13, rows=None):
        self.tol, self.ch, self.x, self.rows = tol, IncChol(reg), np.zeros(0), rows

    def _grad(self, Q, h, x):
        """h - Qx over all K columns."""
        if self.rows is None:
            return h - Q @ x
        A = np.nonzero(x)[0]
        return h - gram_times(Q, A, x[A], np.arange(x.shape[0]), self.rows)

    def solve(self, Q, h, enter=None):
        """enter=j: only column j may enter (if its gradient is positive), then the inner loop; the other columns
        are not scanned (column_generation's enter_only mode). enter=None: Lawson-Hanson over every column."""
        K, ch = len(h), self.ch
        x = np.zeros(K)
        x[:self.x.shape[0]] = self.x
        scale = max(1.0, float(np.abs(h).max())) if K else 1.0
        banned = np.zeros(K, dtype=bool)
        if enter is not None:
            j = int(enter)
            nz = np.nonzero(x)[0]
            g = h[j] - gram_times(Q, nz, x[nz], np.array([j], dtype=np.int64), self.rows)[0]
            only = np.zeros(K, dtype=bool)
            only[j] = j not in ch.idx and g > self.tol * scale
            banned = ~only
            w = np.where(only, g, 0.0)
        else:
            w = self._grad(Q, h, x)
        for _ in range(3 * K + 100):
            P = np.zeros(K, dtype=bool)
            P[ch.idx] = True
            cand = (~P) & (~banned) & (w > self.tol * scale)
            if not cand.any():
                break
            j = int(np.argmax(np.where(cand, w, -np.inf)))
            ch.add(Q, j)
            entered = False
            while ch.k:
                A = np.array(ch.idx, dtype=np.int64)
                z = ch.solve(h[A])
                if np.all(z > 0):
                    x[:] = 0.0
                    x[A] = z
                    entered = True
                    break
                xa = x[A]
                neg = z <= 0
                alpha = float(np.min(xa[neg] / (xa[neg] - z[neg])))
                x[A] = xa + alpha * (z - xa)
                for p in sorted((p for p in range(A.shape[0]) if x[A[p]] <= 1e-15), reverse=True):
                    x[A[p]] = 0.0
                    ch.remove(p)
                if j not in ch.idx:
                    break
            if enter is not None:
                break
            if entered:
                banned[:] = False
            else:
                banned[j] = True
            w = self._grad(Q, h, x)
        x = np.maximum(x, 0.0)
        self.x = x.copy()
        return x, np.nonzero(x > 1e-12)[0].tolist()


class Master:
    """The persistent master of one column-generation run. rows=(types, w, I): see gram_times."""

    def __init__(self, master, rows=None):
        if master not in MASTERS:
            raise ValueError(f"master must be one of {MASTERS}; got {master!r}")
        self.master = master
        self.simplex = SimplexMaster(rows=rows) if master == "simplex" else None
        self.cone = ConeMaster(rows=rows) if master == "cone" else None

    def solve(self, Q, h, enter=None, init=None):
        """enter: see SimplexMaster.solve / ConeMaster.solve.
        init (simplex): the first working set of a cold start, e.g. the columns kept by a compaction."""
        if self.master == "simplex":
            return self.simplex.solve(Q, h, init=init, enter=enter)
        return self.cone.solve(Q, h, enter=enter)
