"""The input: prices, each budget's total expenditure, and one probability per patch, checked against the patches
the prices make. Budget j is the plane p_j'y = spending_j; the prices are divided by it, so that p_j'y = 1.

    inst = Instance(prices, pihat, spending=m)                      # pihat: {(budget, label): prob}, or a KS-order vector
    inst = Instance(prices, vector, spending=m, order="scd_cpp")    # another order for an unlabelled vector
    inst = Instance.from_csv("prices.csv", "pihat.csv")             # the prices file has a spending column
    inst = Instance.from_shares(prices, [W1, ..., WJ], spending=m)  # household budget shares -> frequencies

A label is a string of J characters, one per budget in row order: "1" where the patch lies below that budget
(affordable at its prices), "0" where it lies above, "-" at the patch's own budget. Patches are kept budget by
budget, each budget's in KS order (the label read left to right, 0 before 1). Every probability vector the class
returns is in that order (Instance.labels).

The below-sets are bit masks: one uint64 per patch up to 63 budgets (Instance.masks is 1-D), two from 64 to 127
budgets (Instance.masks is I x 2, budgets 0-63 in column 0 and 64-127 in column 1; Instance.wide is True; since
0.1.4). wide=True forces the two-word form below 64 budgets (the tests compare the two forms).
"""
import csv
import json

import numpy as np

from .patches import build_patches, ks_key, mask_int

ORDERS = ("ks", "scd_cpp", "mask", "y1")


class InputError(ValueError):
    """The input does not fit the prices (the message says what to fix)."""


def label_string(mask, j, J):
    return "".join("-" if l == j else ("1" if int(mask) >> l & 1 else "0") for l in range(J))


class Instance:
    def __init__(self, prices, pihat=None, *, spending, order="ks", budgets=None, goods=None,
                 renormalize=False, tol=1e-9, seed=0, wide=None):
        P = np.array(prices, dtype=np.float64)
        if P.ndim != 2 or P.shape[0] < 2 or P.shape[1] < 2:
            raise InputError(f"prices must be a J x K array with J >= 2 budgets and K >= 2 goods; got shape {P.shape}")
        if spending is None:
            raise InputError("spending is required: one total expenditure per budget (budget j is p_j'y = spending_j)")
        s = np.asarray(spending, dtype=np.float64).reshape(-1)
        if s.shape[0] != P.shape[0] or not np.all(np.isfinite(s)) or np.any(s <= 0):
            raise InputError(f"spending must be one positive number per budget ({P.shape[0]} budgets)")
        P = P / s[:, None]
        self.J, self.K = P.shape
        self.budgets = [str(b) for b in budgets] if budgets is not None else [str(j + 1) for j in range(self.J)]
        self.goods = list(goods) if goods is not None else [f"good {k + 1}" for k in range(self.K)]
        if len(self.budgets) != self.J or len(set(self.budgets)) != self.J:
            raise InputError("budgets must be J distinct names")
        for j in range(self.J):
            for k in range(self.K):
                if not np.isfinite(P[j, k]) or P[j, k] <= 0:
                    raise InputError(f"budget {self.budgets[j]}: price of {self.goods[k]} is {P[j, k]}; every price "
                                     f"must be positive (a zero price makes the budget unbounded)")
        for a in range(self.J):
            for b in range(a + 1, self.J):
                if np.max(np.abs(P[a] - P[b]) / np.maximum(np.abs(P[a]), np.abs(P[b]))) <= 1e-12:
                    raise InputError(f"budgets {self.budgets[a]} and {self.budgets[b]} have the same normalized "
                                     f"prices, so their patches have no label relative to each other; merge them or "
                                     f"drop one")
        if self.J > 127:
            raise InputError(f"at most 127 budgets (the masks are at most two 64-bit words); got {self.J}")
        self.wide = self.J >= 64 if wide is None else bool(wide)
        if self.J >= 64 and not self.wide:
            raise InputError(f"{self.J} budgets need two-word masks; leave wide=None")
        self.P = P
        self.tol = tol
        masks, wit, info = build_patches(P, seed, self.wide)
        self.patch_masks = masks                    # per budget, KS order (uint64; N_j x 2 when wide)
        self.witness = wit                          # per budget, one bundle strictly inside each patch
        self.patch_info = info
        self.I_j = [int(m.shape[0]) for m in masks]
        self.offs = np.concatenate([[0], np.cumsum(self.I_j)]).astype(np.int64)
        self.I = int(self.offs[-1])
        self.masks = np.ascontiguousarray(np.concatenate(masks).astype(np.uint64))
        self.budget_of = np.repeat(np.arange(self.J), self.I_j)
        self.labels = [(self.budgets[j], label_string(mask_int(m), j, self.J)) for j in range(self.J)
                       for m in masks[j]]
        self._index = {(j, label_string(mask_int(m), j, self.J)): self.offs[j] + i
                       for j in range(self.J) for i, m in enumerate(masks[j])}
        self.report = []
        self.pihat = None if pihat is None else self.read_pihat(pihat, order=order, renormalize=renormalize)

    # ------------------------------------------------------------------ pihat
    def _budget_index(self, b):
        if isinstance(b, (int, np.integer)) and not isinstance(b, bool):
            if 1 <= int(b) <= self.J:
                if str(b) in self.budgets and self.budgets.index(str(b)) != int(b) - 1:
                    raise InputError(f"budget {b} is ambiguous: a name and a different position")
                return int(b) - 1
            raise InputError(f"budget {b}: positions run from 1 to {self.J}")
        if str(b) in self.budgets:
            return self.budgets.index(str(b))
        raise InputError(f"unknown budget {b!r}; budgets are {', '.join(self.budgets)}")

    def order_permutation(self, order):
        """perm[i] = the KS-order index of the i-th patch in the given order."""
        if order not in ORDERS:
            raise InputError(f"order must be one of {ORDERS}; got {order!r}")
        perm = []
        for j in range(self.J):
            m = [mask_int(x) for x in self.patch_masks[j]]
            idx = list(range(len(m)))
            if order == "ks":
                pass
            elif order == "scd_cpp":
                idx.sort(key=lambda i: -m[i])
            elif order == "mask":
                idx.sort(key=lambda i: m[i])
            else:
                if self.K != 2:
                    raise InputError('order="y1" exists only for two goods')
                idx.sort(key=lambda i: self.witness[j][i][0])
            perm.extend(int(self.offs[j]) + i for i in idx)
        return np.array(perm, dtype=np.int64)

    def read_pihat(self, pihat, order="ks", renormalize=False):
        """pihat as {(budget, label): prob}, as rows (budget, label, prob), or as a vector (in `order`)."""
        out = np.zeros(self.I)
        seen = np.zeros(self.I, dtype=bool)
        if isinstance(pihat, dict) or (isinstance(pihat, (list, tuple)) and pihat and
                                        isinstance(pihat[0], (list, tuple)) and len(pihat[0]) == 3):
            items = list(pihat.items()) if isinstance(pihat, dict) else [((b, l), p) for b, l, p in pihat]
            for row, ((b, l), p) in enumerate(items, start=1):
                j = self._budget_index(b)
                l = str(l)
                if len(l) != self.J or l[j] != "-" or any(c not in "01" for i, c in enumerate(l) if i != j):
                    raise InputError(f"row {row}: label {l} must have {self.J} characters, '-' at position {j + 1} "
                                     f"(budget {self.budgets[j]}) and 0 or 1 elsewhere")
                if (j, l) not in self._index:
                    below = [self.budgets[i] for i, c in enumerate(l) if c == "1"]
                    have = ", ".join(lab for bb, lab in self.labels if bb == self.budgets[j])
                    raise InputError(f"budget {self.budgets[j]}: no patch has label {l} at these prices (below "
                                     f"{', '.join(below) if below else 'no other budget'}); its patches are {have}")
                i = self._index[(j, l)]
                if seen[i]:
                    raise InputError(f"budget {self.budgets[j]}: label {l} appears twice")
                seen[i] = True
                out[i] = float(p)
            missing = [f"{self.labels[i][0]}:{self.labels[i][1]}" for i in np.nonzero(~seen)[0]]
            if missing:
                self.report.append(("warning", f"{len(missing)} patches are not in the input and get probability "
                                               f"0: {', '.join(missing[:12])}{' …' if len(missing) > 12 else ''}"))
        else:
            v = np.asarray(pihat, dtype=np.float64).reshape(-1)
            if v.shape[0] != self.I:
                raise InputError(f"pihat has {v.shape[0]} entries; the prices give {self.I} patches "
                                 f"({', '.join(map(str, self.I_j))})")
            out[self.order_permutation(order)] = v
        if not np.all(np.isfinite(out)) or out.min() < -self.tol:
            raise InputError("probabilities must be finite and non-negative")
        out = np.maximum(out, 0.0)
        for j in range(self.J):
            s = out[self.offs[j]:self.offs[j + 1]].sum()
            if abs(s - 1) > self.tol:
                if renormalize and s > 0:
                    out[self.offs[j]:self.offs[j + 1]] /= s
                    self.report.append(("warning", f"budget {self.budgets[j]}: probabilities summed to {s:.9g}; "
                                                   f"rescaled to 1"))
                else:
                    raise InputError(f"budget {self.budgets[j]}: probabilities sum to {s:.9g}; they must sum to 1 "
                                     f"within {self.tol:g} (pass renormalize=True to rescale)")
        return out

    # ------------------------------------------------------------------ readers
    @classmethod
    def from_csv(cls, prices_csv, pihat_csv=None, **kw):
        with open(prices_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        head, body = [h.strip() for h in rows[0]], [r for r in rows[1:] if any(c.strip() for c in r)]
        if "spending" not in head:
            raise InputError(f"{prices_csv}: needs a spending column (each budget's total expenditure)")
        spend = head.index("spending")
        gcols = [i for i in range(1, len(head)) if i != spend]
        budgets = [r[0].strip() for r in body]
        P = [[float(r[i]) for i in gcols] for r in body]
        s = [float(r[spend]) for r in body]
        pihat = None
        if pihat_csv is not None:
            with open(pihat_csv, newline="", encoding="utf-8") as f:
                pr = list(csv.reader(f))
            ph = [h.strip() for h in pr[0]]
            ib, il, ip = ph.index("budget"), ph.index("label"), ph.index("pi")
            pihat = [(r[ib].strip(), r[il].strip(), float(r[ip])) for r in pr[1:] if any(c.strip() for c in r)]
        return cls(P, pihat, budgets=budgets, goods=[head[i] for i in gcols], spending=s, **kw)

    @classmethod
    def from_json(cls, path_or_dict, **kw):
        d = path_or_dict if isinstance(path_or_dict, dict) else json.load(open(path_or_dict, encoding="utf-8"))
        pihat = None
        if "pihat" in d:
            ph = d["pihat"]
            pihat = ({(b, l): p for b, labs in ph.items() for l, p in labs.items()} if isinstance(ph, dict) else ph)
        if "spending" not in d:
            raise InputError("the JSON input needs spending (each budget's total expenditure)")
        return cls(d["prices"], pihat, budgets=d.get("budgets"), goods=d.get("goods"), spending=d["spending"],
                   **kw)

    @classmethod
    def from_shares(cls, prices, shares, *, spending, tol_plane=1e-9, **kw):
        """Frequencies from household budget shares (one N_j x K array per budget, as in the SCD q-files). The
        bundle on the normalized budget is w / p_j; a bundle within tol_plane of another budget's plane counts as
        below it (SCD's rule p'y <= 1) and is reported."""
        inst = cls(prices, None, spending=spending, **kw)
        counts = np.zeros(inst.I)
        near = 0
        for j, W in enumerate(shares):
            W = np.asarray(W, dtype=np.float64)
            if W.ndim != 2 or W.shape[1] != inst.K or W.min() < 0:
                raise InputError(f"budget {inst.budgets[j]}: shares must be an N x {inst.K} non-negative array")
            Y = W / inst.P[j][None, :]
            C = Y @ inst.P.T - 1.0
            near += int(np.sum(np.abs(np.delete(C, j, axis=1)) <= tol_plane))
            for c in C:
                m = sum(1 << l for l in range(inst.J) if l != j and c[l] <= 0)
                key = (j, label_string(m, j, inst.J))
                if key not in inst._index:
                    raise InputError(f"budget {inst.budgets[j]}: a household's bundle has label {key[1]}, which is not "
                                     f"a patch of this budget (it lies on a boundary between patches)")
                counts[inst._index[key]] += 1
            n = counts[inst.offs[j]:inst.offs[j + 1]].sum()
            counts[inst.offs[j]:inst.offs[j + 1]] /= n
        if near:
            inst.report.append(("warning", f"{near} household bundles lie within {tol_plane:g} of another budget's "
                                           f"plane; counted as below it"))
        inst.pihat = counts
        return inst

    def summary(self):
        lines = [f"{self.J} budgets, {self.K} goods, {self.I} patches ({', '.join(map(str, self.I_j))})"]
        lines += [f"{k}: {m}" for k, m in self.report]
        return "\n".join(lines)
