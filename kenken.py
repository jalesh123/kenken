"""Dynamic KenKen puzzle generation driven by a DRBG.

A random Latin square of order n is built row by row: each new row is a random
perfect matching between columns and the symbols still unused in that column
(always completable by Hall's theorem).  The grid is then partitioned into random
connected cages of size 1-4, each assigned an arithmetic operator and target, which
yields a valid KenKen puzzle whose unique role here is to drive the permutation.
"""
import numpy as np


def _random_matching(allowed, order_cols, order_syms):
    n = len(allowed)
    match_sym = -np.ones(n, dtype=int)  # symbol -> column

    def augment(c, seen):
        for s in order_syms[c]:
            if allowed[c][s] and not seen[s]:
                seen[s] = True
                if match_sym[s] < 0 or augment(match_sym[s], seen):
                    match_sym[s] = c
                    return True
        return False

    for c in order_cols:
        if not augment(c, np.zeros(n, dtype=bool)):
            raise RuntimeError("matching failed")
    row = np.empty(n, dtype=int)
    for s, c in enumerate(match_sym):
        row[c] = s
    return row


def latin_square(n, drbg):
    L = np.zeros((n, n), dtype=int)
    used = np.zeros((n, n), dtype=bool)  # used[col, sym]
    keys = drbg.uint32(n * n * (n + 1)).reshape(n, n + 1, n)
    for r in range(n):
        allowed = ~used
        order_cols = np.argsort(keys[r, 0])
        order_syms = [np.argsort(keys[r, 1 + c]) for c in range(n)]
        row = _random_matching(allowed, order_cols, order_syms)
        L[r] = row
        used[np.arange(n), row] = True
    # extra isotopy: random symbol relabelling
    sym = np.argsort(drbg.uint32(n) ^ np.uint32(0x9E3779B9))
    return sym[L]


def cages(n, drbg, max_size=4):
    cage_id = -np.ones((n, n), dtype=int)
    rnd = drbg.uint32(8 * n * n)
    p = 0
    cid = 0
    for idx in np.argsort(rnd[: n * n]):
        i, j = divmod(int(idx), n)
        if cage_id[i, j] >= 0:
            continue
        size = 1 + int(rnd[n * n + p] % max_size); p += 1
        cells = [(i, j)]
        cage_id[i, j] = cid
        while len(cells) < size:
            cand = []
            for (a, b) in cells:
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    x, y = a + da, b + db
                    if 0 <= x < n and 0 <= y < n and cage_id[x, y] < 0:
                        cand.append((x, y))
            if not cand:
                break
            x, y = cand[int(rnd[n * n + p] % len(cand))]; p += 1
            cage_id[x, y] = cid
            cells.append((x, y))
        cid += 1
    return cage_id


def cage_clues(L, cage_id, drbg):
    """Assign operator and target to each cage (values are 1..n)."""
    V = L + 1
    ncage = cage_id.max() + 1
    r = drbg.uint32(ncage)
    clues = []
    for c in range(ncage):
        vals = V[cage_id == c]
        if len(vals) == 1:
            clues.append(("=", int(vals[0])))
        elif len(vals) == 2:
            a, b = int(max(vals)), int(min(vals))
            ops = ["+", "-", "*"] + (["/"] if a % b == 0 else [])
            op = ops[int(r[c] % len(ops))]
            t = {"+": a + b, "-": a - b, "*": a * b, "/": a // b if a % b == 0 else 0}[op]
            clues.append((op, t))
        else:
            op = "+" if r[c] % 2 == 0 else "*"
            t = int(vals.sum()) if op == "+" else int(np.prod(vals.astype(object)))
            clues.append((op, t))
    return clues


class KenKen:
    def __init__(self, n, drbg):
        self.n = n
        self.L = latin_square(n, drbg)
        self.cage_id = cages(n, drbg)
        self.clues = cage_clues(self.L, self.cage_id, drbg)

    def is_valid(self):
        n = self.n
        rows = all(len(set(r)) == n for r in self.L)
        cols = all(len(set(c)) == n for c in self.L.T)
        return rows and cols
