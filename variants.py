"""Ablation variants.  Each changes one element of the cipher and keeps every other stream identical."""
import numpy as np
from numba import njit
from .drbg import DRBG
from .kenken import KenKen
from .proposed import KenKenQRNGCipher, _diff_fwd, _diff_bwd, _inv_bwd, _inv_fwd, _order


@njit(cache=True)
def _fwd1(v, a, b, S, iv):
    out = np.empty_like(v); p = iv
    for k in range(v.size):
        y = S[(np.int64(v[k] ^ a[k]) + p) & 255] ^ b[k]; out[k] = y; p = np.int64(y)
    return out


@njit(cache=True)
def _inv1(y, a, b, Si, iv):
    out = np.empty_like(y)
    for k in range(y.size):
        p = np.int64(iv) if k == 0 else np.int64(y[k - 1])
        out[k] = ((np.int64(Si[y[k] ^ b[k]]) - p) & 255) ^ a[k]
    return out


VARIANTS = ["full", "plain_shuffle", "no_cage_rotation", "no_clue_salt", "one_pass", "one_tap"]


class Variant(KenKenQRNGCipher):
    def __init__(self, key, kind="full"):
        super().__init__(key=key); self.kind = kind

    def _session(self, shape, nonce):
        s = super()._session(shape, nonce) if self.kind != "plain_shuffle" else self._plain(shape, nonce)
        return s

    def _plain(self, shape, nonce):
        ck = (shape, nonce)
        if ck in self._cache: return self._cache[ck]
        L = int(np.prod(shape))
        perm = np.argsort(DRBG(self.key, nonce, "perm").uint32(L), kind="stable")   # ordinary keyed shuffle
        ks = DRBG(self.key, nonce, "diff").bytes(4 * L + 2)
        a, b, c, d = (ks[i * L:(i + 1) * L] for i in range(4))
        S = np.argsort(DRBG(self.key, nonce, "sbox").uint32(256), kind="stable").astype(np.uint8)
        Si = np.empty(256, np.uint8); Si[S] = np.arange(256, dtype=np.uint8)
        self._cache.clear()
        self._cache[ck] = dict(perm=perm, inv=np.argsort(perm), a=a, b=b, c=c, d=d, iv1=int(ks[4 * L]), iv2=int(ks[4 * L + 1]), S=S, Si=Si)
        return self._cache[ck]

    def _permutation(self, kk, H, W, C, drbg):
        if self.kind == "no_cage_rotation":      # remove step 2 only (salt still uses the clue of the block)
            return _perm(kk, H, W, C, drbg, rotate=False, salt=True)
        if self.kind == "no_clue_salt":
            return _perm(kk, H, W, C, drbg, rotate=True, salt=False)
        return KenKenQRNGCipher._permutation(kk, H, W, C, drbg)

    def encrypt(self, img, nonce=None):
        if self.kind not in ("one_pass", "one_tap"): return super().encrypt(img, nonce)
        nonce = nonce if nonce is not None else self.qrng.bytes(16)
        s = self._session(img.shape, nonce); v = img.reshape(-1)[s["perm"]]
        if self.kind == "one_pass":
            z = _diff_fwd(v, s["a"], s["b"], s["S"], np.int64(s["iv1"]))
        else:
            y = _fwd1(v, s["a"], s["b"], s["S"], np.int64(s["iv1"]))
            z = _fwd1(y[::-1].copy(), s["c"][::-1].copy(), s["d"][::-1].copy(), s["S"], np.int64(s["iv2"]))[::-1].copy()
        return z.reshape(img.shape), nonce

    def decrypt(self, C, nonce):
        if self.kind not in ("one_pass", "one_tap"): return super().decrypt(C, nonce)
        s = self._session(C.shape, nonce); z = C.reshape(-1)
        if self.kind == "one_pass":
            v = _inv_fwd(z, s["a"], s["b"], s["Si"], np.int64(s["iv1"]))
        else:
            y = _inv1(z[::-1].copy(), s["c"][::-1].copy(), s["d"][::-1].copy(), s["Si"], np.int64(s["iv2"]))[::-1].copy()
            v = _inv1(y, s["a"], s["b"], s["Si"], np.int64(s["iv1"]))
        out = np.empty_like(v); out[s["perm"]] = v
        return out.reshape(C.shape)


def _perm(kk, H, W, C, drbg, rotate, salt):
    import copy
    k2 = copy.copy(kk)
    if not rotate or not salt:
        n = kk.n; bh, bw = H // n, W // n; bs = bh * bw * C; L = kk.L
        keys = drbg.uint32(n * n * bs).reshape(n * n, bs)
        idx = np.arange(H * W * C).reshape(H, W, C)
        blk = lambda i, j: idx[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw].ravel()
        rot = {}
        for cid, (op, t) in enumerate(kk.clues):
            cells = [tuple(x) for x in np.argwhere(kk.cage_id == cid)]; m = len(cells)
            r = (t % m) if (m > 1 and rotate) else 0
            for q, cell in enumerate(cells): rot[cell] = cells[(q + r) % m]
        perm = np.empty(H * W * C, np.int64)
        for i in range(n):
            for j in range(n):
                j1 = L[i, j]; di, dj = rot[(L[i, j1], j1)]
                w = keys[di * n + dj]
                if salt:
                    w = w ^ np.uint32((kk.clues[kk.cage_id[di, dj]][1] * 2654435761 + int(L[di, dj])) & 0xFFFFFFFF)
                perm[blk(di, dj)] = blk(i, j)[np.argsort(w, kind="stable")]
        return perm
