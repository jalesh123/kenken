"""Proposed cipher: Dynamic KenKen permutation + QRNG-keyed nonlinear bidirectional diffusion.

Encryption of an H x W x C image (C = 1 or 3):
  1. Session setup: nonce (128 bit, QRNG) is public; master key K (256 bit, QRNG) is secret.
     All streams are expanded with SHAKE-256 from (K, nonce, label).
  2. Dynamic KenKen of order n is generated for the session (Latin square + cages + clues).
  3. Confusion (three nested permutations, all channels jointly):
       a) block-level Latin-square bijection  (i,j) -> (i, L[i,j]) -> (L[i,j1], j1)
       b) cage rotation: blocks inside each cage rotate cyclically by (target mod |cage|)
       c) intra-block pixel/channel shuffle keyed by DRBG and the cage clue of the block
  4. Diffusion (nonlinear, bidirectional, chained):
       forward : y_k = S[ ((v_k xor a_k) + y_{k-1} + y_{k-2}) mod 256 ] xor b_k
       backward: z_k = S[ ((y_k xor c_k) + z_{k+1} + z_{k+2}) mod 256 ] xor d_k
     with a key- and session-dependent bijective S-box S.  Any single-pixel change of the
     plain image therefore alters every cipher byte, while a corrupted cipher byte only
     disturbs a few plain pixels on decryption (robustness to noise/occlusion).
"""
import numpy as np
from numba import njit

from .drbg import DRBG, QRNGSource
from .kenken import KenKen


@njit(cache=True)
def _diff_fwd(v, a, b, S, iv):
    out = np.empty_like(v)
    p1 = iv
    p2 = iv ^ 0x5A
    for k in range(v.size):
        y = S[(np.int64(v[k] ^ a[k]) + p1 + p2) & 255] ^ b[k]
        out[k] = y
        p2 = p1
        p1 = np.int64(y)
    return out


@njit(cache=True)
def _diff_bwd(y, c, d, S, iv):
    out = np.empty_like(y)
    p1 = iv
    p2 = iv ^ 0x5A
    for k in range(y.size - 1, -1, -1):
        z = S[(np.int64(y[k] ^ c[k]) + p1 + p2) & 255] ^ d[k]
        out[k] = z
        p2 = p1
        p1 = np.int64(z)
    return out


@njit(cache=True)
def _inv_bwd(z, c, d, Si, iv):
    out = np.empty_like(z)
    n = z.size
    for k in range(n - 1, -1, -1):
        p1 = np.int64(iv) if k == n - 1 else np.int64(z[k + 1])
        if k == n - 1:
            p2 = np.int64(iv ^ 0x5A)
        elif k == n - 2:
            p2 = np.int64(iv)
        else:
            p2 = np.int64(z[k + 2])
        out[k] = ((np.int64(Si[z[k] ^ d[k]]) - p1 - p2) & 255) ^ c[k]
    return out


@njit(cache=True)
def _inv_fwd(y, a, b, Si, iv):
    out = np.empty_like(y)
    for k in range(y.size):
        p1 = np.int64(iv) if k == 0 else np.int64(y[k - 1])
        if k == 0:
            p2 = np.int64(iv ^ 0x5A)
        elif k == 1:
            p2 = np.int64(iv)
        else:
            p2 = np.int64(y[k - 2])
        out[k] = ((np.int64(Si[y[k] ^ b[k]]) - p1 - p2) & 255) ^ a[k]
    return out


def _order(h, w):
    for n in (16, 8, 4, 2):
        if h % n == 0 and w % n == 0:
            return n
    return 1


class KenKenQRNGCipher:
    def __init__(self, key: bytes = None, qrng_file=None, order=None):
        self.qrng = QRNGSource(qrng_file)
        self.key = key if key is not None else self.qrng.bytes(32)
        self.order = order
        self._cache = {}

    # ---------- session material ----------
    def _session(self, shape, nonce):
        ck = (shape, nonce)
        if ck in self._cache:
            return self._cache[ck]
        H, W = shape[0], shape[1]
        C = 1 if len(shape) == 2 else shape[2]
        n = self.order or _order(H, W)
        kk = KenKen(n, DRBG(self.key, nonce, "kenken"))
        perm = self._permutation(kk, H, W, C, DRBG(self.key, nonce, "perm"))
        L = H * W * C
        ks = DRBG(self.key, nonce, "diff").bytes(4 * L + 2)
        a, b, c, d = (ks[i * L:(i + 1) * L] for i in range(4))
        iv1, iv2 = int(ks[4 * L]), int(ks[4 * L + 1])
        S = np.argsort(DRBG(self.key, nonce, "sbox").uint32(256), kind="stable").astype(np.uint8)
        Si = np.empty(256, dtype=np.uint8); Si[S] = np.arange(256, dtype=np.uint8)
        sess = dict(kk=kk, perm=perm, inv=np.argsort(perm), a=a, b=b, c=c, d=d,
                    iv1=iv1, iv2=iv2, S=S, Si=Si)
        if len(self._cache) > 8:
            self._cache.clear()
        self._cache[ck] = sess
        return sess

    @staticmethod
    def _permutation(kk, H, W, C, drbg):
        n = kk.n
        bh, bw = H // n, W // n
        Lsq = kk.L
        # (a) block-level Latin bijection: src block (i,j) -> dst block
        dst = np.empty((n, n, 2), dtype=int)
        for i in range(n):
            for j in range(n):
                j1 = Lsq[i, j]
                dst[i, j] = (Lsq[i, j1], j1)
        # (b) cage rotation in destination grid
        rot = {}
        for cid, (op, t) in enumerate(kk.clues):
            cells = [tuple(x) for x in np.argwhere(kk.cage_id == cid)]
            s = len(cells)
            k = (t % s) if s > 1 else 0
            for idx, cell in enumerate(cells):
                rot[cell] = cells[(idx + k) % s]
        # (c) intra-block shuffle keys, salted with the clue of the destination cage
        bs = bh * bw * C
        keys = drbg.uint32(n * n * bs).reshape(n * n, bs)
        perm = np.empty(H * W * C, dtype=np.int64)  # perm[dst_flat] = src_flat
        hh, ww, cc = np.meshgrid(np.arange(bh), np.arange(bw), np.arange(C), indexing="ij")
        local = (hh.ravel(), ww.ravel(), cc.ravel())
        for i in range(n):
            for j in range(n):
                di, dj = rot[tuple(dst[i, j])]
                cid = kk.cage_id[di, dj]
                salt = np.uint32((kk.clues[cid][1] * 2654435761 + int(Lsq[di, dj])) & 0xFFFFFFFF)
                sigma = np.argsort(keys[di * n + dj] ^ salt, kind="stable")
                sh, sw, sc = local[0][sigma], local[1][sigma], local[2][sigma]
                src = ((i * bh + sh) * W + (j * bw + sw)) * C + sc
                dh, dw, dc = local
                dflat = ((di * bh + dh) * W + (dj * bw + dw)) * C + dc
                perm[dflat] = src
        return perm

    # ---------- public API ----------
    def encrypt(self, img: np.ndarray, nonce: bytes = None):
        nonce = nonce if nonce is not None else self.qrng.bytes(16)
        s = self._session(img.shape, nonce)
        v = img.reshape(-1)[s["perm"]].astype(np.uint8)
        y = _diff_fwd(v, s["a"], s["b"], s["S"], np.int64(s["iv1"]))
        z = _diff_bwd(y, s["c"], s["d"], s["S"], np.int64(s["iv2"]))
        return z.reshape(img.shape), nonce

    def decrypt(self, cimg: np.ndarray, nonce: bytes):
        s = self._session(cimg.shape, nonce)
        z = cimg.reshape(-1).astype(np.uint8)
        y = _inv_bwd(z, s["c"], s["d"], s["Si"], np.int64(s["iv2"]))
        v = _inv_fwd(y, s["a"], s["b"], s["Si"], np.int64(s["iv1"]))
        out = np.empty_like(v)
        out[s["perm"]] = v
        return out.reshape(cimg.shape)
