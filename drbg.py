"""Entropy source (QRNG interface) and deterministic key-stream expansion.

The master key and the per-session nonce are drawn from a QRNG.  ``QRNGSource``
reads raw bytes exported from a hardware or cloud QRNG (e.g. ANU QRNG, ID Quantique
Quantis) when a file is supplied; otherwise it falls back to the operating-system
CSPRNG so that experiments remain reproducible on any machine.  All key streams used
by the cipher are expanded from (master key || nonce || label) with SHAKE-256, so the
receiver can regenerate them from the 256-bit key and the public nonce.
"""
import hashlib
import os
import numpy as np


class QRNGSource:
    def __init__(self, qrng_file=None):
        self.buf = b""
        self.pos = 0
        if qrng_file and os.path.exists(qrng_file):
            with open(qrng_file, "rb") as fh:
                self.buf = fh.read()
        self.hardware = len(self.buf) > 0

    def bytes(self, n):
        if self.hardware and self.pos + n <= len(self.buf):
            out = self.buf[self.pos:self.pos + n]
            self.pos += n
            return out
        return os.urandom(n)  # emulated QRNG output


class DRBG:
    """SHAKE-256 extendable-output stream bound to (key, nonce, label)."""

    def __init__(self, key: bytes, nonce: bytes, label: str):
        self.seed = hashlib.sha256(b"KK-QRNG|" + key + nonce + label.encode()).digest()

    def bytes(self, n: int) -> np.ndarray:
        return np.frombuffer(hashlib.shake_256(self.seed).digest(n), dtype=np.uint8).copy()

    def uint32(self, n: int) -> np.ndarray:
        return self.bytes(4 * n).view(np.uint32).copy()

    def randbelow(self, bounds):
        """Unbiased-enough integers r_i in [0, bounds_i) (64-bit reduction)."""
        bounds = np.asarray(bounds, dtype=np.uint64)
        r = self.bytes(8 * len(bounds)).view(np.uint64)
        return (r % bounds).astype(np.int64)
