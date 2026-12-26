"""Authenticated mode (encrypt-then-MAC) around the unchanged cipher.

message = (C, nonce, tag),  tag = HMAC-SHA-256(K_mac, nonce | H | W | channels | C)
K_mac   = first 32 bytes of the DRBG stream with label "mac" under (K, nonce).
The receiver recomputes the tag before any decryption and returns None (reject, no
plaintext output) when it does not match."""
import hmac, hashlib, struct
import numpy as np
from .drbg import DRBG
from .proposed import KenKenQRNGCipher


class AuthenticatedKenKen(KenKenQRNGCipher):
    def tag(self, C, nonce):
        ch = 1 if C.ndim == 2 else C.shape[2]
        kmac = DRBG(self.key, nonce, "mac").bytes(32).tobytes()
        m = hmac.new(kmac, nonce + struct.pack(">III", C.shape[0], C.shape[1], ch), hashlib.sha256)
        m.update(np.ascontiguousarray(C)); return m.digest()

    def seal(self, img, nonce=None):
        C, nonce = self.encrypt(img, nonce)
        return C, nonce, self.tag(C, nonce)

    def open(self, C, nonce, tag):
        if not hmac.compare_digest(self.tag(C, nonce), tag):
            return None
        return self.decrypt(C, nonce)
