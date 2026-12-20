"""
Pairwise-masking secure aggregation (Bonawitz et al., CCS 2017, no-dropout core).

Each pair of hospitals (i, j) shares a secret seed. Hospital i adds PRG(s_ij) for j > i and
subtracts PRG(s_ji) for j < i. Summed over all hospitals, every mask cancels exactly, so the
server recovers sum(x_i) while each masked vector it sees looks uniformly random.

Arithmetic is exact: values are fixed-point encoded into int64 and summed with wrap-around
(mod 2^64), so cancellation is bit-exact, not approximate.

Scope (stated, not hidden):
  * Pair seeds are generated here by one process to simulate key agreement. A deployment needs a
    Diffie-Hellman key agreement between hospitals.
  * Dropout recovery (secret-sharing the seeds of hospitals that fail to report) is NOT implemented.
    The protocol assumes all hospitals report each round.
"""
import numpy as np

SCALE = 2 ** 24  # fixed-point scale; 24 fractional bits


# Largest coordinate accepted before masking. With SCALE it keeps the sum over up to 2**19 hospitals
# inside int64, so the modular sum cannot wrap. Real updates are clipped far below this in training.
MAX_ABS = 1e6


def encode(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite update value; the hospital must not submit it")
    if x.size and np.max(np.abs(x)) > MAX_ABS:
        raise ValueError(f"update coordinate exceeds {MAX_ABS:g}; clip the update before encoding")
    return np.round(x * SCALE).astype(np.int64)


def decode(q):
    return q.astype(np.float64) / SCALE


def pair_seeds(n_hospitals, rng):
    """Symmetric pairwise seeds, one per unordered pair. Simulates key agreement."""
    return {(i, j): int(rng.integers(0, 2**63 - 1)) for i in range(n_hospitals) for j in range(i + 1, n_hospitals)}


def mask_for(seed, dim):
    """
    Cryptographic pseudorandom int64 mask derived from a seed (256 bits in the protocol).
    ChaCha20 keystream under a key derived with HKDF-SHA256. (numpy's default generator is not a
    cryptographic PRG and must not be used for masks.)
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
               info=b"securefed-mask").derive(int(seed).to_bytes(32, "big"))
    enc = Cipher(algorithms.ChaCha20(key, b"\x00" * 16), mode=None).encryptor()
    stream = enc.update(b"\x00" * (8 * dim))
    return np.frombuffer(stream, dtype=np.int64).copy()


def masked_update(i, x_q, seeds, n_hospitals):
    """Hospital i's masked, fixed-point update. x_q is already encoded as int64."""
    dim = x_q.shape[0]
    m = x_q.copy()
    for j in range(n_hospitals):
        if j == i:
            continue
        key = (min(i, j), max(i, j))
        mk = mask_for(seeds[key], dim)
        with np.errstate(over="ignore"):
            m = m + mk if i < j else m - mk
    return m


def aggregate(masked_list):
    """Server side: sum of masked vectors. Masks cancel; the result is the sum of the inputs."""
    total = np.zeros_like(masked_list[0])
    with np.errstate(over="ignore"):
        for m in masked_list:
            total = total + m
    return total
