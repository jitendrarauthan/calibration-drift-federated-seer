"""
Dropout-tolerant secure aggregation (Bonawitz et al., CCS 2017, full protocol shape).

Per round, each hospital i:
  * generates an ephemeral X25519 key pair (key_exchange.py) and a self-mask seed b_i;
  * Shamir-shares its ephemeral private key and its self-mask seed among all hospitals, threshold t;
    each share is encrypted with ChaCha20-Poly1305 under a key derived from the pair's X25519 secret,
    so the server relaying the shares cannot read them;
  * uploads m_i = x_i + sum_j sign(i,j) * PRG(seed_ij) + PRG(b_i).

Server, after collecting uploads from survivors U (dropped set D = all - U):
  * requires |U| >= t;
  * for each dropped d in D, asks survivors for their shares of d's ephemeral key, reconstructs it,
    derives the pair seeds seed_dj, and removes the masks survivors added for those pairs;
  * for each survivor i in U, asks survivors for their shares of b_i and removes PRG(b_i).

Safety rule: a hospital's key share is revealed only if it dropped, and its self-mask share only if it
survived. The server never receives both for the same hospital, so it cannot unmask an honest update.

Primitives: cryptography (X25519, HKDF-SHA256, ChaCha20-Poly1305). Shamir sharing is over GF(2^521 - 1),
implemented here with exact integer arithmetic.
"""
import secrets
import struct
import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from key_exchange import Hospital
from secure_agg import encode, decode, mask_for, SCALE

P = 2 ** 521 - 1                      # Mersenne prime, larger than any 256-bit secret
SHARE_BYTES = 66                      # ceil(521 / 8)


class AbortRound(Exception):
    pass


def shamir_split(secret, n, t):
    coeffs = [secret % P] + [secrets.randbelow(P) for _ in range(t - 1)]
    shares = []
    for x in range(1, n + 1):
        y = 0
        for c in reversed(coeffs):
            y = (y * x + c) % P
        shares.append((x, y))
    return shares


def shamir_reconstruct(shares):
    secret = 0
    for xi, yi in shares:
        num, den = 1, 1
        for xj, _ in shares:
            if xj != xi:
                num = (num * (-xj)) % P
                den = (den * (xi - xj)) % P
        secret = (secret + yi * num * pow(den, -1, P)) % P
    return secret


def _share_key(shared, round_no, sender, receiver):
    info = b"share|" + struct.pack(">III", round_no, sender, receiver)
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(shared)


def _nonce(round_no, sender, receiver):
    return struct.pack(">III", round_no, sender, receiver)


def _pair_mask_sign(i, j):
    return 1 if i < j else -1


class Participant:
    """One hospital's per-round state."""
    def __init__(self, hospital):
        self.h = hospital
        self.b_seed = None                        # self-mask seed of the current round (set in prepare)
        self._b = {}                              # round_no -> self-mask seed; a new seed every round
        self._unmask_state = {}

    def prepare(self, round_no, all_msgs, identities, n, t):
        """Build the round's share bundle: encrypted shares of my ephemeral key and self-mask seed."""
        sk_int = int.from_bytes(self.h.eph_private_bytes(), "big")
        self.b_seed = secrets.randbits(256)       # fresh self-mask for this round, never reused
        self._b[round_no] = self.b_seed
        b_int = self.b_seed
        sk_shares = shamir_split(sk_int, n, t)
        b_shares = shamir_split(b_int, n, t)
        bundle = {}
        for (x, ys), (_, yb) in zip(sk_shares, b_shares):
            j = x - 1
            if j == self.h.hid:
                bundle[j] = ("self", ys, yb)
                continue
            peer_msg = all_msgs[j]
            self.h.pair_shared(peer_msg, round_no, identities[j])          # verifies the peer's signed message
            shared = self.h.share_shared(peer_msg)                          # static pair, never reconstructed
            key = _share_key(shared, round_no, self.h.hid, j)
            plain = ys.to_bytes(SHARE_BYTES, "big") + yb.to_bytes(SHARE_BYTES, "big")
            bundle[j] = ChaCha20Poly1305(key).encrypt(_nonce(round_no, self.h.hid, j), plain, None)
        return bundle

    def read_share(self, round_no, sender, ciphertext, all_msgs, identities):
        """Decrypt the share that `sender` sent to me (I am the receiver)."""
        self.h.pair_shared(all_msgs[sender], round_no, identities[sender])   # verifies the sender's message
        shared = self.h.share_shared(all_msgs[sender])
        key = _share_key(shared, round_no, sender, self.h.hid)
        plain = ChaCha20Poly1305(key).decrypt(_nonce(round_no, sender, self.h.hid), ciphertext, None)
        return (int.from_bytes(plain[:SHARE_BYTES], "big"), int.from_bytes(plain[SHARE_BYTES:], "big"))


    def unmask(self, round_no, survivors, dropped, all_msgs, identities, sent):
        """
        One response per round. Returns, for each dropped hospital d, my key share of d, and for each
        surviving hospital i, my self-mask share of i. A second request in the same round with a
        different (survivors, dropped) pair is refused, so the server cannot take sums over two
        different survivor sets in one round and difference them.
        """
        survivors, dropped = frozenset(survivors), frozenset(dropped)
        if survivors & dropped:
            raise RuntimeError("a hospital cannot be both survivor and dropped")
        prior = self._unmask_state.get(round_no)
        if prior is not None and prior != (survivors, dropped):
            raise RuntimeError("second unmask request in the same round refused")
        self._unmask_state[round_no] = (survivors, dropped)
        me = self.h.hid
        resp = {"key": {}, "self": {}}
        for d in dropped:
            if d == me:
                raise RuntimeError("a dropped hospital cannot answer for itself")
            resp["key"][d] = self.read_share(round_no, d, sent[d][me], all_msgs, identities)[0]
        for i in survivors:
            if i == me:
                resp["self"][i] = sent[me][me][2]
            else:
                resp["self"][i] = self.read_share(round_no, i, sent[i][me], all_msgs, identities)[1]
        return resp

def masked_upload(participant, x_q, round_no, pair_seeds, n):
    """m_i = x_i + sum_j sign(i,j) PRG(seed_ij) + PRG(b_i), all int64 with wrap-around."""
    i = participant.h.hid
    dim = x_q.shape[0]
    m = x_q.copy()
    with np.errstate(over="ignore"):
        for j in range(n):
            if j == i:
                continue
            key = (min(i, j), max(i, j))
            mk = mask_for(pair_seeds[key], dim)
            m = m + mk if _pair_mask_sign(i, j) > 0 else m - mk
        m = m + mask_for(participant._b[round_no], dim)
    return m


def server_aggregate(uploads, dropped, n, t, reveal_key_shares, reveal_self_shares, all_msgs, identities, round_no):
    """
    uploads: dict hid -> masked vector from survivors U
    dropped: set of hids in D (registered but not uploaded)
    reveal_key_shares(d): returns list of (x, share) of d's ephemeral key from survivors (or raises)
    reveal_self_shares(i): returns list of (x, share) of i's self-mask seed from survivors (or raises)
    """
    survivors = set(uploads)
    if len(survivors) < t:
        raise AbortRound(f"{len(survivors)} survivors, threshold is {t}")
    if survivors & dropped:
        raise AbortRound("a hospital cannot be both survivor and dropped")
    total = np.zeros_like(next(iter(uploads.values())))
    with np.errstate(over="ignore"):
        for m in uploads.values():
            total = total + m
        # Remove self-masks of survivors.
        for i in survivors:
            shares = reveal_self_shares(i)
            b_seed = shamir_reconstruct(shares[:t])
            total = total - mask_for(b_seed, total.shape[0])
        # Remove the masks survivors added for pairs with dropped hospitals.
        for d in dropped:
            shares = reveal_key_shares(d)
            sk_int = shamir_reconstruct(shares[:t])
            sk = x25519.X25519PrivateKey.from_private_bytes(sk_int.to_bytes(32, "big"))
            for j in survivors:
                peer_pub = x25519.X25519PublicKey.from_public_bytes(all_msgs[j]["eph_pub"])
                shared = sk.exchange(peer_pub)
                lo, hi = sorted([d, j])
                info = b"securefed-pair-seed|" + struct.pack(">III", lo, hi, round_no)
                seed = int.from_bytes(HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(shared), "big")
                mk = mask_for(seed, total.shape[0])
                sign_j = _pair_mask_sign(j, d)
                total = total - mk if sign_j > 0 else total + mk
    return decode(total)
