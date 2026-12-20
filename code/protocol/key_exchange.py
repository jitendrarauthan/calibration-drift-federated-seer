"""
Authenticated per-round key exchange for pairwise-masking secure aggregation.

Design
  * Each hospital has a long-term Ed25519 identity key. Its public half is registered out of band
    (the trust anchor; this is what prevents a server from impersonating a hospital).
  * Each round, each hospital generates a fresh X25519 key pair (ephemeral, never reused) and signs
    its public key together with its hospital id and the round number (prevents replay and
    cross-round reuse).
  * The server relays the signed public keys. It cannot read the private keys, and it cannot derive a
    pair secret from public values alone.
  * Each pair (i, j) computes an X25519 shared secret, then HKDF-SHA256 with a transcript-bound
    info string produces the pair's mask seed. Both sides derive the same seed; nobody else can.

Primitives: the `cryptography` library (X25519, Ed25519, HKDF-SHA256). No custom crypto.
"""
import struct
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.exceptions import InvalidSignature

RAW = dict(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)


class Hospital:
    def __init__(self, hid):
        self.hid = hid
        self.identity = ed25519.Ed25519PrivateKey.generate()
        self.identity_pub = self.identity.public_key()
        self._eph = None
        # Static share-encryption key: never secret-shared, never reconstructed by the server.
        self._share_priv = x25519.X25519PrivateKey.generate()
        self.share_pub = self._share_priv.public_key().public_bytes(**RAW)

    def new_round(self, round_no):
        """Fresh ephemeral key pair for this round, signed with the identity key."""
        self._eph = x25519.X25519PrivateKey.generate()
        pub = self._eph.public_key().public_bytes(**RAW)
        msg = struct.pack(">II", self.hid, round_no) + pub + self.share_pub
        return {"hid": self.hid, "round": round_no, "eph_pub": pub, "share_pub": self.share_pub, "sig": self.identity.sign(msg)}

    def pair_shared(self, peer_msg, round_no, peer_identity_pub):
        """Verify the peer's signed ephemeral key and return the raw X25519 shared secret."""
        msg = struct.pack(">II", peer_msg["hid"], peer_msg["round"]) + peer_msg["eph_pub"] + peer_msg["share_pub"]
        peer_identity_pub.verify(peer_msg["sig"], msg)            # raises InvalidSignature if forged
        if peer_msg["round"] != round_no:
            raise ValueError("round mismatch: replayed message")
        peer_pub = x25519.X25519PublicKey.from_public_bytes(peer_msg["eph_pub"])
        return self._eph.exchange(peer_pub)

    def share_shared(self, peer_msg):
        """X25519 secret between my static share key and the peer's static share key (for share encryption)."""
        return self._share_priv.exchange(x25519.X25519PublicKey.from_public_bytes(peer_msg["share_pub"]))

    def eph_private_bytes(self):
        """Raw bytes of this round's ephemeral private key (used only for share splitting)."""
        return self._eph.private_bytes(encoding=serialization.Encoding.Raw,
                                       format=serialization.PrivateFormat.Raw,
                                       encryption_algorithm=serialization.NoEncryption())

    def pair_seed(self, peer_msg, round_no, my_hid, peer_identity_pub):
        """Verify the peer's signed ephemeral key, then derive the shared pair seed."""
        shared = self.pair_shared(peer_msg, round_no, peer_identity_pub)
        lo, hi = sorted([my_hid, peer_msg["hid"]])
        info = b"securefed-pair-seed|" + struct.pack(">III", lo, hi, round_no)
        key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(shared)
        return int.from_bytes(key, "big")                        # 256-bit seed for the PRG


def run_round(hospitals, round_no):
    """Simulates one round: every pair derives the same seed; the server sees only public messages."""
    msgs = {h.hid: h.new_round(round_no) for h in hospitals}
    ids = {h.hid: h.identity_pub for h in hospitals}
    seeds = {}
    for a in hospitals:
        for b in hospitals:
            if a.hid < b.hid:
                s_ab = a.pair_seed(msgs[b.hid], round_no, a.hid, ids[b.hid])
                s_ba = b.pair_seed(msgs[a.hid], round_no, b.hid, ids[a.hid])
                assert s_ab == s_ba, "pair seed mismatch"
                seeds[(a.hid, b.hid)] = s_ab
    return seeds
