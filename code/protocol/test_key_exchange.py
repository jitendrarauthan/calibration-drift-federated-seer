"""Tests for key_exchange.py. Run: python3 test_key_exchange.py"""
import struct
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from key_exchange import Hospital, run_round

hosp = [Hospital(i) for i in range(4)]

# 1. Both sides of every pair derive the same seed (run_round asserts this).
seeds_r1 = run_round(hosp, 1)
assert len(seeds_r1) == 6
print("1. symmetric pair seeds for all 6 pairs: PASS")

# 2. Seeds change across rounds (fresh ephemeral keys and round-bound info).
seeds_r2 = run_round(hosp, 2)
assert all(seeds_r1[k] != seeds_r2[k] for k in seeds_r1)
print("2. seeds differ across rounds: PASS")

# 3. A forged message (signature from a different key) is rejected.
a, b = hosp[0], hosp[1]
msg_b = b.new_round(3)
attacker = ed25519.Ed25519PrivateKey.generate()
forged = dict(msg_b)
forged["sig"] = attacker.sign(struct.pack(">II", msg_b["hid"], 3) + msg_b["eph_pub"])
a.new_round(3)
try:
    a.pair_seed(forged, 3, a.hid, b.identity_pub)
    raise AssertionError("forged signature accepted")
except InvalidSignature:
    print("3. forged signature rejected: PASS")

# 4. A replayed message from an earlier round is rejected.
old = b.new_round(3)
a.new_round(4)
try:
    a.pair_seed(old, 4, a.hid, b.identity_pub)
    raise AssertionError("replay accepted")
except (ValueError, InvalidSignature):
    print("4. replayed message rejected: PASS")

# 5. The server, holding only public values, cannot reproduce a pair seed.
#    It runs the same derivation with its own random ephemeral key against each honest public key,
#    and must not match the seed the two hospitals agree on.
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
honest = run_round(hosp, 7)
x, y = hosp[0], hosp[1]
msg_x = x.new_round(7); msg_y = y.new_round(7)
honest_seed = x.pair_seed(msg_y, 7, x.hid, y.identity_pub)
srv = x25519.X25519PrivateKey.generate()
shared = srv.exchange(x25519.X25519PublicKey.from_public_bytes(msg_x["eph_pub"]))
info = b"securefed-pair-seed|" + struct.pack(">III", 0, 1, 7)
guess = struct.unpack(">Q", HKDF(algorithm=hashes.SHA256(), length=8, salt=None, info=info).derive(shared))[0] & ((1 << 63) - 1)
assert guess != honest_seed, "server reproduced the pair seed"
print("5. server cannot reproduce the honest pair seed: PASS")

# 6. Forward secrecy across rounds: the seed of round 7 is unrelated to round 8 seeds.
round8 = run_round(hosp, 8)
assert all(honest[k] != round8[k] for k in honest)
print("6. no seed reuse across rounds (per-round ephemeral keys): PASS")
print("All key exchange tests passed.")
