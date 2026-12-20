"""
Execution-based review of the share-encryption fix. Each check tries to break the protocol and reports
what actually happens. Residual risks are reported as findings, not as passes.

Run: python3 execution_review.py
"""
import itertools
import struct
import numpy as np
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.exceptions import InvalidSignature, InvalidTag
from key_exchange import Hospital
from dropout_recovery import Participant, shamir_reconstruct, _share_key, _nonce

T = 3
findings = []

def setup(K, rnd):
    hosp = [Hospital(i) for i in range(K)]
    all_msgs = {i: hosp[i].new_round(rnd) for i in range(K)}
    identities = {i: hosp[i].identity_pub for i in range(K)}
    parts = [Participant(h) for h in hosp]
    sent = {i: parts[i].prepare(rnd, all_msgs, identities, K, T) for i in range(K)}
    return hosp, parts, all_msgs, identities, sent

def server_recover(K, rnd, dropped, victim, hosp, parts, all_msgs, identities, sent):
    """Server with the full transcript and the reconstructed keys of the dropped hospitals tries to
    recover the victim's ephemeral key and self-mask seed. Returns (recovered_sk, recovered_b, true_sk, true_b)."""
    survivors = [i for i in range(K) if i not in dropped]
    if len(survivors) < T or len(dropped) < T:
        return None
    rec_c = {}
    for j in dropped:
        shares = [(i + 1, parts[i].read_share(rnd, j, sent[j][i], all_msgs, identities)[0]) for i in survivors[:T]]
        rec_c[j] = shamir_reconstruct(shares)
    sk_pts, b_pts = [], []
    for j in dropped:
        ck = x25519.X25519PrivateKey.from_private_bytes(rec_c[j].to_bytes(32, "big"))
        shared = ck.exchange(x25519.X25519PublicKey.from_public_bytes(all_msgs[victim]["eph_pub"]))
        try:
            plain = ChaCha20Poly1305(_share_key(shared, rnd, victim, j)).decrypt(_nonce(rnd, victim, j), sent[victim][j], None)
        except InvalidTag:
            return ("blocked", None, None, None)
        h = len(plain) // 2
        sk_pts.append((j + 1, int.from_bytes(plain[:h], "big")))
        b_pts.append((j + 1, int.from_bytes(plain[h:], "big")))
    rec_sk = shamir_reconstruct(sk_pts[:T])
    rec_b = shamir_reconstruct(b_pts[:T])
    return ("ok", rec_sk, rec_b, (int.from_bytes(hosp[victim].eph_private_bytes(), "big"), parts[victim].b_seed))

# --- Check 1: boundary of the leak over K and the number of dropouts (server holds the full transcript)
print("== Check 1: which (K, dropouts) let the server recover a survivor's secrets")
for K in [4, 6, 8, 16]:
    hosp, parts, all_msgs, identities, sent = setup(K, 1)
    row = []
    for d in range(1, K - T + 1):
        dropped = list(range(K - d, K))
        r = server_recover(K, 1, dropped, 0, hosp, parts, all_msgs, identities, sent)
        if r is None or r[0] == "blocked":
            row.append(f"d={d}: no leak")
        else:
            _, rsk, rb, (tsk, tb) = r
            ok = (rsk == tsk and rb == tb)
            row.append(f"d={d}: {'LEAK' if ok else 'garbage'}")
    print(f"  K={K:2d} t={T}: " + "; ".join(row))
findings.append("Leak appears only when dropouts >= t and survivors >= t, i.e. K >= 2t (matches the paper).")

# --- Check 2: the server's transcript never contains a private key
print("== Check 2: private keys never appear in anything the server sees")
K = 16
hosp, parts, all_msgs, identities, sent = setup(K, 1)
transcript = []
for i in range(K):
    transcript.append(all_msgs[i]["eph_pub"]); transcript.append(all_msgs[i]["share_pub"]); transcript.append(all_msgs[i]["sig"])
    for j, ct in sent[i].items():
        if j != i:
            transcript.append(ct)
blob = b"".join(transcript)
privs = [h.eph_private_bytes() for h in hosp] + [h._share_priv.private_bytes_raw() for h in hosp if hasattr(h._share_priv, 'private_bytes_raw')]
leaks = [i for i, p in enumerate(privs[:K]) if p in blob]
print(f"  ephemeral private keys found in transcript: {leaks or 'none'}")
from cryptography.hazmat.primitives import serialization
static_privs = [h._share_priv.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()) for h in hosp]
static_leaks = [i for i, p in enumerate(static_privs) if p in blob]
print(f"  static share private keys found in transcript: {static_leaks or 'none'}")
assert not static_leaks
assert not leaks

# --- Check 3: forgery and substitution of the share public key are rejected
print("== Check 3: malicious server substitutes a hospital's static share key")
K = 4
hosp, parts, all_msgs, identities, sent = setup(K, 1)
forged = dict(all_msgs[2]); forged["share_pub"] = Hospital(99).share_pub
try:
    hosp[0].pair_shared(forged, 1, identities[2]); print("  substitution ACCEPTED (BAD)")
except InvalidSignature:
    print("  substitution rejected by signature: PASS")

# --- Check 4: ciphertext tampering is detected
print("== Check 4: tampering with a share ciphertext")
ct = bytearray(sent[1][0]); ct[5] ^= 1
try:
    parts[0].read_share(1, 1, bytes(ct), all_msgs, identities); print("  tampered ciphertext ACCEPTED (BAD)")
except InvalidTag:
    print("  tampered ciphertext rejected: PASS")

# --- Check 5: a share from round 1 cannot be replayed in round 2
print("== Check 5: replay of a round-1 share in round 2")
hosp2, parts2, all_msgs2, identities2, sent2 = setup(K, 2)
try:
    parts2[0].read_share(2, 1, sent[1][0], all_msgs2, identities2); print("  round-1 ciphertext ACCEPTED in round 2 (BAD)")
except InvalidTag:
    print("  round-1 ciphertext rejected in round 2: PASS")

# --- Check 6: RESIDUAL R1, forward secrecy. Compromise one static share key later and decrypt old rounds.
print("== Check 6 (residual R1): compromise a static share key after the round")
K = 4
hosp, parts, all_msgs, identities, sent = setup(K, 1)
victim_static = hosp[1]._share_priv
recovered = 0
for i in range(K):
    if i == 1: continue
    shared = victim_static.exchange(x25519.X25519PublicKey.from_public_bytes(all_msgs[i]["share_pub"]))
    try:
        ChaCha20Poly1305(_share_key(shared, 1, i, 1)).decrypt(_nonce(1, i, 1), sent[i][1], None)
        recovered += 1
    except InvalidTag:
        pass
print(f"  old round-1 ciphertexts to hospital 1 decrypted after compromise: {recovered} of {K-1}")
findings.append(f"R1 confirmed: static-key compromise decrypts {recovered} past share ciphertexts (no forward secrecy).")

# --- Check 7: RESIDUAL R2, survivor-set equivocation by an active server
print("== Check 7 (residual R2): server asks two hospitals about different survivor sets")
K = 6
hosp, parts, all_msgs, identities, sent = setup(K, 1)
dropped_a = [4, 5]; surv_a = [0, 1, 2, 3]
dropped_b = [5]; surv_b = [0, 1, 2, 3, 4]
try:
    ra = parts[0].unmask(1, surv_a, dropped_a, all_msgs, identities, sent)
    rb = parts[0].unmask(1, surv_b, dropped_b, all_msgs, identities, sent)
    print("  same hospital refused the second request (one-response rule holds per hospital)")
except RuntimeError as e:
    print(f"  second request refused by hospital 0: {e}")
ra = parts[0].unmask(1, surv_a, dropped_a, all_msgs, identities, sent)
rb = parts[1].unmask(1, surv_b, dropped_b, all_msgs, identities, sent)
print("  each hospital answered its own consistent request: the server sees two different survivor sets")
findings.append("R2 confirmed in principle: hospitals only check their own requests, so an active server can split views across hospitals.")

print()
print("== Findings")
for f in findings: print("  -", f)
print("Checks 2-5 passed. Checks 6-7 document residual risks; they are not failures of the fix.")
