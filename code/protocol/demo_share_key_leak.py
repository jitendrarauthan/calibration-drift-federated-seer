"""
Demonstration of the share-encryption leak in the dropout-recovery protocol (dropout_recovery.py).

Setting: K = 16 hospitals, threshold t = 3, round 1. Three hospitals (13, 14, 15) drop out after
advertising keys and sending shares. The server is honest-but-curious: it follows the protocol but
keeps everything it receives, including every ciphertext it relays.

The attack, using only information the protocol already gives the server:
  1. Reconstruct each dropped hospital's ephemeral private key c_j from t shares held by survivors
     (this reconstruction is what dropout recovery is designed to do).
  2. For a surviving victim v and dropped j, compute X25519(c_j, C_v), derive the share key exactly as
     the code does, and decrypt the ciphertext v sent to j. That ciphertext carries j's copy of v's
     Shamir shares of v's ephemeral key c_v and self-mask seed b_v.
  3. Collect t such shares (one from each dropped hospital), reconstruct c_v and b_v, and derive v's
     pair seeds. The server can then remove v's masks and recover v's update.

The script checks every recovered value against the true secret. Run from the strong_protocol/scripts folder:
  python3 demo_share_key_leak.py
"""
import struct
import numpy as np
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from key_exchange import Hospital
from dropout_recovery import Participant, shamir_reconstruct, _share_key, _nonce

K, T, ROUND = 16, 3, 1
DROPPED = [13, 14, 15]
VICTIM = 0
SURVIVORS = [i for i in range(K) if i not in DROPPED]

hosp = [Hospital(i) for i in range(K)]
all_msgs = {i: hosp[i].new_round(ROUND) for i in range(K)}
identities = {i: hosp[i].identity_pub for i in range(K)}
parts = [Participant(h) for h in hosp]
# sent[i] maps receiver j -> ciphertext (or the self-share tuple for i == j)
sent = {i: parts[i].prepare(ROUND, all_msgs, identities, K, T) for i in range(K)}
print(f"K={K}, t={T}, dropped={DROPPED}, victim={VICTIM}, survivors={len(SURVIVORS)}")

# Step 1: reconstruct each dropped hospital's ephemeral key from survivors' shares
recovered_c = {}
for j in DROPPED:
    shares = []
    for i in SURVIVORS[:T]:
        sk_share, _ = parts[i].read_share(ROUND, j, sent[j][i], all_msgs, identities)
        shares.append((i + 1, sk_share))
    c_j = shamir_reconstruct(shares)
    true_c_j = int.from_bytes(hosp[j].eph_private_bytes(), "big")
    recovered_c[j] = c_j
    print(f"  reconstructed c_{j}: {c_j == true_c_j}")

# Step 2 and 3: decrypt the victim's shares to each dropped hospital using c_j alone
v_points_sk, v_points_b = [], []
for j in DROPPED:
    c_j_key = x25519.X25519PrivateKey.from_private_bytes(recovered_c[j].to_bytes(32, "big"))
    # The attacker uses the reconstructed ephemeral key with the victim's public key. In the fixed
    # protocol, share keys come from the static share pair, so this key is wrong and decryption fails.
    shared = c_j_key.exchange(x25519.X25519PublicKey.from_public_bytes(all_msgs[VICTIM]["eph_pub"]))
    key = _share_key(shared, ROUND, VICTIM, j)
    try:
        plain = ChaCha20Poly1305(key).decrypt(_nonce(ROUND, VICTIM, j), sent[VICTIM][j], None)
    except Exception:
        print("  decryption of the victim's share to", j, "FAILED (attack blocked)")
        print("RESULT: NO LEAK. The server cannot decrypt shares without the static share keys.")
        raise SystemExit(0)
    sk_share = int.from_bytes(plain[:len(plain) // 2], "big")
    b_share = int.from_bytes(plain[len(plain) // 2:], "big")
    v_points_sk.append((j + 1, sk_share))
    v_points_b.append((j + 1, b_share))
print(f"  decrypted {len(v_points_sk)} shares of the victim's secrets, one per dropped hospital")

# Step 3 (cont.): reconstruct the victim's ephemeral key and self-mask seed
c_v = shamir_reconstruct(v_points_sk)
b_v = shamir_reconstruct(v_points_b)
true_c_v = int.from_bytes(hosp[VICTIM].eph_private_bytes(), "big")
true_b_v = parts[VICTIM].b_seed
print(f"victim ephemeral key recovered: {c_v == true_c_v}")
print(f"victim self-mask seed recovered: {b_v == true_b_v}")

# With c_v the server derives every pair seed of the victim exactly as a hospital would
attacker = Hospital(VICTIM)
attacker._eph = x25519.X25519PrivateKey.from_private_bytes(c_v.to_bytes(32, "big"))
seeds_match = all(
    attacker.pair_seed(all_msgs[u], ROUND, VICTIM, identities[u])
    == hosp[VICTIM].pair_seed(all_msgs[u], ROUND, VICTIM, identities[u])
    for u in range(K) if u != VICTIM)
print(f"all pair seeds of the victim recovered: {seeds_match}")
if c_v == true_c_v and b_v == true_b_v and seeds_match:
    print("RESULT: LEAK CONFIRMED. The server recovers the victim's masks from relayed ciphertexts alone.")
else:
    print("RESULT: no leak in this run.")
