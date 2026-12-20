"""
Tests for dropout_recovery.py. Run: python3 test_dropout_recovery.py

The harness below simulates one full round: advertise, share, upload, then unmask with the
server's two kinds of reveal requests. It records every reveal so the safety rule can be checked.
"""
import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from key_exchange import Hospital
from secure_agg import encode, decode, SCALE
from dropout_recovery import (Participant, masked_upload, server_aggregate, shamir_split,
                              shamir_reconstruct, AbortRound, P)
from key_exchange import run_round


def run_round_with_dropouts(n, t, round_no, updates, dropped, hospitals=None):
    hosp = hospitals or [Hospital(i) for i in range(n)]
    all_msgs = {h.hid: h.new_round(round_no) for h in hosp}
    identities = {h.hid: h.identity_pub for h in hosp}
    parts = {h.hid: Participant(h) for h in hosp}
    # Sharing phase: every hospital (including those that later drop) sends its shares.
    sent = {i: parts[i].prepare(round_no, all_msgs, identities, n, t) for i in range(n)}
    # Pair seeds for masking.
    seeds = {}
    for a in hosp:
        for b in hosp:
            if a.hid < b.hid:
                seeds[(a.hid, b.hid)] = a.pair_seed(all_msgs[b.hid], round_no, a.hid, identities[b.hid])
    survivors = [i for i in range(n) if i not in dropped]
    uploads = {i: masked_upload(parts[i], encode(updates[i]), round_no, seeds, n) for i in survivors}
    dropped_set = set(dropped)
    reveals = {"key": [], "self": []}

    # Each survivor answers exactly one unmask request per round (see Participant.unmask).
    responses = {j: parts[j].unmask(round_no, survivors, dropped_set, all_msgs, identities, sent)
                 for j in survivors}

    def reveal_key_shares(d):
        reveals["key"].append(d)
        return [(j + 1, responses[j]["key"][d]) for j in survivors]

    def reveal_self_shares(i):
        reveals["self"].append(i)
        return [(j + 1, responses[j]["self"][i]) for j in survivors]

    result = server_aggregate(uploads, dropped_set, n, t, reveal_key_shares, reveal_self_shares,
                              all_msgs, identities, round_no)
    # Safety rule: no hospital may be revealed both ways.
    assert not (set(reveals["key"]) & set(reveals["self"])), "server obtained both shares of one hospital"
    return result, survivors


rng = np.random.default_rng(5)
N, T, D = 5, 3, 6113
updates = {i: rng.normal(0, 0.3, D) for i in range(N)}

def check(dropped, label):
    out, surv = run_round_with_dropouts(N, T, 1, updates, dropped)
    exact = sum(updates[i] for i in surv)
    err = float(np.max(np.abs(out - exact)))
    assert err <= len(surv) * 0.5 / SCALE + 1e-9, (label, err)
    print(f"{label}: survivors={len(surv)}, max error {err:.2e}: PASS")

# 1. No dropout.
check([], "1. no dropout")
# 2. One dropout.
check([2], "2. one dropout")
# 3. Two dropouts, leaving exactly the threshold.
check([0, 4], "3. two dropouts (survivors = threshold)")

# 4. Below threshold: the round must abort.
try:
    run_round_with_dropouts(N, T, 1, updates, [0, 1, 4])
    raise AssertionError("round below threshold did not abort")
except AbortRound:
    print("4. survivors below threshold abort the round: PASS")

# 5. Shamir: exactly t shares recover the secret; t-1 shares do not.
secret = 123456789012345678901234567890
sh = shamir_split(secret, 5, 3)
assert shamir_reconstruct(sh[:3]) == secret and shamir_reconstruct(sh[1:4]) == secret
assert shamir_reconstruct(sh[:2]) != secret
print("5. Shamir: t shares recover, t-1 shares do not: PASS")

# 6. Shares are encrypted: a third hospital cannot read a share addressed to another.
hosp = [Hospital(i) for i in range(N)]
all_msgs = {h.hid: h.new_round(1) for h in hosp}
identities = {h.hid: h.identity_pub for h in hosp}
p0 = Participant(hosp[0]); bundle0 = p0.prepare(1, all_msgs, identities, N, T)
p1 = Participant(hosp[1])
try:
    p1.read_share(1, 0, bundle0[2], all_msgs, identities)  # hospital 1 reading the share for hospital 2
    raise AssertionError("hospital 1 decrypted a share addressed to hospital 2")
except InvalidTag:
    print("6. a share addressed to one hospital cannot be decrypted by another: PASS")

# 7b. One response per round, tested with real round data: the first request succeeds, a repeat of
#     the same request returns the same shares, and a request with a different survivor set is refused.
hosp7 = [Hospital(i) for i in range(N)]
msgs7 = {h.hid: h.new_round(9) for h in hosp7}
ids7 = {h.hid: h.identity_pub for h in hosp7}
parts7 = [Participant(h) for h in hosp7]
sent7 = {i: parts7[i].prepare(9, msgs7, ids7, N, T) for i in range(N)}
first = parts7[0].unmask(9, {0, 1, 2, 4}, {3}, msgs7, ids7, sent7)
again = parts7[0].unmask(9, {0, 1, 2, 4}, {3}, msgs7, ids7, sent7)
assert first == again, "repeated identical request must return the same shares"
try:
    parts7[0].unmask(9, {0, 1, 2}, {3, 4}, msgs7, ids7, sent7)
    raise AssertionError("second request with a different survivor set was accepted")
except RuntimeError:
    print("7b. one response per round: repeat returns same shares; different request refused: PASS")

# 7. Safety: the server refuses (by construction) to obtain both kinds of share for one hospital.
#    The harness asserts this on every run above; a direct check:
out, _ = run_round_with_dropouts(N, T, 2, updates, [3])
print("7. no hospital revealed both ways in the runs above: PASS")
print("All dropout recovery tests passed.")
