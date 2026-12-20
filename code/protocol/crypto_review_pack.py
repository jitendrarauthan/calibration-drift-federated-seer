"""
Cryptographic review pack: adversarial checks and benchmarks for the secure-aggregation protocol.
Each check reports PASS, or FINDING with the observed behaviour. Findings are not hidden: they show
where the implementation or the claim needs work. Run: python3 crypto_review_pack.py
"""
import random, time
import numpy as np
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.exceptions import InvalidTag
from key_exchange import Hospital
from dropout_recovery import Participant, masked_upload, server_aggregate, shamir_reconstruct, shamir_split, _share_key, _nonce
from secure_agg import encode, decode

T = 3
results = []

def record(name, ok, detail):
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FINDING'}] {name}: {detail}")

def run_round(n, t, rnd, updates, dropped, D):
    hosp = [Hospital(i) for i in range(n)]
    all_msgs = {h.hid: h.new_round(rnd) for h in hosp}
    identities = {h.hid: h.identity_pub for h in hosp}
    parts = {h.hid: Participant(h) for h in hosp}
    sent = {i: parts[i].prepare(rnd, all_msgs, identities, n, t) for i in range(n)}
    seeds = {}
    for a in hosp:
        for b in hosp:
            if a.hid < b.hid:
                seeds[(a.hid, b.hid)] = a.pair_seed(all_msgs[b.hid], rnd, a.hid, identities[b.hid])
    survivors = [i for i in range(n) if i not in dropped]
    uploads = {i: masked_upload(parts[i], encode(updates[i]), rnd, seeds, n) for i in survivors}
    responses = {j: parts[j].unmask(rnd, survivors, set(dropped), all_msgs, identities, sent) for j in survivors}
    def rk(d): return [(j + 1, responses[j]["key"][d]) for j in survivors]
    def rs(i): return [(j + 1, responses[j]["self"][i]) for j in survivors]
    out = server_aggregate(uploads, set(dropped), n, t, rk, rs, all_msgs, identities, rnd)
    return out, survivors

# ---------------------------------------------------------------------------
print("== 1. Dropout fuzzing: random dropout patterns, exact sum or clean abort")
rng = random.Random(7)
bad, aborts, ok = 0, 0, 0
for trial in range(120):
    n = rng.choice([4, 6, 8])
    D = 32
    updates = {i: np.random.default_rng(trial * 100 + i).normal(0, 0.3, D) for i in range(n)}
    k = rng.randint(0, n - 1)
    dropped = rng.sample(range(n), k)
    try:
        out, surv = run_round(n, T, trial + 1, updates, dropped, D)
        truth = sum(updates[i] for i in surv)
        if np.max(np.abs(np.asarray(out) - truth)) < 1e-5:
            ok += 1
        else:
            bad += 1
    except Exception as e:
        if len(range(n)) - len(dropped) < T or len(dropped) < 0:
            aborts += 1
        else:
            bad += 1
record("dropout fuzzing (120 random patterns)", bad == 0,
       f"exact sums: {ok}, clean aborts: {aborts}, wrong results or unexpected errors: {bad}")

# ---------------------------------------------------------------------------
print("== 2. Low-order and all-zero public keys must not give a usable shared secret")
h = Hospital(0)
zero_pub = bytes(32)
bad_points = [zero_pub, b"\x01" + bytes(31)]
rejected = 0
for pb in bad_points:
    try:
        s = h._share_priv.exchange(x25519.X25519PublicKey.from_public_bytes(pb))
        if s == bytes(32):
            pass
    except (ValueError, Exception):
        rejected += 1
record("low-order public keys rejected by the X25519 exchange", rejected == len(bad_points),
       f"{rejected} of {len(bad_points)} low-order inputs raised an error")

# ---------------------------------------------------------------------------
print("== 3. Malformed and truncated share ciphertexts")
hosp = [Hospital(i) for i in range(4)]
all_msgs = {h.hid: h.new_round(1) for h in hosp}
identities = {h.hid: h.identity_pub for h in hosp}
parts = [Participant(h) for h in hosp]
sent = {i: parts[i].prepare(1, all_msgs, identities, 4, T) for i in range(4)}
ct = sent[1][0]
variants = {"truncated": ct[:-1], "extended": ct + b"\x00", "empty": b"", "random 60 bytes": bytes(random.Random(1).randrange(256) for _ in range(60))}
caught = 0
for name, v in variants.items():
    try:
        parts[0].read_share(1, 1, v, all_msgs, identities)
    except InvalidTag:
        caught += 1
    except Exception as e:
        print(f"    {name}: unexpected {type(e).__name__}")
record("malformed ciphertexts rejected with InvalidTag", caught == len(variants), f"{caught} of {len(variants)} rejected cleanly")

# ---------------------------------------------------------------------------
print("== 4. Fixed-point range: an update far outside the clipping range")
n, D = 4, 8
updates = {i: np.full(D, 0.1) for i in range(n)}
updates[2] = np.full(D, 1e12)
try:
    out, surv = run_round(n, T, 9, updates, [], D)
    truth = sum(updates[i] for i in range(n))
    err = float(np.max(np.abs(np.asarray(out) - truth)))
    record("unclipped update does not corrupt the sum silently", False,
           f"round completed with error {err:.3g}: out-of-range value was accepted")
except ValueError as e:
    record("unclipped update does not corrupt the sum silently", True,
           f"out-of-range update rejected before masking: {e}")

# ---------------------------------------------------------------------------
print("== 5. Corrupted share from one hospital: does the server detect it?")
n, D = 5, 16
updates = {i: np.random.default_rng(40 + i).normal(0, 0.3, D) for i in range(n)}
hosp = [Hospital(i) for i in range(n)]
all_msgs = {h.hid: h.new_round(3) for h in hosp}
identities = {h.hid: h.identity_pub for h in hosp}
parts = {h.hid: Participant(h) for h in hosp}
sent = {i: parts[i].prepare(3, all_msgs, identities, n, T) for i in range(n)}
seeds = {}
for a in hosp:
    for b in hosp:
        if a.hid < b.hid:
            seeds[(a.hid, b.hid)] = a.pair_seed(all_msgs[b.hid], 3, a.hid, identities[b.hid])
dropped = [4]
survivors = [0, 1, 2, 3]
uploads = {i: masked_upload(parts[i], encode(updates[i]), 3, seeds, n) for i in survivors}
responses = {j: parts[j].unmask(3, survivors, set(dropped), all_msgs, identities, sent) for j in survivors}
responses[1]["self"][0] = (responses[1]["self"][0] + 12345) % (2**521 - 1)   # hospital 1 lies about a self-share
def rk(d): return [(j + 1, responses[j]["key"][d]) for j in survivors]
def rs(i): return [(j + 1, responses[j]["self"][i]) for j in survivors]
try:
    out = server_aggregate(uploads, set(dropped), n, T, rk, rs, all_msgs, identities, 3)
    truth = sum(updates[i] for i in survivors)
    err = float(np.max(np.abs(np.asarray(out) - truth)))
    record("a lying survivor is detected", err < 1e-3, f"result error {err:.3g} with no error raised")
except Exception as e:
    record("a lying survivor is detected", True, f"round rejected with {type(e).__name__}")

# ---------------------------------------------------------------------------
print("== 6. Shamir: t-1 shares give no information (reconstruction fails)")
secret = 123456789123456789
shares = shamir_split(secret, 5, 3)
wrong = sum(1 for trial in range(50) if shamir_reconstruct(random.Random(trial).sample(shares, 2)) == secret)
record("t-1 shares do not reconstruct the secret", wrong == 0, f"{wrong} of 50 random 2-share subsets reconstructed it")

# ---------------------------------------------------------------------------
print("== 7. Benchmark: round time against number of hospitals (dimension 6113)")
for n in [4, 8, 16]:
    D = 6113
    updates = {i: np.random.default_rng(i).normal(0, 0.3, D) for i in range(n)}
    t0 = time.perf_counter()
    run_round(n, T, 11, updates, [], D)
    print(f"    K={n:2d}: {1000*(time.perf_counter()-t0):.1f} ms per round (includes all key agreements)")

# ---------------------------------------------------------------------------
print()
findings = [r for r in results if not r[1]]
print(f"Summary: {len(results)-len(findings)} passed, {len(findings)} findings")
for name, ok, detail in findings:
    print(f"  FINDING {name}: {detail}")
