"""
End-to-end check: authenticated key exchange seeds drive pairwise masking; the server recovers the
exact sum of the encoded updates. Run: python3 test_end_to_end_protocol.py
"""
import numpy as np
from key_exchange import Hospital, run_round
from secure_agg import encode, decode, masked_update, aggregate, SCALE

K, D = 4, 6469
hosp = [Hospital(i) for i in range(K)]
rng = np.random.default_rng(1)
for rnd in range(1, 4):
    seeds = run_round(hosp, rnd)                              # authenticated per-round seeds
    updates = [rng.normal(0, 0.5, D) for _ in range(K)]      # stand-in for clipped, weighted updates
    masked = [masked_update(i, encode(updates[i]), seeds, K) for i in range(K)]
    total = aggregate(masked)
    expected = sum(encode(u) for u in updates)
    assert np.array_equal(total, expected), f"round {rnd}: masks did not cancel"
    err = np.max(np.abs(decode(total) - sum(updates)))
    assert err <= K * 0.5 / SCALE + 1e-12
    print(f"round {rnd}: exact cancellation PASS, decoded error {err:.2e}")
print("End-to-end protocol test passed.")
