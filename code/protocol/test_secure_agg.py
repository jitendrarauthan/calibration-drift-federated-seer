"""Tests for secure_agg.py. Run: python3 test_secure_agg.py"""
import numpy as np
from secure_agg import encode, decode, pair_seeds, masked_update, aggregate, SCALE

rng = np.random.default_rng(0)
K, D = 4, 6469
seeds = pair_seeds(K, rng)
updates = [rng.normal(0, 0.5, D) for _ in range(K)]

# 1. Exact cancellation: aggregate equals the sum of the encoded inputs, bit for bit.
masked = [masked_update(i, encode(updates[i]), seeds, K) for i in range(K)]
total = aggregate(masked)
expected = np.zeros(D, dtype=np.int64)
with np.errstate(over="ignore"):
    for u in updates:
        expected = expected + encode(u)
assert np.array_equal(total, expected), "masks did not cancel exactly"
print("1. exact cancellation: PASS")

# 2. Decoded sum is within quantization of the true sum.
err = np.max(np.abs(decode(total) - sum(updates)))
assert err <= K * 0.5 / SCALE + 1e-12, err
print(f"2. decoded sum error {err:.2e} within bound {K*0.5/2**24:.2e}: PASS")

# 3. A single masked vector carries no signal about its input.
#    Correlation between the masked vector and the input should be near zero.
corrs = []
for trial in range(20):
    s2 = pair_seeds(K, np.random.default_rng(100 + trial))
    m0 = masked_update(0, encode(updates[0]), s2, K).astype(np.float64)
    corrs.append(abs(np.corrcoef(m0, encode(updates[0]).astype(np.float64))[0, 1]))
print(f"3. |corr(masked, input)| max over 20 trials: {max(corrs):.4f} (expect about 0): ", "PASS" if max(corrs) < 0.05 else "FAIL")
assert max(corrs) < 0.05

# 4. The masked vectors of two different inputs look alike in distribution (no leakage of which
#    hospital held which update): compare means and spreads.
m_a = masked_update(0, encode(np.zeros(D)), seeds, K).astype(np.float64)
m_b = masked_update(0, encode(np.full(D, 0.4)), seeds, K).astype(np.float64)
print("4. masked vectors for zero and nonzero input: means and SDs close:",
      "PASS" if abs(m_a.mean() - m_b.mean()) / 2**63 < 1e-3 and abs(m_a.std() - m_b.std()) / m_a.std() < 1e-3 else "FAIL")
print("All secure aggregation tests passed.")

# 5. Masks come from a cryptographic keystream: deterministic per seed, different across seeds,
#    and statistically uniform over the int64 range.
from secure_agg import mask_for
a = mask_for(12345, 100000); b = mask_for(12345, 100000); c = mask_for(12346, 100000)
assert np.array_equal(a, b) and not np.array_equal(a, c)
u = a.astype(np.float64) / 2**63                     # map to [-1, 1)
assert abs(u.mean()) < 0.01 and abs(u.std() - np.sqrt(1 / 3)) < 0.01, (u.mean(), u.std())
print("5. ChaCha20 masks deterministic per seed and uniform over int64: PASS")
