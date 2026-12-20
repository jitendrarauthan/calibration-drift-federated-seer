"""Tests for final_protocol.py. Run: python3 test_final_protocol.py"""
import numpy as np
from key_exchange import Hospital
from final_protocol import SecureRound, RoundAborted, K_MIN
from secure_agg import SCALE

rng = np.random.default_rng(3)
hosp = [Hospital(i) for i in range(4)]
proto = SecureRound(hosp)
ups = {i: rng.normal(0, 0.3, 6113) for i in range(4)}

# 1. Full participation returns the plain sum within rounding.
out = proto.run(1, ups, reporting={0, 1, 2, 3})
assert np.max(np.abs(out - sum(ups.values()))) <= 4 * 0.5 / SCALE + 1e-12
print("1. full round returns the plain sum within rounding: PASS")

# 2. Fewer than K_MIN reporters is aborted (a participant could otherwise recover another's update).
try:
    proto.run(2, ups, reporting={0, 1})
    raise AssertionError("round with two hospitals was not aborted")
except RoundAborted:
    print(f"2. round with fewer than {K_MIN} reporters is aborted: PASS")

# 3. A registered hospital that does not report aborts the round (no dropout recovery).
try:
    proto.run(3, ups, reporting={0, 1, 2})
    raise AssertionError("missing hospital did not abort the round")
except RoundAborted:
    print("3. missing registered hospital aborts the round: PASS")

# 4. Consecutive rounds use independent seeds, so the same inputs give different masked messages.
from secure_agg import masked_update
from key_exchange import run_round
s1 = run_round(hosp, 4); s2 = run_round(hosp, 5)
m1 = masked_update(0, encode_zero := np.zeros(6113, dtype=np.int64), s1, 4)
m2 = masked_update(0, np.zeros(6113, dtype=np.int64), s2, 4)
assert not np.array_equal(m1, m2)
print("4. masked messages differ across rounds for identical inputs: PASS")

print("All final protocol tests passed.")
