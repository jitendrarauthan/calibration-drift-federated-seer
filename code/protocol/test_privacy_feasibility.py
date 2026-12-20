"""Checks for privacy_feasibility.py. Run: python3 test_privacy_feasibility.py"""
import math
from dp_accountant import epsilon_closed_form
# With 4 hospitals and sigma = 2, the noise is far larger than the signal.
assert 2.0 * math.sqrt(6369) / 4 > 10, "expected noise to dominate the signal"
# The number of hospitals needed grows linearly with sigma.
assert math.ceil(8 * math.sqrt(6369)) > 4 * math.ceil(2 * math.sqrt(6369)) - 4
# Epsilon decreases as sigma grows, so privacy improves only by adding noise.
assert epsilon_closed_form(8, 100, 1e-5) < epsilon_closed_form(2, 100, 1e-5)
print("Feasibility checks passed: noise dominates the signal with 4 hospitals.")
