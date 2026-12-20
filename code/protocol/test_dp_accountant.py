"""Check the closed form against a numerical minimisation. Run: python3 test_dp_accountant.py"""
from dp_accountant import epsilon_closed_form, epsilon_numeric
for sigma in [1.0, 2.0, 5.0]:
    c, n = epsilon_closed_form(sigma, 100, 1e-5), epsilon_numeric(sigma, 100, 1e-5)
    assert abs(c - n) / c < 0.01, (sigma, c, n)
print("closed form matches numerical minimisation within 1%: PASS")
