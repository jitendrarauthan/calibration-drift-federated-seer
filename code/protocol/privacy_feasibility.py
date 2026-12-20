"""
Feasibility of hospital-level Gaussian noise on the released sum.

Signal: the sum of K clipped updates has norm at most K*C.
Noise: N(0, sigma^2 C^2 I_D) has norm about sigma*C*sqrt(D).
The noise-to-signal ratio is therefore about sigma*sqrt(D)/K.
Noise is negligible only when K >= sigma*sqrt(D), i.e. the number of hospitals must grow with sigma and D.
"""
import math
from dp_accountant import epsilon_closed_form

D_FIXED, D_TUNED = 6369, 6113
T, DELTA = 100, 1e-5
print(f"Rounds T={T}, delta={DELTA}")
print(f"{'sigma':>6} {'epsilon':>9} {'noise/signal (K=4)':>20} {'hospitals needed (fixed)':>26} {'hospitals needed (tuned)':>26}")
for sigma in [0.5, 1.0, 2.0, 5.0, 8.0]:
    eps = epsilon_closed_form(sigma, T, DELTA)
    ratio = sigma * math.sqrt(D_FIXED) / 4
    need_fixed = math.ceil(sigma * math.sqrt(D_FIXED))
    need_tuned = math.ceil(sigma * math.sqrt(D_TUNED))
    print(f"{sigma:>6} {eps:>9.1f} {ratio:>20.1f} {need_fixed:>26} {need_tuned:>26}")
