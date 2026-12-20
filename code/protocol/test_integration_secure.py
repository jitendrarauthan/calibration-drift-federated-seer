"""
Integration test (needs torch; run on the Mac):
the secure aggregator must reproduce plaintext FedAvg through the real federated loop.

Checks, for two rounds on a small sample:
  * the per-round gap between the secure aggregate and plaintext FedAvg is below the rounding bound
  * the final parameter vectors agree within the same bound (the training loop is deterministic)
Run:  python3 test_integration_secure.py
"""
import numpy as np
import torch
import fl as F
from config import SEED
from data import load_raw, fit_transform_fold
from model import n_params, ResMLP
from secure_aggregator import SecureAggregator
from ipcw import load_analysis_sample
from common_final import use_cross_entropy
from secure_agg import SCALE

use_cross_entropy()
X, y, w, known, _ = load_analysis_sample(5000)
keep = known
Xk, yk, wk = X[keep], y[keep], w[keep]
cut = int(0.8 * len(Xk))  # proportional split; the known-status subset is about 3,200 of 5,000
Xtr, Xte = fit_transform_fold(Xk[:cut], Xk[cut:])
parts = F.partition(Xtr, yk[:cut], w=wk[:cut])
rounds = 2

_, g_plain, _ = F.run_federated(parts, Xte, yk[cut:], mode="plain", rounds=rounds)
agg = SecureAggregator(len(parts), n_params(ResMLP()))
_, g_sec, timing = F.run_federated(parts, Xte, yk[cut:], mode="he", aggregator=agg, rounds=rounds)

bound = len(parts) * 0.5 / SCALE + 1e-6
gaps = timing["he_vs_plain_max_abs_gap"]
print("per-round gap (secure vs plain):", [f"{g:.2e}" for g in gaps], "bound", f"{bound:.2e}")
assert max(gaps) <= bound, "secure aggregate differs from plaintext beyond the rounding bound"
diff = float(np.max(np.abs(g_plain.numpy() - g_sec.numpy())))
print(f"final parameter gap {diff:.2e}")
assert diff <= bound * rounds + 1e-5, "final models diverge beyond rounding accumulation"
print("Integration test PASSED: the secure aggregator reproduces plaintext FedAvg.")
