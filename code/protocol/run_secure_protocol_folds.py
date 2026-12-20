"""
Five-fold run of the final protocol (secure aggregation, no added noise) on the real cohort.

Compares, per fold, plaintext FedAvg with the secure-aggregation protocol under the same protocol
settings (IPCW weights, weighted cross-entropy, fixed architecture, 100 rounds).
Reports paired differences across folds. Expected: differences below rounding, since masking is exact.

Requires torch and the federated code: run on the Mac, in the bahi_2026-10-20/scripts folder.
Output: results/raw/final_secure_protocol_seed42.json
Run:  CV_SEED=42 python3 run_secure_protocol_folds.py   (about 2 to 3 hours on an M4)
"""
import os
import numpy as np
import fl as F
from config import N_SAMPLE, RAW
from model import n_params, ResMLP
from common_final import (use_cross_entropy, load_sample, fold_indices, prepare_fold,
                          predict, weighted_metrics, paired_test, save)
from secure_aggregator import SecureAggregator

CV_SEED = int(os.environ.get("CV_SEED", 42))
use_cross_entropy()
X, y, w, known, info = load_sample(N_SAMPLE)
rows = []
for fold, (tr, te) in enumerate(fold_indices(y, known, CV_SEED)):
    parts, Xte, yte, wte, _, _ = prepare_fold(X, y, w, known, tr, te, weighted=True)
    _, g_plain, _ = F.run_federated(parts, Xte, yte, mode="plain")
    agg = SecureAggregator(len(parts), n_params(ResMLP()))
    _, g_sec, timing = F.run_federated(parts, Xte, yte, mode="he", aggregator=agg)
    p_plain, p_sec = predict(g_plain, Xte), predict(g_sec, Xte)
    row = {
        "fold": fold + 1,
        "plain": weighted_metrics(yte, p_plain, wte),
        "secure": weighted_metrics(yte, p_sec, wte),
        "max_round_gap": float(max(timing["he_vs_plain_max_abs_gap"])),
        "max_final_parameter_gap": float(np.max(np.abs(g_plain.numpy() - g_sec.numpy()))),
        "max_predicted_risk_gap": float(np.max(np.abs(p_plain - p_sec))),
    }
    rows.append(row)
    print(row, flush=True)

summary = {m: paired_test([r["plain"][m] for r in rows], [r["secure"][m] for r in rows])
           for m in ["auc", "pr_auc", "brier"]}
save(f"final_secure_protocol_seed{CV_SEED}.json", {
    "protocol": "secure aggregation (authenticated key exchange + pairwise masking), no added noise",
    "cv_seed": CV_SEED, "folds": rows, "paired_plain_minus_secure": summary})
