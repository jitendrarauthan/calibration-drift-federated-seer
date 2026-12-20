"""
Headline temporal experiment run through the secure aggregation protocol (instead of plaintext averaging).

Same cohort, features, network, split (train 2004-2009, test 2010-2018) and seed as the paper's main run.
The only change is the aggregation step: each round's updates are combined by SecureAggregator (pairwise
masking) rather than by a plain average. The script then checks, row by row, that the secure predictions
match the saved plaintext predictions, and recomputes the headline metrics from the secure run.

Run in bahi_2026-10-20/scripts (copy this file there first):
  PLAIN_PRED=<path to the seed-42 temporal predictions CSV> caffeinate -i python3 run_temporal_secure.py 2>&1 | tee ../results/log_temporal_secure.txt
  (the seed-42 predictions CSV is the file from the temporal run, e.g. seer2000_2004to2018_temporal_..._seed42_preds.csv;
   find it with: find ~ -name "*temporal*preds.csv" 2>/dev/null)
Output: results/raw/temporal_secure_seed42.json and temporal_secure_seed42_preds.csv
"""
import os, json
import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq
from scipy.special import expit, logit
os.environ.setdefault("YEAR_MIN", "2004")
os.environ.setdefault("YEAR_MAX", "2018")
import fl as F
from config import RAW
from common_final import use_cross_entropy, prepare_fold, predict, weighted_metrics
from run_seer2000_sensitivity import build, TunedNet
from secure_aggregator import SecureAggregator
from secure_agg import SCALE

TRAIN = (2004, 2009)
TEST = (2010, 2018)
PLAIN_PRED = os.environ.get("PLAIN_PRED")
torch.manual_seed(42)

X, y, w, known, race, yrs, _ = build()
if yrs.min() < 2004 or yrs.max() > 2018:
    raise SystemExit("cohort years are not 2004-2018; stop and check the settings")
tr = np.where((yrs >= TRAIN[0]) & (yrs <= TRAIN[1]))[0]
te = np.where((yrs >= TEST[0]) & (yrs <= TEST[1]))[0]
parts, Xte, yte, wte, _, te_k = prepare_fold(X, y, w, known, tr, te, weighted=True)
d_in = X.shape[1]
use_cross_entropy()
F.ResMLP = (lambda: TunedNet(d_in))
F.LR = 5e-4
F.LOCAL_EPOCHS = 4
n_params = sum(p.numel() for p in TunedNet(d_in).parameters())
print(f"hospitals {len(parts)}, sizes {[len(p[1]) for p in parts]}, parameters {n_params}, test rows {len(yte)}", flush=True)

agg = SecureAggregator(len(parts), n_params)
_, g_sec, timing = F.run_federated(parts, Xte, yte, mode="he", aggregator=agg)
p_sec = predict(g_sec, Xte)

m = weighted_metrics(yte, p_sec, wte)

def citl(yy, pp, ww):
    lp = logit(np.clip(pp, 1e-9, 1 - 1e-9))
    return brentq(lambda c: np.sum(ww * (yy - expit(lp + c))), -5, 5)

yrs_te = yrs[te_k]
out = {"auc": m["auc"], "brier": m["brier"], "citl_overall": citl(yte, p_sec, wte), "citl_by_era": {}}
for lo, hi in [(2010, 2012), (2013, 2015), (2016, 2018)]:
    mk = (yrs_te >= lo) & (yrs_te <= hi)
    out["citl_by_era"][f"{lo}-{hi}"] = citl(yte[mk], p_sec[mk], wte[mk])
print("secure run:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items() if k != "citl_by_era"}, flush=True)
print("secure run by era:", {k: round(v, 3) for k, v in out["citl_by_era"].items()}, flush=True)

if PLAIN_PRED:
    plain = pd.read_csv(PLAIN_PRED)
    p_plain = plain["pred"].values.astype(float)
    if len(p_plain) != len(p_sec):
        raise SystemExit(f"row count differs: plaintext {len(p_plain)} vs secure {len(p_sec)}")
    d = np.abs(p_sec - p_plain)
    out["max_abs_risk_difference_vs_plaintext"] = float(d.max())
    out["mean_abs_risk_difference_vs_plaintext"] = float(d.mean())
    print(f"max |secure - plaintext| risk difference: {d.max():.3e}; mean {d.mean():.3e}", flush=True)
    print(f"rounding bound per round is {len(parts) * 0.5 / SCALE:.2e}; the final difference accumulates over rounds", flush=True)
else:
    print("PLAIN_PRED not set: comparison with the plaintext run skipped", flush=True)

(RAW / "temporal_secure_seed42.json").write_text(json.dumps(out, indent=2, default=float))
pd.DataFrame({"year": yrs_te, "y": yte, "w": wte, "pred": p_sec, "race": race[te_k]}).to_csv(
    RAW / "temporal_secure_seed42_preds.csv", index=False)
print("Wrote results/raw/temporal_secure_seed42.json and temporal_secure_seed42_preds.csv", flush=True)
