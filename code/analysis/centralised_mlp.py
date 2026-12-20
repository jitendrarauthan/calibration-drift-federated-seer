"""
Centralised residual network: the same network, inputs and temporal split as the federated model, but with
all training data in one place (one 'hospital'). This isolates the effect of federation from the effect of
architecture. Uses the functions of run_seer2000_sensitivity.py in the same folder.

Run in bahi_2026-10-20/scripts (defaults match the paper: train 2004-2009, test 2010-2018, all 13 inputs):
  TRAIN_MIN=2004 TRAIN_MAX=2009 TEST_MIN=2010 TEST_MAX=2018 YEAR_MIN=2004 YEAR_MAX=2018 \
      caffeinate -i python3 centralised_mlp.py 2>&1 | tee ../results/log_centralised_mlp.txt
Output: results/raw/centralised_mlp_preds.csv and centralised_mlp.json
"""
import os, json
import numpy as np
import pandas as pd
import fl as F
from config import RAW
from common_final import use_cross_entropy, prepare_fold, predict, weighted_metrics
from run_seer2000_sensitivity import build, TunedNet

TRAIN = (int(os.environ.get("TRAIN_MIN", "2004")), int(os.environ.get("TRAIN_MAX", "2009")))
TEST = (int(os.environ.get("TEST_MIN", "2010")), int(os.environ.get("TEST_MAX", "2018")))

X, y, w, known, race, yrs, (ymin, ymax) = build()
tr = np.where((yrs >= TRAIN[0]) & (yrs <= TRAIN[1]))[0]
te = np.where((yrs >= TEST[0]) & (yrs <= TEST[1]))[0]
parts, Xte, yte, wte, _, te_k = prepare_fold(X, y, w, known, tr, te, weighted=True)

# Merge the simulated-hospital partitions into one centralised training set
if not (isinstance(parts, list) and len(parts) > 0 and isinstance(parts[0], (tuple, list)) and len(parts[0]) == 3):
    raise SystemExit(f"Unexpected partition format: type(parts)={type(parts)}, type(parts[0])={type(parts[0])}. "
                     "Send me this message and I will adjust the script.")
Xc = np.concatenate([np.asarray(p[0]) for p in parts])
yc = np.concatenate([np.asarray(p[1]) for p in parts])
wc = np.concatenate([np.asarray(p[2]) for p in parts])
central = [(Xc, yc, wc)]
print(f"centralised training rows: {len(yc)}; test rows: {len(yte)}", flush=True)

use_cross_entropy()
d_in = X.shape[1]
F.ResMLP = (lambda: TunedNet(d_in))
F.LR = 5e-4
LOCAL_EPOCHS = int(os.environ.get("LOCAL_EPOCHS", "4"))
F.LOCAL_EPOCHS = LOCAL_EPOCHS
TAG = os.environ.get("OUT_TAG", "")
_, g, _ = F.run_federated(central, Xte, yte, mode="plain")
p = predict(g, Xte)

m = weighted_metrics(yte, p, wte)
print("centralised overall:", m, flush=True)
pd.DataFrame({"year": yrs[te_k], "y": yte, "w": wte, "pred": p, "race": race[te_k],
              "grade_missing": X[te_k, 7]}).to_csv(RAW / f"centralised_mlp{TAG}_preds.csv", index=False)
(RAW / f"centralised_mlp{TAG}.json").write_text(json.dumps({"overall": m, "inputs": d_in,
    "training_rows": int(len(yc)), "test_rows": int(len(yte)), "local_epochs": LOCAL_EPOCHS}, indent=2, default=float))
print(f"Wrote results/raw/centralised_mlp{TAG}_preds.csv and centralised_mlp{TAG}.json", flush=True)
