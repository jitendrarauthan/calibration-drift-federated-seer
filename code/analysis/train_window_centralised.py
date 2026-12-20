"""
Training-window calibration for the CENTRALISED network (in-sample, 2004-2009), in two training settings:
  cen4: one client, 4 local epochs per round (the centralised run used in the paper, 400 epochs in total)
  cen1: one client, 1 local epoch per round (matches each hospital's optimiser steps, 100 epochs in total)
The federated training-window value (+0.101) is already in results/raw/train_window_calibration.json.

Question answered: does the centralised network also under-predict on the data it was trained on?
  - If yes, the training-window offset comes from the network and schedule, not from federation.
  - If no, the offset is specific to federated training.

Run in bahi_2026-10-20/scripts (copy this file there first):
  RUNS=cen4,cen1 caffeinate -i python3 train_window_centralised.py 2>&1 | tee ../results/log_train_window_centralised.txt
About 1 hour per run. Output: results/raw/train_window_centralised.json
"""
import os, json
import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
os.environ.setdefault("YEAR_MIN", "2004")
os.environ.setdefault("YEAR_MAX", "2018")
import fl as F
from config import RAW
from common_final import use_cross_entropy, prepare_fold, predict
from run_seer2000_sensitivity import build, TunedNet

RUNS = [r.strip() for r in os.environ.get("RUNS", "cen4,cen1").split(",") if r.strip()]
SETTINGS = {"cen4": 4, "cen1": 1}

X, y, w, known, race, yrs, _ = build()
if yrs.min() < 2004 or yrs.max() > 2018:
    raise SystemExit("cohort years are not 2004-2018; stop and check the settings")
tr = np.where((yrs >= 2004) & (yrs <= 2009))[0]
te = np.where((yrs >= 2010) & (yrs <= 2018))[0]
parts, Xte, yte, wte, _, te_k = prepare_fold(X, y, w, known, tr, te, weighted=True)
d_in = X.shape[1]
Xc = np.concatenate([np.asarray(p[0]) for p in parts])
yc = np.concatenate([np.asarray(p[1]) for p in parts])
wc = np.concatenate([np.asarray(p[2]) for p in parts])
print(f"training rows (known, 2004-2009): {len(yc)}", flush=True)

def citl(yy, pp, ww):
    lp = logit(np.clip(pp, 1e-9, 1 - 1e-9))
    return brentq(lambda c: np.sum(ww * (yy - expit(lp + c))), -5, 5)

use_cross_entropy()
out = {}
for name in RUNS:
    if name not in SETTINGS:
        raise SystemExit(f"unknown run {name}; use cen4 or cen1")
    torch.manual_seed(42)
    F.ResMLP = (lambda: TunedNet(d_in))
    F.LR = 5e-4
    F.LOCAL_EPOCHS = SETTINGS[name]
    _, g, _ = F.run_federated([(Xc, yc, wc)], Xte, yte, mode="plain")
    p_tr = predict(g, Xc)
    out[name] = {"local_epochs_per_round": SETTINGS[name],
                 "citl": citl(yc, p_tr, wc),
                 "pred": float(np.sum(wc * p_tr) / wc.sum()),
                 "obs": float(np.sum(wc * yc) / wc.sum())}
    print(name, {k: round(v, 4) for k, v in out[name].items() if k != "local_epochs_per_round"}, flush=True)

(RAW / "train_window_centralised.json").write_text(json.dumps(out, indent=2, default=float))
print("Wrote results/raw/train_window_centralised.json", flush=True)
