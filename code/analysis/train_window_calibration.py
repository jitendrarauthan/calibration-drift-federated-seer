"""
Calibration on the TRAINING window (2004-2009), in-sample, for the federated network and the two baselines.
Answers the review question: was the federated network's calibration offset already present before the
test period, or does it appear only on 2010-2018?

Run in bahi_2026-10-20/scripts (copy this file there first). Uses the same cohort, features, split and seed as the paper.
  caffeinate -i python3 train_window_calibration.py 2>&1 | tee ../results/log_train_window_calibration.txt
Output: results/raw/train_window_calibration.json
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

X, y, w, known, race, yrs, _ = build()
tr = np.where((yrs >= 2004) & (yrs <= 2009))[0]
te = np.where((yrs >= 2010) & (yrs <= 2018))[0]
parts, Xte, yte, wte, _, te_k = prepare_fold(X, y, w, known, tr, te, weighted=True)
d_in = X.shape[1]
Xc = np.concatenate([np.asarray(p[0]) for p in parts]); yc = np.concatenate([np.asarray(p[1]) for p in parts]); wc = np.concatenate([np.asarray(p[2]) for p in parts])
yrs_c = None  # training years are not carried by the partitions; use the index map below

def citl(yy, pp, ww):
    lp = logit(np.clip(pp, 1e-9, 1 - 1e-9))
    return brentq(lambda c: np.sum(ww * (yy - expit(lp + c))), -5, 5)

use_cross_entropy()
torch.manual_seed(42)
F.ResMLP = (lambda: TunedNet(d_in)); F.LR = 5e-4; F.LOCAL_EPOCHS = 4
_, g, _ = F.run_federated(parts, Xte, yte, mode="plain")
p_fed_tr = predict(g, Xc)

lr = LogisticRegression(C=1e6, max_iter=2000).fit(Xc, yc, sample_weight=wc)
p_lr_tr = lr.predict_proba(Xc)[:, 1]

out = {"n_train_known": int(len(yc)),
       "federated": {"citl": citl(yc, p_fed_tr, wc), "pred": float(np.sum(wc*p_fed_tr)/wc.sum()), "obs": float(np.sum(wc*yc)/wc.sum())},
       "logistic": {"citl": citl(yc, p_lr_tr, wc), "pred": float(np.sum(wc*p_lr_tr)/wc.sum()), "obs": float(np.sum(wc*yc)/wc.sum())}}
for k, v in out.items():
    if isinstance(v, dict):
        print(k, {a: round(b, 4) for a, b in v.items()}, flush=True)
    else:
        print(k, v, flush=True)
(RAW / "train_window_calibration.json").write_text(json.dumps(out, indent=2, default=float))
print("Wrote results/raw/train_window_calibration.json", flush=True)
