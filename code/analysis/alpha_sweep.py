"""
Dose-response for hospital heterogeneity. Runs the federated network (four hospitals, same cohort, features,
seed and training settings as the paper) for one Dirichlet concentration ALPHA, and reports:
  - the training-window (2004-2009, in-sample) calibration-in-the-large, and
  - the test-window (2010-2018) calibration-in-the-large overall and by era,
  - the hospital event rates the split produces.
Smaller ALPHA = more heterogeneous hospitals. ALPHA = 1e6 is effectively IID.

Run one value per command, in bahi_2026-10-20/scripts:
  ALPHA=0.5 caffeinate -i python3 alpha_sweep.py 2>&1 | tee ../results/log_alpha_0.5.txt
  ALPHA=10 caffeinate -i python3 alpha_sweep.py 2>&1 | tee ../results/log_alpha_10.txt
Already available: ALPHA=2 (paper, seed 42) and ALPHA=1e6 (diagnose_base_rate.py, MODE=iid).
Each run takes about an hour. Output: results/raw/alpha_<ALPHA>.json
"""
import os, json, functools
import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import expit, logit
os.environ.setdefault("YEAR_MIN", "2004")
os.environ.setdefault("YEAR_MAX", "2018")
import fl as F
from config import RAW
from common_final import use_cross_entropy, prepare_fold, predict
from run_seer2000_sensitivity import build, TunedNet

ALPHA = float(os.environ["ALPHA"])
X, y, w, known, race, yrs, _ = build()
if yrs.min() < 2004 or yrs.max() > 2018:
    raise SystemExit("cohort years are not 2004-2018; stop and check the settings")
tr = np.where((yrs >= 2004) & (yrs <= 2009))[0]
te = np.where((yrs >= 2010) & (yrs <= 2018))[0]

orig = F.partition
F.partition = functools.partial(orig, alpha=ALPHA)
parts, Xte, yte, wte, _, te_k = prepare_fold(X, y, w, known, tr, te, weighted=True)
F.partition = orig
if len(parts) != 4:
    raise SystemExit(f"expected 4 hospitals, got {len(parts)}; the partition override did not apply")

rates = [float(np.sum(p[2] * p[1]) / np.sum(p[2])) for p in parts]
sizes = [len(p[1]) for p in parts]
print(f"ALPHA={ALPHA}  sizes={sizes}  event rates={[round(r, 4) for r in rates]}", flush=True)

def citl(yy, pp, ww):
    lp = logit(np.clip(pp, 1e-9, 1 - 1e-9))
    return brentq(lambda c: np.sum(ww * (yy - expit(lp + c))), -5, 5)

Xc = np.concatenate([np.asarray(p[0]) for p in parts])
yc = np.concatenate([np.asarray(p[1]) for p in parts]).astype(float)
wc = np.concatenate([np.asarray(p[2]) for p in parts]).astype(float)

use_cross_entropy()
torch.manual_seed(42)
F.ResMLP = (lambda: TunedNet(X.shape[1])); F.LR = 5e-4; F.LOCAL_EPOCHS = 4
_, g, _ = F.run_federated(parts, Xte, yte, mode="plain")

p_tr = predict(g, Xc)
p_te = predict(g, Xte)
yrs_te = yrs[te_k]
out = {"alpha": ALPHA, "sizes": sizes, "hospital_rates": rates,
       "training_citl": citl(yc, p_tr, wc),
       "training_pred": float(np.sum(wc * p_tr) / wc.sum()), "training_obs": float(np.sum(wc * yc) / wc.sum()),
       "test_citl": citl(yte, p_te, wte), "test_citl_by_era": {}}
for lo, hi in [(2010, 2012), (2013, 2015), (2016, 2018)]:
    mk = (yrs_te >= lo) & (yrs_te <= hi)
    out["test_citl_by_era"][f"{lo}-{hi}"] = citl(yte[mk], p_te[mk], wte[mk])
print(f"training CITL {out['training_citl']:+.4f} (pred {100*out['training_pred']:.2f}% vs obs {100*out['training_obs']:.2f}%)", flush=True)
print(f"test CITL {out['test_citl']:+.4f}; by era {({k: round(v, 3) for k, v in out['test_citl_by_era'].items()})}", flush=True)
(RAW / f"alpha_{ALPHA:g}.json").write_text(json.dumps(out, indent=2, default=float))
print(f"Wrote results/raw/alpha_{ALPHA:g}.json", flush=True)
