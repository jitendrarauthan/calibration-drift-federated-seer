"""
Aggregation-weighting test. Same partition, seed, cohort, features, network and local training as the paper's
federated run (taken from fl.py); the only difference is the averaging weight of each hospital.

  AGG=size    : weights nk / n_total, where nk is the hospital's summed IPCW weight (the paper's rule).
                This is the CONTROL: it should reproduce the paper's training offset (about +0.10) and
                test calibration (about -0.11, seed 42).
  AGG=uniform : equal weight 1/K for every hospital.

Prediction (made before running, from the hospital event rates alone):
  uniform averaging over-predicts on the training window (roughly 14-17% against 13.1% observed, offset
  about -0.1 to -0.3), because the uniform mean of log-odds is higher than the size-weighted mean.
  If that is what you see, the aggregation rule is the cause of the offset's direction.

Run in bahi_2026-10-20/scripts (copy this file there first):
  AGG=size    caffeinate -i python3 aggregation_test.py 2>&1 | tee ../results/log_agg_size.txt
  AGG=uniform caffeinate -i python3 aggregation_test.py 2>&1 | tee ../results/log_agg_uniform.txt
Each run takes about an hour. Output: results/raw/aggregation_<AGG>.json
"""
import os, json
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

AGG = os.environ.get("AGG", "size")
if AGG not in ("size", "uniform"):
    raise SystemExit("AGG must be size or uniform")

X, y, w, known, race, yrs, _ = build()
if yrs.min() < 2004 or yrs.max() > 2018:
    raise SystemExit("cohort years are not 2004-2018; stop and check the settings")
tr = np.where((yrs >= 2004) & (yrs <= 2009))[0]
te = np.where((yrs >= 2010) & (yrs <= 2018))[0]
parts, Xte, yte, wte, _, te_k = prepare_fold(X, y, w, known, tr, te, weighted=True)
if len(parts) != 4:
    raise SystemExit(f"expected 4 hospitals, got {len(parts)}")

use_cross_entropy()
F.ResMLP = (lambda: TunedNet(X.shape[1]))
F.LR = 5e-4
F.LOCAL_EPOCHS = 4

# Same starting point and loop as fl.run_federated; only the averaging weights differ.
torch.manual_seed(F.SEED)
global_v = F.flat_params(F.ResMLP()).clone()
sizes = [float(np.sum(p[2])) for p in parts]
n_total = sum(sizes)
K = len(parts)
weights = [s / n_total for s in sizes] if AGG == "size" else [1.0 / K] * K
print(f"AGG={AGG}  hospital weights={[round(v, 4) for v in weights]}", flush=True)

for r in range(1, F.ROUNDS + 1):
    contribs = []
    for part, wk in zip(parts, weights):
        m = F.ResMLP()
        F.load_flat(m, global_v)
        F.local_train(m, part[0], part[1], seed=F.SEED + r, w=part[2])
        contribs.append(wk * F.flat_params(m))
    global_v = torch.stack(contribs).sum(dim=0)
    if r % 20 == 0:
        print(f"round {r} done", flush=True)

Xc = np.concatenate([np.asarray(p[0]) for p in parts])
yc = np.concatenate([np.asarray(p[1]) for p in parts]).astype(float)
wc = np.concatenate([np.asarray(p[2]) for p in parts]).astype(float)
p_tr = predict(global_v, Xc)
p_te = predict(global_v, Xte)
yrs_te = yrs[te_k]

def citl(yy, pp, ww):
    lp = logit(np.clip(pp, 1e-9, 1 - 1e-9))
    return brentq(lambda c: np.sum(ww * (yy - expit(lp + c))), -5, 5)

out = {"agg": AGG, "weights": weights,
       "training_citl": citl(yc, p_tr, wc),
       "training_pred": float(np.sum(wc * p_tr) / wc.sum()), "training_obs": float(np.sum(wc * yc) / wc.sum()),
       "test_citl": citl(yte, p_te, wte), "test_citl_by_era": {}}
for lo, hi in [(2010, 2012), (2013, 2015), (2016, 2018)]:
    mk = (yrs_te >= lo) & (yrs_te <= hi)
    out["test_citl_by_era"][f"{lo}-{hi}"] = citl(yte[mk], p_te[mk], wte[mk])
print(f"training CITL {out['training_citl']:+.4f} (pred {100*out['training_pred']:.2f}% vs obs {100*out['training_obs']:.2f}%)", flush=True)
print(f"test CITL {out['test_citl']:+.4f}; by era {({k: round(v, 3) for k, v in out['test_citl_by_era'].items()})}", flush=True)
if AGG == "size":
    print("control: the paper's run gives training about +0.10 and test about -0.11 (seed 42). Check the values above.", flush=True)
(RAW / f"aggregation_{AGG}.json").write_text(json.dumps(out, indent=2, default=float))
print(f"Wrote results/raw/aggregation_{AGG}.json", flush=True)
