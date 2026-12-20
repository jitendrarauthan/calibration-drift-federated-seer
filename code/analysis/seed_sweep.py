"""
Seed sweep for the federated network and the matched-budget centralised network (temporal split).

Varies the three sources of randomness that the code uses:
  1. the Dirichlet split of training data into hospitals (fl.partition, default seed bound at import);
  2. the torch initialisation and training generator (fl.SEED, torch.manual_seed);
  3. the per-hospital training seeds (fl.local_train uses fl.SEED + round).
It also checks that the hospital split actually differs between seeds, so a sweep cannot silently
repeat the same run.

Run in bahi_2026-10-20/scripts (copy this file there first):
  MODE=federated SEEDS=43,44,45 caffeinate -i python3 seed_sweep.py 2>&1 | tee ../results/log_seed_fed.txt
  MODE=centralised LOCAL_EPOCHS=1 SEEDS=43,44,45 caffeinate -i python3 seed_sweep.py 2>&1 | tee ../results/log_seed_cen.txt
Each seed writes results/raw/seed_<MODE>_<seed>.json and _preds.csv. Seed 42 is the paper's main run.
"""
import os, json, functools
import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq
from scipy.special import expit, logit
# The paper's cohort is diagnoses 2004-2018. Set these before build() reads them.
os.environ.setdefault("YEAR_MIN", "2004")
os.environ.setdefault("YEAR_MAX", "2018")
import fl as F
from config import RAW
from common_final import use_cross_entropy, prepare_fold, predict, weighted_metrics
from run_seer2000_sensitivity import build, TunedNet

MODE = os.environ.get("MODE", "federated")
TAG = os.environ.get("TAG", "")          # e.g. _nosub for the eight-feature run, _grade for the grade audit
DROP = os.environ.get("DROP_SUBTYPE", "")  # recorded in the output so runs cannot be mixed up
SEEDS = [int(x) for x in os.environ.get("SEEDS", "43,44,45").split(",")]
LOCAL_EPOCHS = int(os.environ.get("LOCAL_EPOCHS", "4" if MODE == "federated" else "1"))
TRAIN = (int(os.environ.get("TRAIN_MIN", "2004")), int(os.environ.get("TRAIN_MAX", "2009")))
TEST = (int(os.environ.get("TEST_MIN", "2010")), int(os.environ.get("TEST_MAX", "2018")))

X, y, w, known, race, yrs, _ = build()
if yrs.min() < 2004 or yrs.max() > 2018:
    raise SystemExit(f"cohort years {yrs.min()}-{yrs.max()} are not 2004-2018; stop and check the settings")
print(f"cohort years {int(yrs.min())}-{int(yrs.max())}, rows {len(yrs)}", flush=True)
tr = np.where((yrs >= TRAIN[0]) & (yrs <= TRAIN[1]))[0]
te = np.where((yrs >= TEST[0]) & (yrs <= TEST[1]))[0]
orig_partition = F.partition
use_cross_entropy()
d_in = X.shape[1]

def citl(yy, pp, ww):
    lp = logit(np.clip(pp, 1e-9, 1 - 1e-9))
    return brentq(lambda c: np.sum(ww * (yy - expit(lp + c))), -5, 5)

previous_sizes = None
for s in SEEDS:
    F.SEED = s
    F.partition = functools.partial(orig_partition, seed=s)
    torch.manual_seed(s)
    parts, Xte, yte, wte, _, te_k = prepare_fold(X, y, w, known, tr, te, weighted=True)
    sizes = [len(p[1]) for p in parts]
    if previous_sizes is not None and sizes == previous_sizes:
        raise SystemExit(f"hospital split did not change for seed {s}: sweep would repeat the same run")
    previous_sizes = sizes
    print(f"seed {s}: hospital sizes {sizes}", flush=True)
    if MODE == "centralised":
        parts = [(np.concatenate([np.asarray(p[0]) for p in parts]),
                  np.concatenate([np.asarray(p[1]) for p in parts]),
                  np.concatenate([np.asarray(p[2]) for p in parts]))]
    F.ResMLP = (lambda: TunedNet(d_in))
    F.LR = 5e-4
    F.LOCAL_EPOCHS = LOCAL_EPOCHS
    _, g, _ = F.run_federated(parts, Xte, yte, mode="plain")
    p = predict(g, Xte)
    m = weighted_metrics(yte, p, wte)
    c = citl(yte, p, wte)
    yrs_te = yrs[te_k]
    eras = {}
    for lo, hi in [(2010, 2012), (2013, 2015), (2016, 2018)]:
        mk = (yrs_te >= lo) & (yrs_te <= hi)
        eras[f"{lo}-{hi}"] = citl(yte[mk], p[mk], wte[mk])
    out = {"tag": TAG, "drop_subtype": DROP, "mode": MODE, "seed": s, "local_epochs": LOCAL_EPOCHS, "auc": m["auc"], "brier": m["brier"],
           "citl_overall": c, "citl_by_era": eras, "hospital_sizes": sizes}
    (RAW / f"seed_{MODE}{TAG}_{s}.json").write_text(json.dumps(out, indent=2, default=float))
    pd.DataFrame({"year": yrs_te, "y": yte, "w": wte, "pred": p, "race": race[te_k],
                  "grade_missing": X[te_k, 7]}).to_csv(RAW / f"seed_{MODE}{TAG}_{s}_preds.csv", index=False)
    print(f"seed {s}: AUC {m['auc']:.4f}  CITL overall {c:+.3f}  by era {({k: round(v,3) for k,v in eras.items()})}", flush=True)

F.partition = orig_partition
print("done; summarise with seed_summary.py", flush=True)
