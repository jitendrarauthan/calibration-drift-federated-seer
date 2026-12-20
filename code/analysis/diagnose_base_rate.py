"""
Diagnosis of the federated base-rate offset (training window 2004-2009, in-sample).

Modes (set MODE):
  hospitals : no training. Prints each simulated hospital's size and weighted event rate, the pooled rate,
              the uniform mean of hospital rates and the size-weighted mean. Tests the hypothesis that
              averaging over heterogeneous hospitals pulls the fitted base rate away from the pooled rate.
  k1        : federated code path with ONE hospital (all data). If this also under-predicts, the offset
              comes from the federated code path, not from the hospital split.
  iid       : federated code path with four hospitals split almost IID (Dirichlet alpha = 1e6).
              If the offset disappears, the cause is the non-IID split.

Run in bahi_2026-10-20/scripts (copy this file there first):
  MODE=hospitals python3 diagnose_base_rate.py
  MODE=k1 caffeinate -i python3 diagnose_base_rate.py 2>&1 | tee ../results/log_diag_k1.txt
  MODE=iid caffeinate -i python3 diagnose_base_rate.py 2>&1 | tee ../results/log_diag_iid.txt
Output: results/raw/diag_<MODE>.json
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

MODE = os.environ.get("MODE", "hospitals")
X, y, w, known, race, yrs, _ = build()
tr = np.where((yrs >= 2004) & (yrs <= 2009))[0]
te = np.where((yrs >= 2010) & (yrs <= 2018))[0]

orig = F.partition
if MODE == "k1":
    F.partition = functools.partial(orig, k=1)
elif MODE == "iid":
    F.partition = functools.partial(orig, alpha=1e6)
parts, Xte, yte, wte, _, te_k = prepare_fold(X, y, w, known, tr, te, weighted=True)
F.partition = orig

sizes = [len(p[1]) for p in parts]
rates = [float(np.sum(p[2] * p[1]) / np.sum(p[2])) for p in parts]
yc = np.concatenate([np.asarray(p[1]) for p in parts]).astype(float)
wc = np.concatenate([np.asarray(p[2]) for p in parts]).astype(float)
pooled = float(np.sum(wc * yc) / np.sum(wc))
size_w = float(np.sum(np.array(sizes) * np.array(rates)) / np.sum(sizes))
uniform = float(np.mean(rates))
print(f"MODE={MODE}  hospitals={len(parts)}  sizes={sizes}", flush=True)
print(f"hospital weighted event rates: {[round(r, 4) for r in rates]}", flush=True)
print(f"pooled rate {pooled:.4f} | size-weighted mean of hospital rates {size_w:.4f} | uniform mean {uniform:.4f}", flush=True)
out = {"mode": MODE, "sizes": sizes, "hospital_rates": rates, "pooled": pooled,
       "size_weighted_mean": size_w, "uniform_mean": uniform}

if MODE in ("k1", "iid"):
    def citl(yy, pp, ww):
        lp = logit(np.clip(pp, 1e-9, 1 - 1e-9))
        return brentq(lambda c: np.sum(ww * (yy - expit(lp + c))), -5, 5)
    use_cross_entropy()
    torch.manual_seed(42)
    F.ResMLP = (lambda: TunedNet(X.shape[1])); F.LR = 5e-4; F.LOCAL_EPOCHS = 4
    _, g, _ = F.run_federated(parts, Xte, yte, mode="plain")
    p_tr = predict(g, np.concatenate([np.asarray(p[0]) for p in parts]))
    out["training_citl"] = citl(yc, p_tr, wc)
    out["training_pred"] = float(np.sum(wc * p_tr) / wc.sum())
    print(f"training-window CITL ({MODE}): {out['training_citl']:+.4f}  predicted {100*out['training_pred']:.2f}%  observed {100*pooled:.2f}%", flush=True)

(RAW / f"diag_{MODE}.json").write_text(json.dumps(out, indent=2, default=float))
print(f"Wrote results/raw/diag_{MODE}.json", flush=True)
