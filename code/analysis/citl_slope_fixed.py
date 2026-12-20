"""
Calibration-in-the-large with the slope fixed at one, plus the free calibration slope, with bootstrap
95% intervals. Reads a predictions CSV written by the runs (columns: year, y, w, race and the model columns).

Run in bahi_2026-10-20/scripts:
  PRED_FILE=../results/raw/<file>_preds.csv PRED_COL=pred python3 citl_slope_fixed.py
  PRED_FILE=../results/raw/temporal_baselines_preds.csv PRED_COL=logistic python3 citl_slope_fixed.py
  PRED_FILE=../results/raw/temporal_baselines_preds.csv PRED_COL=cox python3 citl_slope_fixed.py
Output: results/raw/citl_<PRED_COL>.json and a printed table.
"""
import os, json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from config import RAW

PRED = Path(os.environ["PRED_FILE"])
COL = os.environ.get("PRED_COL", "pred")
B = int(os.environ.get("B", "500"))
rng = np.random.default_rng(42)

df = pd.read_csv(PRED)
y = df["y"].values.astype(float)
w = df["w"].values.astype(float)
p = df[COL].values.astype(float)
yrs = df["year"].values.astype(int)
race = df["race"].values


def citl(y, p, w):
    lp = logit(np.clip(p, 1e-9, 1 - 1e-9))
    return brentq(lambda c: np.sum(w * (y - expit(lp + c))), -5, 5)


def slope(y, p, w):
    lp = logit(np.clip(p, 1e-9, 1 - 1e-9))
    m = LogisticRegression(C=1e6, max_iter=2000).fit(lp.reshape(-1, 1), y, sample_weight=w)
    return float(m.coef_[0][0])


def summarise(mask, label):
    yy, pp, ww = y[mask], p[mask], w[mask]
    point = {"citl": citl(yy, pp, ww), "slope": slope(yy, pp, ww)}
    n = len(yy)
    draws = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if len(np.unique(yy[i])) < 2:
            continue
        draws.append((citl(yy[i], pp[i], ww[i]), slope(yy[i], pp[i], ww[i])))
    d = np.array(draws)
    lo, hi = np.percentile(d, 2.5, axis=0), np.percentile(d, 97.5, axis=0)
    out = {"label": label, "n": int(n),
           "citl": point["citl"], "citl_ci95": [float(lo[0]), float(hi[0])],
           "slope": point["slope"], "slope_ci95": [float(lo[1]), float(hi[1])],
           "observed": float(np.sum(ww * yy) / np.sum(ww)), "predicted": float(np.sum(ww * pp) / np.sum(ww))}
    print(f"{label:28s} CITL {out['citl']:+.3f} ({lo[0]:+.3f} to {hi[0]:+.3f})  "
          f"slope {out['slope']:.3f} ({lo[1]:.3f} to {hi[1]:.3f})  "
          f"pred {100*out['predicted']:.1f}% obs {100*out['observed']:.1f}%", flush=True)
    return out


result = {"file": PRED.name, "column": COL, "overall": summarise(np.ones(len(y), bool), "2010-2018 overall"), "by_era": []}
for lo_, hi_ in [(2010, 2012), (2013, 2015), (2016, 2018)]:
    result["by_era"].append(summarise((yrs >= lo_) & (yrs <= hi_), f"{lo_}-{hi_}"))
known_race = ["Non-Hispanic White", "Non-Hispanic Black"]
result["by_race"] = []
for g in sorted(set(race)):
    m = race == g
    if m.sum() >= 200 and g != "Non-Hispanic Unknown Race":
        result["by_race"].append(summarise(m, g))
(RAW / f"citl_{COL}.json").write_text(json.dumps(result, indent=2))
print("Wrote", RAW / f"citl_{COL}.json")
