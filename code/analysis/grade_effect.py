"""
Does the grade coding change affect calibration? Compares slope-fixed calibration-in-the-large in 2016-2018
for women with a recorded grade against women without one, using a predictions file that contains
grade_missing (written by centralised_mlp.py).

Run in bahi_2026-10-20/scripts:
  PRED_FILE=../results/raw/centralised_mlp_preds.csv python3 grade_effect.py
Output: printed table and results/raw/grade_effect.json
"""
import os, json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import brentq
from scipy.special import expit, logit
from config import RAW

PRED = Path(os.environ["PRED_FILE"])
B = int(os.environ.get("B", "500"))
rng = np.random.default_rng(42)
df = pd.read_csv(PRED)
y = df["y"].values.astype(float); w = df["w"].values.astype(float)
p = df["pred"].values.astype(float); yrs = df["year"].values.astype(int)
gm = df["grade_missing"].values.astype(int)

def citl(y, p, w):
    lp = logit(np.clip(p, 1e-9, 1 - 1e-9))
    return brentq(lambda c: np.sum(w * (y - expit(lp + c))), -5, 5)

def summarise(m, label):
    yy, pp, ww = y[m], p[m], w[m]
    pt = citl(yy, pp, ww)
    draws = []
    for _ in range(B):
        i = rng.integers(0, len(yy), len(yy))
        draws.append(citl(yy[i], pp[i], ww[i]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    out = {"label": label, "n": int(m.sum()), "citl": pt, "ci95": [float(lo), float(hi)],
           "observed": float(np.sum(ww * yy) / np.sum(ww)), "predicted": float(np.sum(ww * pp) / np.sum(ww))}
    print(f"{label:34s} n={int(m.sum()):7d}  CITL {pt:+.3f} ({lo:+.3f} to {hi:+.3f})  "
          f"pred {100*out['predicted']:.1f}% obs {100*out['observed']:.1f}%", flush=True)
    return out

res = []
for lo, hi in [(2010, 2012), (2013, 2015), (2016, 2018)]:
    era = (yrs >= lo) & (yrs <= hi)
    res.append(summarise(era & (gm == 0), f"{lo}-{hi}, grade recorded"))
    res.append(summarise(era & (gm == 1), f"{lo}-{hi}, grade missing"))
(RAW / "grade_effect.json").write_text(json.dumps(res, indent=2))
print("Wrote results/raw/grade_effect.json")
