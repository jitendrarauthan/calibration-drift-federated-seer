"""Summarises the seed sweep: mean and standard deviation across seeds, for each mode.
Run in bahi_2026-10-20/scripts after seed_sweep.py: python3 seed_summary.py"""
import json, glob, os, numpy as np
from config import RAW
TAG = os.environ.get("TAG", "")
for mode in ["federated", "centralised"]:
    files = sorted(glob.glob(str(RAW / f"seed_{mode}{TAG}_*.json")))
    runs = [json.load(open(f)) for f in files]
    runs = [r for r in runs if r.get("tag", "") == TAG]
    if not runs:
        continue
    aucs = np.array([r["auc"] for r in runs]); cit = np.array([r["citl_overall"] for r in runs])
    print(f"{mode}: {len(runs)} seeds {[r['seed'] for r in runs]}")
    print(f"  AUC mean {aucs.mean():.4f} SD {aucs.std(ddof=1) if len(runs)>1 else 0:.4f}")
    print(f"  CITL overall mean {cit.mean():+.3f} SD {cit.std(ddof=1) if len(runs)>1 else 0:.3f}")
    for era in runs[0]["citl_by_era"]:
        v = np.array([r["citl_by_era"][era] for r in runs])
        print(f"  CITL {era} mean {v.mean():+.3f} SD {v.std(ddof=1) if len(runs)>1 else 0:.3f}")
