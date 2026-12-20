"""
Audit of feature availability and distributions across diagnosis eras, to check whether the coding changes
of 2016 (tumour size) and 2018 (grade) shift the inputs inside the 2016-2018 test window.

Run in bahi_2026-10-20/scripts (reads the v2 SEER extract and the mapping functions of the sensitivity script):
  python3 coding_audit.py
Output: printed table and results/raw/coding_audit.csv
"""
import os
import numpy as np
import pandas as pd
from config import RAW
from run_seer2000_sensitivity import COL, num, tumor_mm, nodes_of, combined_grade

CSV = os.environ.get("SEER_CSV", os.path.expanduser("~/seer_data/seer_breast_cancer_extended_v2.csv"))
d = pd.read_csv(CSV, dtype=str, keep_default_na=False)
d = d[~d[COL["cod"]].str.contains("missing", case=False)].copy()
d["_yr"] = pd.to_numeric(d[COL["year"]], errors="coerce")
d = d.sort_values([COL["pid"], "_yr"], kind="mergesort").drop_duplicates(COL["pid"], keep="first").reset_index(drop=True)
d = d[(d["_yr"] >= 2004) & (d["_yr"] <= 2018)].reset_index(drop=True)

tum = tumor_mm(d[COL["ts"]].values, d[COL["cs"]].values)
nodes = np.array([nodes_of(s) for s in d[COL["nodes"]]])
grade = combined_grade(d)
ages = d[COL["age"]].astype(str)

rows = []
for lo, hi in [(2004, 2009), (2010, 2015), (2016, 2018)]:
    m = ((d["_yr"] >= lo) & (d["_yr"] <= hi)).values
    rows.append({
        "era": f"{lo}-{hi}",
        "n": int(m.sum()),
        "tumour_size_available_pct": round(100 * np.mean(np.isfinite(tum[m])), 1),
        "tumour_size_mean_mm": round(float(np.nanmean(tum[m])), 1),
        "grade_available_pct": round(100 * np.mean(np.isfinite(grade[m])), 1),
        "nodes_available_pct": round(100 * np.mean(np.isfinite(nodes[m])), 1),
        "subtype_recorded_pct": round(100 * np.mean(~d[COL["subtype"]].str.contains("Recode not available|Unknown", regex=True).values[m]), 1),
    })
out = pd.DataFrame(rows)
print(out.to_string(index=False), flush=True)
out.to_csv(RAW / "coding_audit.csv", index=False)
print("Wrote results/raw/coding_audit.csv", flush=True)
