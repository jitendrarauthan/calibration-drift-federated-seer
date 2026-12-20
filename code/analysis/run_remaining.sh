#!/usr/bin/env bash
# All remaining analyses that need only the Mac scripts already in this folder.
# Run from ~/Downloads/bahi_2026-10-20/scripts, after copying mac_scripts/*.py there.
# Each step takes about an hour (the eight-feature step about seven hours). Check each log before continuing.
set -euo pipefail
conda activate seer
cd ~/Downloads/bahi_2026-10-20/scripts

echo "== 1. IID test-window calibration (concentration 1e6, four hospitals)"
ALPHA=1000000 caffeinate -i python3 alpha_sweep.py 2>&1 | tee ../results/log_alpha_iid.txt

echo "== 2. Grade audit on the federated network (seed 42)"
TAG=_grade MODE=federated SEEDS=42 YEAR_MIN=2004 YEAR_MAX=2018 caffeinate -i python3 seed_sweep.py 2>&1 | tee ../results/log_grade_fed.txt
PRED_FILE=../results/raw/seed_federated_grade_42_preds.csv python3 grade_effect.py | tee ../results/log_grade_effect_fed.txt

echo "== 3. Eight-feature federated network, seven seeds (42-48)"
DROP_SUBTYPE=1 TAG=_nosub MODE=federated SEEDS=42,43,44,45,46,47,48 YEAR_MIN=2004 YEAR_MAX=2018 caffeinate -i python3 seed_sweep.py 2>&1 | tee ../results/log_seed_nosub.txt
TAG=_nosub python3 seed_summary.py | tee ../results/log_seed_nosub_summary.txt

echo "Done. Send the logs and the JSON files in results/raw/ (alpha_1e+06.json, seed_federated_grade_42*, seed_federated_nosub_*.json)."
