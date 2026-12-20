#!/usr/bin/env bash
# Run once, on your Mac, from inside this folder. Requires git and GitHub CLI (gh).
set -euo pipefail
NAME="${1:-calibration-drift-federated-seer}"
git init -q
git add .
git commit -q -m "Initial release: code, protocol tests, results"
gh repo create "$NAME" --public --source=. --remote=origin --push --description "Calibration drift across diagnosis eras; federated censoring-aware model; SEER"
echo "Repository URL:"; gh repo view "$NAME" --json url -q .url
