#!/usr/bin/env bash
# Controlled augmentation grid on the learned MIL spotter (same setup as L3_mil_q: qgroup,
# 20 epochs, early stopping on sel AUC, patience 5). Existing augmentations (time scaling,
# mirroring, noise) stay on in every run; only the new geometric ones change.
# Usage: bash scripts/run_augmentation_experiments.sh <seed> [config ...]
set -e
cd "$(dirname "$0")/.."
SEED=${1:-0}; shift || true
CONFIGS=${@:-"none zoom shear crop zoom+shear zoom+crop shear+crop zoom+shear+crop"}
for C in $CONFIGS; do
  NAME="AUG_L3_${C//+/_}_s${SEED}"
  if [ -f "reports/experiments/$NAME/metrics.json" ]; then echo "skip $NAME"; continue; fi
  AUG=""; [ "$C" != "none" ] && AUG="--aug ${C//+/ }"
  echo "=== $NAME ($AUG)"
  python scripts/train_model.py --name "$NAME" --arch mil --protocol qgroup --epochs 20 \
    --seed "$SEED" $AUG --predict 2>&1 | grep -E "^\[|loaded raw|early stop|^ep"
done
