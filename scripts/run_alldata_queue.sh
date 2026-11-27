#!/usr/bin/env bash
# Final all-data retrain of the validated 4-seed candidate's P1 models (same recipe, 40 epochs, last epoch kept).
# Seeds 0-3 match the 4-seed candidate (P1b_pair_s0/s1_e40, X1_pair_s2/s3_e40). Patience is irrelevant
# (no early stopping in --train-on-all mode). Logs: reports/alldata/logs/.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
mkdir -p reports/alldata/logs
for s in 0 1 2 3; do
  N=ALL_P1_s${s}_e40
  [ -f reports/experiments/$N/metrics.json ] && { echo "skip $N"; continue; }
  $PY scripts/train_contrastive.py --name $N --protocol pair --seed $s --epochs 40 --patience 100 --train-on-all \
      > reports/alldata/logs/$N.log 2>&1
  echo "done $N"
done
