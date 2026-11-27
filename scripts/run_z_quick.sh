#!/usr/bin/env bash
# Quick z-coordinate experiment (about 30 min on one RTX 4060): 15 epochs, seed 0, fold-0 pair protocol,
# early stopping off (patience 100) so every variant trains exactly 15 epochs. Only the input differs:
#   ZQ_xy_s0_e15    : x, y                                    (100 numbers per frame; the project default)
#   ZQ_hands_s0_e15 : x, y + depth z of the 42 hand points    (142)
#   ZQ_all_s0_e15   : x, y + depth z of hands and body points (149)
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
COMMON="--protocol pair --epochs 15 --patience 100 --bs 32 --lr 3e-4 --wd 0.02 --seed 0"
mkdir -p reports/z_experiment/logs
for v in xy hands all; do
  name="ZQ_${v}_s0_e15"
  if [ -f "reports/experiments/$name/metrics.json" ]; then echo "skip $name (done)"; continue; fi
  flags=""; [ "$v" = hands ] && flags="--z-hands"; [ "$v" = all ] && flags="--z-hands --z-body"
  echo "=== $name ($flags) $(date)"
  $PY scripts/train_contrastive.py --name "$name" $COMMON $flags > "reports/z_experiment/logs/$name.log" 2>&1
  echo "=== $name exit $? $(date)"
done
