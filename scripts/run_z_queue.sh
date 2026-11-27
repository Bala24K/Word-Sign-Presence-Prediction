#!/usr/bin/env bash
# z-coordinate experiment: same recipe as P1b_pair_s{0,1}_e40 (fold-0 pair protocol), only the input changes.
#   Z_hands_s{0,1}: x, y + depth z of the 42 hand points      (142 numbers per frame)
#   Z_all_s{0,1}  : x, y + depth z of hands and 7 body points (149 numbers per frame)
# The x, y baseline (100 numbers) is the existing P1b_pair_s{0,1}_e40.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
COMMON="--protocol pair --epochs 40 --patience 8 --bs 32 --lr 3e-4 --wd 0.02"
for s in 0 1; do
  for v in hands all; do
    name="Z_${v}_s${s}_e40"
    if [ -f "reports/experiments/$name/metrics.json" ]; then echo "skip $name (done)"; continue; fi
    flags="--z-hands"; [ "$v" = all ] && flags="--z-hands --z-body"
    echo "=== $name ($flags) $(date)"
    $PY scripts/train_contrastive.py --name "$name" --seed "$s" $COMMON $flags > "reports/z_experiment/logs/$name.log" 2>&1
    echo "=== $name exit $? $(date)"
  done
done
