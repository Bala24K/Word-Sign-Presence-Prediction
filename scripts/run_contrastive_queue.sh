#!/usr/bin/env bash
# P1 robustness queue: ablation, second seed, unseen-query and held-out-broadcast splits.
cd "$(dirname "$0")/.."
run() { N=$1; shift; [ -f reports/experiments/$N/metrics.json ] && { echo "skip $N"; return; }
  python scripts/train_contrastive.py --name "$N" "$@" > reports/contrastive/$N.log 2>&1
  python scripts/eval_contrastive.py --name "$N" >> reports/contrastive/$N.log 2>&1
  grep -E "^\[|^head|^sigma|^align|selected|vs_final" reports/contrastive/$N.log; }
run P1a_pair_noNCE_s0 --protocol pair --seed 0 --nce-weight 0
run P1a_pair_s1 --protocol pair --seed 1
run P1a_source_s0 --protocol source --seed 0
run P1a_qgroup_s0 --protocol qgroup --seed 0
