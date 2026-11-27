#!/usr/bin/env bash
# 5-fold out-of-fold validation + from-scratch reproduction of the P1 candidate.
#   bash scripts/run_cv_queue.sh cpu   # FINAL-recipe exemplar scorer (B3) for folds 1-4  (CPU)
#   bash scripts/run_cv_queue.sh gpu   # P1 seeds 0 then reproduction then seeds 1          (GPU)
# Fold 0 (= the project's `pair` split) reuses the original runs. Runs with metrics.json are skipped,
# so the queue can be restarted. Then: python scripts/cv_evaluate.py
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
L=reports/cv/logs; mkdir -p $L
p1() { N=$1; shift; [ -f reports/experiments/$N/metrics.json ] || \
         $PY scripts/train_contrastive.py --name "$N" --epochs 40 "$@" > $L/$N.log 2>&1
       [ -f reports/contrastive/${N}_eval.json ] || $PY scripts/eval_contrastive.py --name "$N" >> $L/$N.log 2>&1
       [ -f reports/contrastive/${N}_lex.json ] || $PY scripts/learned_exemplar.py --ckpt "$N" >> $L/$N.log 2>&1
       echo "$(date +%H:%M) done $N: $(grep -E '^\[' $L/$N.log | tail -1)"; }
if [ "$1" = cpu ]; then
  for k in 1 2 3 4; do N=CV${k}_B3_exemplar
    [ -f reports/experiments/$N/metrics.json ] || $PY scripts/run_exemplar.py --name $N --protocol pair_cv$k \
        --exclude-same-source --pair-seeded --W 12 --stride 4 --cohort 64 --max-ex 8 --metric euclid --predict > $L/$N.log 2>&1
    echo "$(date +%H:%M) done $N"; done
else
  # patience 100 = always train the full 40 epochs (the model is flat for ~10 epochs; see early-stopping pitfall)
  for k in 1 2 3 4; do p1 CV${k}_P1_s0_e40 --protocol pair_cv$k --seed 0 --patience 100; done
  # reproduction: the original P1b_pair_s0_e40 command, verbatim (patience 8 as originally run)
  p1 R_P1b_pair_s0_e40 --protocol pair --seed 0 --patience 8
  for k in 1 2 3 4; do p1 CV${k}_P1_s1_e40 --protocol pair_cv$k --seed 1 --patience 100; done
fi
