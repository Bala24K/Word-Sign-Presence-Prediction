#!/usr/bin/env bash
# Improvement experiments on fold 0 (= the original pair split), 40 epochs each, choices on sel, dev once.
#   X1 more seeds   : seeds 2, 3            -> 4-seed ensemble vs 2-seed
#   X2 larger model : d=384, 6 layers, seed 0
#   X3 more data    : train on fit+sel (80%), last epoch, seed 0 -> data-size effect (dev AUC, threshold-free)
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python; L=reports/improve/logs; mkdir -p $L
p1() { N=$1; shift; [ -f reports/experiments/$N/metrics.json ] || $PY scripts/train_contrastive.py --name "$N" --epochs 40 --patience 100 "$@" > $L/$N.log 2>&1
       [ -f reports/contrastive/${N}_eval.json ] || $PY scripts/eval_contrastive.py --name "$N" >> $L/$N.log 2>&1
       [ -f reports/contrastive/${N}_lex.json ] || $PY scripts/learned_exemplar.py --ckpt "$N" >> $L/$N.log 2>&1
       echo "$(date +%H:%M) done $N: $(grep -E '^\[' $L/$N.log | tail -1)"; }
p1 X1_pair_s2_e40 --protocol pair --seed 2
p1 X1_pair_s3_e40 --protocol pair --seed 3
p1 X2_pair_big_s0_e40 --protocol pair --seed 0 --d 384 --layers 6
p1 X3_pair_fitsel_s0_e40 --protocol pair --seed 0 --train-on-sel
