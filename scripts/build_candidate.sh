#!/usr/bin/env bash
# One command that rebuilds the CANDIDATE (P1) system end to end from the cached landmarks:
#   2 seeds x (train 40 epochs -> score views -> learned exemplars) -> val/test scoring -> sel-based fusion
#   -> validated submissions outputs/submission_{val,test}_<TAG>.csv
#
#   bash scripts/build_candidate.sh            # PREFIX=P1b_pair  TAG=e40ens2_old_p1hand_lex (the published candidate;
#                                              #  existing runs are reused, nothing is retrained)
#   bash scripts/build_candidate.sh R2 R2cand  # fresh rebuild under new names (~80 min on an RTX 4060)
#
# Never touches models/final_system.json or outputs/submission_*_FINAL.csv.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
PREFIX=${1:-P1b_pair}; TAG=${2:-e40ens2_old_p1hand_lex}
RUNS=""
for s in 0 1; do
  N=${PREFIX}_s${s}_e40; RUNS="$RUNS $N"
  [ -f reports/experiments/$N/metrics.json ] || $PY scripts/train_contrastive.py --name $N --protocol pair --seed $s --epochs 40
  [ -f reports/contrastive/${N}_eval.json ] || $PY scripts/eval_contrastive.py --name $N
  [ -f reports/contrastive/${N}_lex.json ] || $PY scripts/learned_exemplar.py --ckpt $N
  [ -f outputs/predictions/${N}_scores_test.csv ] || $PY scripts/p1_infer_split.py --runs $N
done
$PY scripts/fuse_candidates.py --p1 $RUNS --score p1_sigma_handmax --lex $RUNS --tag $TAG --apply val test
