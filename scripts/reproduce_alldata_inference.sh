#!/usr/bin/env bash
# Complete label-free inference pipeline of CANDIDATE_P1_ALLDATA_4seed from the saved checkpoints
# models/ALL_P1_s{0..3}_e40.pt (no training):
#   per run: scores of the sel pairs (ECDF / z reference), learned-space exemplar scores of sel (reference),
#            val/test P1 views + learned-space exemplars (pool = all training labels)
#   then:    fixed-weight fusion (0.75 / 0.25) + rate-matched threshold -> submission CSVs
#
#   bash scripts/reproduce_alldata_inference.sh                 # default locations (outputs/, outputs/predictions/)
#   bash scripts/reproduce_alldata_inference.sh <DIR>           # fresh re-run into DIR (audit; nothing else touched)
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
D=${1:-}
OPT=(); FOPT=()
if [ -n "$D" ]; then mkdir -p "$D"; OPT=(--pred-dir "$D"); FOPT=(--pred-dir "$D" --out-dir "$D"); fi
for s in 0 1 2 3; do
  N=ALL_P1_s${s}_e40
  $PY scripts/eval_contrastive.py --name $N "${OPT[@]}"
  $PY scripts/learned_exemplar.py --ckpt $N "${OPT[@]}"
  $PY scripts/p1_infer_split.py --runs $N --splits val test "${OPT[@]}"
done
$PY scripts/fuse_alldata.py "${FOPT[@]}"
