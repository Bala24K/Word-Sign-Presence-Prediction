#!/usr/bin/env bash
# Full experiment suite (run after all features are extracted).
# Usage: bash scripts/run_experiments.sh 2>&1 | tee reports/experiments/suite.log
set -u
cd "$(dirname "$0")/.."
source .venv/Scripts/activate
B="python scripts/run_baseline.py --protocol qgroup"
# --- Mathematical (training-free) baselines: query-grouped dev, threshold from calib folds
$B --name A1_global          --method global
$B --name A2_sliding         --method sliding
$B --name A3_sdtw            --method sdtw
$B --name A4_sdtw_raw        --method sdtw --raw
$B --name A5_sdtw_notrim     --method sdtw --no-trim
$B --name A6_sdtw_vel        --method sdtw --velocity
$B --name A7_sdtw_cos        --method sdtw --metric cosine
$B --name A8_sdtw_snorm      --method sdtw --norm snorm
$B --name A9_sdtw_cos_snorm  --method sdtw --metric cosine --norm snorm
# --- Exemplar spotting (needs labeled exemplars of the query -> pair protocol)
python scripts/run_exemplar.py --name B1_exemplar_pair --protocol pair
# --- Learned models
T="python scripts/train_model.py --epochs 30"
$T --name C1_match_simcnn_q    --arch match --protocol qgroup
$T --name C2_match_simcnn_pair --arch match --protocol pair
$T --name D1_mil_pair          --arch mil --protocol pair
$T --name D2_mil_noqv_pair     --arch mil --protocol pair --no-qvideo
$T --name D3_mil_q             --arch mil --protocol qgroup
