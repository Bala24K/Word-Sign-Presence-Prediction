#!/usr/bin/env bash
# Reproduce the controlled query-preprocessing experiment end to end (~6 min: 4 min CPU extraction, ~1 min GPU scoring).
# Writes only to outputs/preprocessing_comparison/ and reports/preprocessing_comparison/.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python
D=experiments/query_preprocessing
mkdir -p reports/preprocessing_comparison/logs
$PY $D/select_subset.py              | tee reports/preprocessing_comparison/logs/select.log
$PY $D/run_extraction.py --workers 6 2>&1 | grep -E "done|total" | tee reports/preprocessing_comparison/logs/extraction.log
$PY $D/score_variants.py             | tee reports/preprocessing_comparison/logs/scoring.log
$PY $D/analyse.py                    | tee reports/preprocessing_comparison/logs/analysis.log
$PY $D/make_visuals.py               | tee reports/preprocessing_comparison/logs/visuals.log
