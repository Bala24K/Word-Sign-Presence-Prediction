"""Shared settings for the controlled query-preprocessing experiment (22 November 2026).

Isolated: code here, transformed videos and landmarks in outputs/preprocessing_comparison/, results in
reports/preprocessing_comparison/. Nothing in data/, models/ or the existing outputs is written.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

OUT = ROOT / "outputs" / "preprocessing_comparison"          # transformed videos + landmark files
REP = ROOT / "reports" / "preprocessing_comparison"          # measurements, figures, logs
SEED = 0
N_PER_STRATUM = 10                                           # 3 length tertiles x 2 hand-visibility halves x 10 = 60
TARGET_FPS = 15.0                                            # same sampling as src/wpp/extract.py
RUNS = ["P1b_pair_s0_e40", "P1b_pair_s1_e40", "X1_pair_s2_e40", "X1_pair_s3_e40"]   # validated fit-only 4-seed
FUSION_JSON = ROOT / "reports" / "contrastive" / "fusion_CANDIDATE_P1_4seed.json"

# Variants that need a MediaPipe run on a (possibly transformed) video file.
EXTRACT_VARIANTS = {
    "B_orig":   "original file, fresh MediaPipe run (no re-encoding)",
    "R_reenc":  "identity transform written with the experiment's encoder (codec control for C/D/E/F)",
    "C_crop":   "square upper-body crop (nose, shoulders, elbows, wrists, hands; 10% margin) resized to 300x300",
    "D_mirror": "horizontal flip of every frame",
    "E_slow":   "0.75x speed: same frames, frame rate x 0.75 (extractor keeps 1/0.75 as many frames)",
    "F_fast":   "1.25x speed: same frames, frame rate x 1.25 (extractor keeps 1/1.25 as many frames)",
}
SPEED = {"E_slow": 0.75, "F_fast": 1.25}
# Variants scored by the fixed system (features built from one of the landmark sets above, or the cache).
SCORE_VARIANTS = ["B_cache", "B_orig", "A_notrim", "R_reenc", "C_crop", "D_mirror", "E_slow", "F_fast"]
UPPER_NOHIP = [0, 11, 12, 13, 14, 15, 16]                    # nose, shoulders, elbows, wrists (no hips)
