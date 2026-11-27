"""One entry point for the demonstration stages. Each stage runs one script in demo/scripts/.

  python demo/run_demo.py --list                 # what each stage does and whether it is safe during training
  python demo/run_demo.py 1                      # stage 1-2 (problem + dataset)
  python demo/run_demo.py 7                      # live prediction for the demo's held-out positive pair
  python demo/run_demo.py 7 -- --split val --row 5        # extra arguments after "--" go to the stage script
  python demo/run_demo.py safe                   # every stage that is safe while training runs (CPU only)

Every stage runs on the CPU by default and only reads project files; outputs go to demo/visualizations and
demo/sample_outputs.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = {
    "1": ("inspect_dataset.py", "problem + dataset: CSVs, labels, duplicates, a real positive/negative pair", "CPU, reads CSVs"),
    "2": ("inspect_dataset.py", "(same script as stage 1)", "CPU, reads CSVs"),
    "3": ("inspect_video.py", "video -> MediaPipe landmarks -> 100-d features (real extraction code)", "CPU (MediaPipe), ~10 s"),
    "4": ("inspect_features.py", "model input features: shapes, blocks, missing hands, heatmap", "CPU, reads cached features"),
    "5": ("inspect_model.py", "network traced tensor by tensor; similarity maps", "CPU, complete checkpoint only"),
    "6": ("loss_demo.py", "BCE + MIL-NCE: toy calculation (illustrative) and real training logs", "CPU, reads logs"),
    "7": ("run_pair_prediction.py", "LIVE prediction for any pair: views, ensemble, exemplars, fusion, threshold", "CPU, ~15 s; --gpu only when no training runs"),
    "8": ("evaluate_predictions.py", "metrics, confusion matrix, ROC, threshold, 5-fold OOF, protocols", "CPU, reads saved predictions"),
    "9": ("ensemble_and_submission.py", "seed ensemble, fusion, submission generation + validation", "CPU, reads saved scores"),
    "10": ("ensemble_and_submission.py", "(same script as stage 9)", "CPU, reads saved scores"),
}
SAFE = ["1", "3", "4", "5", "6", "7", "8", "9"]


def run(stage, extra):
    script = HERE / "scripts" / STAGES[stage][0]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if "--gpu" not in extra:
        env["CUDA_VISIBLE_DEVICES"] = ""          # never touch the GPU unless explicitly asked
    print(f"\n>>> stage {stage}: python {script.relative_to(HERE.parent)} {' '.join(extra)}\n", flush=True)
    return subprocess.call([sys.executable, str(script), *extra], cwd=HERE.parent, env=env)


def main():
    args = sys.argv[1:]
    extra = args[args.index("--") + 1:] if "--" in args else []
    args = args[:args.index("--")] if "--" in args else args
    if not args or args[0] in ("--list", "-l", "list"):
        for k, (s, what, safety) in STAGES.items():
            print(f"  {k:>2}  {s:28s} {what}  [{safety}]")
        return
    stages = SAFE if args[0] == "safe" else args
    for st in stages:
        if st not in STAGES:
            sys.exit(f"unknown stage {st}; use --list")
        if run(st, extra) != 0:
            sys.exit(f"stage {st} failed")


if __name__ == "__main__":
    main()
