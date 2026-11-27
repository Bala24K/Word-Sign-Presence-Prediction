"""Write reports/inference_audit.md from F1_final_system metrics + a fresh file comparison."""
import json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "reports/experiments/F1_final_system/metrics.json").read_text())
b = json.loads((ROOT / "models/final_system.json").read_text())
L = ["# Inference audit — final submissions", "",
     f"- Final bundle: `models/final_system.json` (A9 component `{b['a9_bundle']}`, exemplar component `{b['exemplar_bundle']}`)",
     f"- Policy: queries with ≥ {b['policy']['min_pos']} positive training exemplar → fused score "
     f"{1 - b['policy']['w_ex']:.2f}·ECDF(A9) + {b['policy']['w_ex']:.2f}·ECDF(exemplar) ≥ {b['policy']['fused_threshold']:.4f}; "
     f"otherwise A9 fallback (raw A9 score ≥ {b['policy']['a9_threshold']:.4f}).",
     "- ECDF references, fusion weight and thresholds were fitted on the pair-protocol `sel` fold only.", "",
     "| Check | val | test |", "|---|---|---|"]
a = m["inference_audit"]
rows = [("Input rows", "input_rows"), ("Output rows", "output_rows"), ("Positive predictions", "positives"),
        ("Negative predictions", "negatives"), ("Fallback (A9) predictions", "fallback_rows"),
        ("…of which unseen-query rows", "fallback_rows_unseen_query"), ("Unseen-query rows in input", "unseen_query_rows"),
        ("Missing component scores", "missing_component_scores"), ("Exact duplicate rows in input", "exact_duplicate_rows_in_input"),
        ("Exact duplicate rows in output", "exact_duplicate_rows_in_output")]
for lab, k in rows:
    L.append(f"| {lab} | {a['val'][k]} | {a['test'][k]} |")
L.append(f"| Ensemble predictions | {a['val']['method_counts'].get('ensemble', 0)} | {a['test']['method_counts'].get('ensemble', 0)} |")
L.append(f"| Format validation problems | {len(a['val']['validation_problems'])} | {len(a['test']['validation_problems'])} |")
same = {}
for sp in ("val", "test"):
    f, v = ROOT / f"outputs/submission_{sp}_FINAL.csv", ROOT / f"outputs/verify_submission_{sp}_FINAL.csv"
    same[sp] = "yes" if (v.exists() and pd.read_csv(f).equals(pd.read_csv(v))) else "NO"
L.append(f"| CLI re-run from scratch reproduces the file exactly | {same['val']} | {same['test']} |")
L += ["", "Columns are exactly `sentence_id,query_id,is_present`; row order equals the official CSV; the duplicated test pair",
      "(`u0z0W0CssbQ_clip_16, Ez6ONNZgfC`) is kept in place; every value is 0/1. Fallback rows are listed with their method in",
      "`outputs/predictions/F1_final_system_{val,test}.csv` (`method` column). Provisional A9 submissions are kept unchanged.",
      "", "Re-run: `python scripts/predict.py --csv test --bundle models/final_system.json --out outputs/verify_submission_test_FINAL.csv`"]
(ROOT / "reports/inference_audit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("audit written; CLI reproduction:", same)
