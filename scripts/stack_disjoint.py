"""Strictest stacking check: outer test = pairs whose query falls in hash group g; the stacker is trained only on
pairs whose query is NOT in group g AND whose sentence does not occur in any test pair. So neither video of a test
pair was ever seen with a label by the stacker -> no video fingerprint / label prior can help.
Candidate accuracy is computed on the same test rows for a paired comparison."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from stack_cv import REL, S1, S2, boot_q, design, train  # noqa: E402
from stack_diag import grp  # noqa: E402
from wpp.metrics import best_threshold, binary_metrics  # noqa: E402

T = pd.read_csv(ROOT / "outputs/predictions/stack_table_oof.csv"); y = T.y.to_numpy()
qg = grp(T.query_id, "stackdiag"); res = {}
for name, cols, inter, kind in (("S1_lr", S1, False, "lr"), ("S2_mlp", S2, False, "mlp"), ("S3_mlp", S2 + REL, True, "mlp")):
    pred = np.full(len(T), -1)
    for g in range(5):
        te = qg == g
        tr = (qg != g) & ~T.sentence_id.isin(set(T.sentence_id[te])).to_numpy()
        Tr = T[tr]; trg = qg[tr]; inner = np.zeros(len(Tr))
        for j in sorted(set(trg)):
            a, b = trg != j, trg == j
            f, _ = train(design(Tr[a], cols, inter), Tr.y.to_numpy()[a], kind); inner[b] = f(design(Tr[b], cols, inter))
        thr = best_threshold(Tr.y.to_numpy(), inner, "accuracy")
        f, _ = train(design(Tr, cols, inter), Tr.y.to_numpy(), kind)
        pred[te] = (f(design(T[te], cols, inter)) >= thr).astype(int)
        print(f"  {name} group {g}: train rows {tr.sum()} test rows {te.sum()}", flush=True)
    m = binary_metrics(y, pred); d = boot_q(y, pred, T.cand_pred.to_numpy(), T.query_id.to_numpy())
    res[name] = {"acc": m["accuracy"], "macro_f1": m["macro_f1"], "delta_vs_candidate": d}
    print(f"{name}: acc={m['accuracy']:.4f} delta={d}", flush=True)
(ROOT / "reports/improve/stacking_disjoint.json").write_text(json.dumps(res, indent=2))
