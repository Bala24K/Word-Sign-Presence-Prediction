# 06 — Inference: one pair, live (`demo/scripts/run_pair_prediction.py`)

**Run (CPU, about 15 s):**

```bash
python demo/run_demo.py 7                                                        # default: held-out positive pair
python demo/scripts/run_pair_prediction.py --query-id BCg3zE796A --sentence-id QZBfmttsurc_clip_15   # its negative
python demo/scripts/run_pair_prediction.py --split val --row 0                   # an official val pair (no label)
python demo/scripts/run_pair_prediction.py --query-video <q.mp4> --sentence-video <s.mp4>    # any two videos
```

Saved outputs: `sample_outputs/stage7_prediction_clear_positive.txt`, `_clear_negative.txt`, `_val_row0.txt`, `_from_videos_error_case.txt`; figures `visualizations/prediction_4seed_*.png`.

## What the script does, and which project code it calls

| Step | Project code reused | Result |
|---|---|---|
| features | `FeatureStore.get` (cached), or `extract_video` + `featurize` for new videos | X_q, X_s |
| 4 mirror views per model | `mirror` (`scripts/train_model.py` 39) + `eval_contrastive.scores` (37) | σ in views P, M, QM, SM |
| handedness score | the formula of eval_contrastive line 90: max((P+M)/2, (QM+SM)/2) | one score per model |
| seed ensemble | z-score with `<run>_scores_sel.csv` mean/std, then the mean (as `fuse_candidates.zmean`, line 42) | P1 |
| learned exemplars | `select_exemplars` (exemplar.py 87), `embed` (learned_exemplar 40), `scores_for` (63); plain + mirror | lex |
| fusion | ECDFs of the saved sel components (`fuse_alldata.components` 66, `wpp.ensemble.ECDF` 20), weights 0.75 / 0.25 | fused score |
| decision | threshold 0.4780 (4seed, chosen on sel) or the rate-matched all-data threshold | PRESENT / ABSENT |

**Label pool for the exemplars:** the script uses the same pool as the evaluation did:
- a fold-0 dev pair with the 4seed system → fit + sel labels;
- val/test or a new pair → all training labels.

It never uses the pair's own label, the target sentence, or clips of its broadcast.

## Real output: the held-out positive pair

```
P1b_pair_s0_e40  plain +0.882 mirror +0.936 q-mirr +0.112 s-mirr +0.169 | same-hand +0.909 swapped +0.140 -> +0.909 | z +2.07
P1b_pair_s1_e40  ... -> +0.908 | z +2.09     X1_pair_s2_e40 ... -> +0.811 | z +1.75     X1_pair_s3_e40 ... -> +0.893 | z +2.01
ensemble P1 = +1.979;  learned exemplars: 8 positive + 8 negative training sentences; lex = +1.463
RESULT: PRESENT (fused score 0.9455 vs threshold 0.4780)
percentiles vs the 2,501 sel pairs: P1 0.954, exemplars 0.921
among fold-0 dev pairs with a fused score in [0.9, 1.0), 98% were truly present (n = 403).   true label: 1 -> correct
```

![](../visualizations/prediction_4seed_nXA9Qpj2z7E_clip_11_BCg3zE796A.png)

**How to interpret it:**

- **Views.** The same-hand views agree (0.88–0.94). The swapped-hand views are low (0.11–0.17), so the handedness maximum picks the same-hand reading. For a left- vs right-handed pair the swapped reading would win.
- **Seeds.** Four independently trained models all give z ≈ +2. In the middle panel all four peak at the same moment (about 4.5 s). That is independent evidence, not one model's quirk.
- **Exemplars** agree (lex percentile 0.92), adding a news-domain view of the sign.
- **The score is a ranking percentile, not a probability.** The calibration line is the honest reading: in held-out data, pairs scored this high were present 98% of the time. Near the threshold (bin 0.4–0.5) only 47% were present, so such decisions are uncertain.
- **Agreement with the saved pipeline.** For this pair the saved fold-0 dev components are P1 1.981 and lex 1.464, against 1.979 and 1.463 live. For val row 0 the saved candidate score is 0.4642 against 0.4657 live, with the same decision. The tiny differences come from CPU float32 vs GPU bfloat16.

## Real failure case (keep it in the demo)

`--query-video .../mTz5Z6IAQG.mp4 --sentence-video .../Zd0XOmUy4EE_clip_37.mp4` extracts landmarks live. The true label is 1, but the system predicts ABSENT (fused 0.282). All four models give low z-scores (−0.34 to −1.02), while the exemplar percentile is 0.54. Showing an error proves the demo is not cherry-picked. Pairs with scores in 0.2–0.3 were still present 28% of the time.

## Live vs saved, and the two systems

- `--system 4seed` (default): the models were trained on the fit fold. For fold-0 dev pairs this is a **genuine held-out prediction** with a known label.
- `--system alldata` (trained and audited 2026-11-19): the models saw *every* labelled pair, so a training pair is not a test. Use val/test rows, which have no labels. The threshold is the rate-matched one, and the calibration table is only a reference from the 4seed system.
- Stage 7 is real computation. Stages 8–10 use **saved** predictions, and each script says so.

### Real output: the all-data system on val row 0

`python demo/scripts/run_pair_prediction.py --split val --row 0 --system alldata` → `sample_outputs/stage7_prediction_val_row0_alldata.txt`, `visualizations/prediction_alldata_*.png`.

```
ALL_P1_s0_e40 ... -> +0.476 | z -0.31    ALL_P1_s1_e40 ... -> +0.491 | z -0.16
ALL_P1_s2_e40 ... -> +0.361 | z -0.57    ALL_P1_s3_e40 ... -> +0.220 | z -1.20
ensemble P1 = -0.562;  lex = -0.558
RESULT: ABSENT (fused score 0.2955 vs threshold 0.4368: rate-matched threshold of the val split)
saved candidate file: score 0.2947, is_present 0 -> |difference| 0.0008 (same decision)
```

- The 4seed system also says ABSENT for this pair (0.4657 vs 0.4780), but much closer to its threshold.
- The two fused scores are **not on the same scale**: the all-data percentiles are relative to in-sample sel scores. Compare decisions, not numbers.
- For a training pair (for example the default one) the script prints `WARNING: the models were trained on it - not a fair test`.
- Background on the all-data candidate: `reports/alldata/ALLDATA_CANDIDATE.md` (audit 12/12 PASS).

## Evaluator questions

- *What does 0.9455 mean?* — "That the combined evidence is higher than for about 95% of reference pairs. On held-out data, pairs in that band were present 98% of the time. It is not a calibrated probability."
- *Why four views?* — "Signers may use the other hand. Mirroring one clip tests that. We take the maximum because the swapped reading is usually wrong but sometimes exactly right."
- *Can you show where the sign is?* — "The per-frame similarity peaks around 4.5 s. That is an explanation aid; localisation was never evaluated, because there are no timing labels."
- *What if the query is new?* — "Without training sentences for it, no exemplars exist, so the P1 score alone decides."
