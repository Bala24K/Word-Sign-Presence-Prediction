# Split and leakage report (2026-11-09)

All numbers below come from scripts run on the local data. The original audit (`dataset_audit.md`) covered train only.

## Annotation files
| Split | File | Columns | Rows | Unique sentences | Unique queries | Labels |
|---|---|---|---|---|---|---|
| train | train_dataset_final.csv | sentence_id, query_id, is_present | 25,432 (25,392 after removing 40 duplicate rows) | 7,857 | 1,410 | yes, 50/50 |
| val | val_WPP.csv | sentence_id, query_id | 1,413 | 1,258 | 576 | **no labels** |
| test | test_WPP.csv | sentence_id, query_id | 1,413 (1 exact duplicate row: `u0z0W0CssbQ_clip_16, Ez6ONNZgfC`) | 1,266 | 555 | **no labels** |

The official submission format, taken from HF `Shared_task_WPP/sample_submission.csv`, is `sentence_id,query_id,is_present`.

## Videos
- Val and test video folders exist and every CSV ID has a video: 576 val queries, 1,258 val sentences, 555 test queries, 1,266 test sentences. The val sentence and train folders are nested one level deeper (`*_videos/*_videos/*.mp4`); the indexer uses `rglob`.
- 3,043 IDs appear in more than one split. **All of them are byte-identical (MD5)**, which leaves 9,329 unique videos: 7,910 sentences and 1,419 queries. Features are cached once per ID.

## Cross-split overlap
- 99.6% of val queries and 99.7% of test queries also occur in train; only 5 val and 4 test queries are new.
- 96.4% of val sentences and 96.0% of test sentences occur in train. 99.9% of val sentence source videos (YouTube ID before `_clip_`) occur in train.
- Val and test share 232 sentences and 343 queries.
- **Train and val share 0 (sentence, query) pairs.**
- Conclusion: the official val and test sets are new *pairings* of mostly seen videos. This is by design and not leakage, but it means a "seen video, unseen pair" protocol mirrors the official setting.

## Internal evaluation protocols (labels exist only in train)
Folds come from a stable hash of the key (`src/wpp/splits.py`): fit 70% / sel 10% / dev 20%.
- `qgroup`: hashed by query_id. Dev queries never occur in fit (0 overlap verified). This is strict generalization to unseen signs and is the **primary protocol**.
- `pair`: hashed by pair. Mirrors the official design.

## Shortcut and label-leak checks
- IDs: query_id is always 10 random characters. Clip-number parity does not predict the label (0.501 vs 0.500).
- **Annotation-structure shortcut (important):** a leave-one-out prior built from *the other labels of the same sentence* scores ROC-AUC 0.032 on train, i.e. 0.968 when inverted. Most sentences have about as many negative queries as positive ones (positives per sentence: 1 → 4,444 sentences; 2 → 1,768; …). Because 96% of val/test sentences appear in train with labels, this artifact could in principle be exploited on val/test.
  - Under the official-like `pair` protocol, the score `#known negatives − #known positives` of the sentence (from fit and sel labels, no video) gets **accuracy 0.780 and ROC-AUC 0.861** on the 5,034 dev pairs (90% of dev sentences have known labels). On val, 96.4% of sentences have train labels.
  - **We do not use it in any reported method.** Our models read only video features. The artifact is reported as a dataset property.
- The query prior (leave-one-out positive rate of the query) scores AUC 0.44, a weak inverse correlation.
- A naive random split of *videos* would not leak labels, but a learned model under the `pair` protocol sees the same videos in training and in dev. That is why `qgroup` is the primary protocol.
