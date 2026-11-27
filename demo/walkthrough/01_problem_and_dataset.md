# 01 — The problem and the dataset

**Run:** `python demo/run_demo.py 1` (output: `demo/sample_outputs/stage1_2_dataset.txt`)

## What WPP asks

- **Input:** a *query* video (one sign, signed in isolation by a dictionary signer in a studio) and a *sentence* video (a few seconds of continuous news signing).
- **Output:** `is_present` = 1 if the query sign occurs anywhere in the sentence, else 0.

It is **temporal sign spotting**: search a long sequence for a short pattern of unknown position and speed. It is **not translation**. We never produce text, and no text labels exist in this data.

## Code to open

### `src/wpp/data.py`

| Function | Purpose | Input → output | Consumed by |
|---|---|---|---|
| `CSV` dict (line 23) | paths of the three official CSV files | — | `load_split` |
| `load_split(split, dedupe=True)` (line 31) | read a CSV; by default drop exact duplicate (sentence, query) rows | `"train"`/`"val"`/`"test"` → DataFrame with `sentence_id, query_id[, is_present]` | every script |
| `video_index()` (line 40) | map `(kind, video_id)` → the `.mp4` path, searching all split folders | — → dict | extraction, demo |
| `load_holistic(kind, vid, version)` (line 71) | load the cached landmark file of one video | IDs → `Holistic` (pose, lh, rh, face arrays) | `FeatureStore` |

**Point out when presenting:**

- `load_split(..., dedupe=False)` is used only when writing a submission, so the official row order *and* the duplicate test row are preserved (stage 10).
- The label belongs to the **pair**. The demo shows the same query `BCg3zE796A` labelled 1 with one sentence and 0 with another.

## What you should see (real output)

```
[train] columns ['sentence_id', 'query_id', 'is_present']; rows 25,432; unique pairs 25,392; duplicates 40
        labels 0 -> 12,716, 1 -> 12,716; conflicting duplicates 0; a query video appears in 18.0 pairs on average
[val]   1,413 rows, no labels   [test] 1,413 rows (1 duplicate), no labels
val queries seen in train 99.6%; val sentences 96.4%; val pairs repeating a train pair 0
clear_pos: query BCg3zE796A + sentence nXA9Qpj2z7E_clip_11 -> 1
clear_neg: query BCg3zE796A + sentence QZBfmttsurc_clip_15 -> 0
```

**How to interpret it:**

- The data are balanced, so accuracy is meaningful.
- Pairs are not independent: each video is reused many times.
- Val/test are new pairings of familiar videos. That is why the main evaluation protocol splits *pairs* (walkthrough 07).
- The two example pairs come from fold-0 **dev**, so the fit-trained models never saw them. They were picked by a fixed rule as *clear* cases (`_common.example_pairs`), not as typical ones.

## Exercise

1. Run stage 1.
2. Open `data/raw/train/train_dataset_final.csv` and find the two example rows.
3. Open both videos from the printed paths.

## Evaluator questions

- *Why is this not classification?* — "A classifier labels one clip. Here we must find whether a short pattern occurs somewhere inside another, longer video signed by someone else."
- *How do you evaluate without val/test labels?* — "On held-out folds of the labelled training pairs (walkthrough 07)."
- *Why does video reuse matter?* — "A model could memorise videos. We measure that with splits that hold out whole broadcasts or whole query signs."
- *What is the annotation shortcut?* — "Counting a sentence's other labels, with no video, gives 0.78. It is an artefact of how the dataset was built. We never use it."
