"""Stages 1-2: the problem and the dataset, from the real CSV files (CPU only, safe during training).

  python demo/scripts/inspect_dataset.py

Shows: CSV paths and columns, row counts, duplicates, label balance, video reuse, a real positive and a real
negative pair for the same query sign, and how an ID maps to a video file (wpp.data.video_index).
"""
from __future__ import annotations

from _common import KEY, banner, example_pairs, video_path

import pandas as pd
from wpp.data import CSV, load_split


def main():
    banner("STAGE 1-2 · dataset (src/wpp/data.py: CSV, load_split, video_index)")
    for sp in ("train", "val", "test"):
        raw = load_split(sp, dedupe=False); uniq = load_split(sp)
        print(f"\n[{sp}] {CSV[sp].relative_to(CSV[sp].parents[3])}")
        print(f"  columns      : {list(raw.columns)}")
        print(f"  rows         : {len(raw):,}   unique (sentence, query) pairs: {len(uniq):,}   exact duplicate rows: {len(raw) - len(uniq)}")
        print(f"  unique videos: {raw.query_id.nunique():,} queries, {raw.sentence_id.nunique():,} sentences")
        if "is_present" in raw:
            vc = raw.is_present.value_counts().sort_index()
            conflicts = int((raw.groupby(KEY).is_present.nunique() > 1).sum())
            print(f"  labels       : 0 -> {vc[0]:,}   1 -> {vc[1]:,}   (pairs with conflicting duplicate labels: {conflicts})")
            print(f"  reuse        : a query video appears in {raw.groupby('query_id').size().mean():.1f} pairs on average, "
                  f"a sentence video in {raw.groupby('sentence_id').size().mean():.1f}")
        else:
            print("  labels       : NONE (hidden by the organisers) -> cannot be evaluated internally")
    tr = load_split("train"); va = load_split("val")
    print(f"\n[val vs train] val queries seen in train: {va.query_id.isin(tr.query_id).mean():.1%}; "
          f"val sentences seen in train: {va.sentence_id.isin(tr.sentence_id).mean():.1%}; "
          f"val pairs that repeat a train pair: {len(va.merge(tr[KEY], on=KEY))}")
    print("\nfirst 5 training rows (exactly as in the CSV):")
    print(load_split("train", dedupe=False).head(5).to_string(index=False))

    banner("STAGE 1 · one real positive and one real negative pair for the SAME query sign (fold-0 dev pairs)")
    ex = example_pairs()
    for name in ("clear_pos", "clear_neg"):
        s, q, y = ex[name]
        print(f"  {name:9s}: query {q} + sentence {s}  ->  is_present = {y}")
        print(f"             query file   : {video_path('query', q)}")
        print(f"             sentence file: {video_path('sentence', s)}")
    q = ex["clear_pos"][1]
    sub = tr[tr.query_id == q]
    print(f"\n  query {q} occurs in {len(sub)} training pairs: {int(sub.is_present.sum())} positive, {int((1 - sub.is_present).sum())} negative")
    print("  -> the label belongs to the PAIR, not to a video; the same query is 1 with some sentences and 0 with others.")
    print("  -> the sentence ID prefix before '_clip_' is the source broadcast (used for same-source exclusion):",
          ex["clear_pos"][0].rsplit("_clip_", 1)[0])


if __name__ == "__main__":
    main()
