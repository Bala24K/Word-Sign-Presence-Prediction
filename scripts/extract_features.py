"""Resumable landmark extraction over unique videos.

Examples:
  python scripts/extract_features.py --splits train --kinds query --limit 20 --workers 4
  python scripts/extract_features.py --splits train val test --workers 8
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wpp.data import MANIFESTS, split_ids, video_index  # noqa: E402
from wpp.extract import process_one, write_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--kinds", nargs="+", default=["query", "sentence"])
    ap.add_argument("--version", default="holistic_v1")
    ap.add_argument("--target-fps", type=float, default=15.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="max videos per kind (smoke tests)")
    a = ap.parse_args()

    idx = video_index()
    jobs = []
    for kind in a.kinds:
        ids = sorted({v for s in a.splits for v in split_ids(s)[kind]})
        if a.limit:
            ids = ids[: a.limit]
        missing = [v for v in ids if (kind, v) not in idx]
        if missing:
            print(f"WARNING {len(missing)} {kind} ids without video, e.g. {missing[:3]}")
        jobs += [(kind, v, str(idx[(kind, v)]), a.version, a.target_fps) for v in ids if (kind, v) in idx]
    # longest-first is unknown; interleave kinds for steadier throughput
    write_config(a.version, a.target_fps)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    log = MANIFESTS / f"extract_{a.version}.jsonl"
    print(f"{len(jobs)} videos, {a.workers} workers, target_fps={a.target_fps}", flush=True)
    t0, n, frames, counts = time.time(), 0, 0, {"ok": 0, "cached": 0, "fail": 0}
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=200) as pool, open(log, "a") as f:
        for r in pool.imap_unordered(process_one, jobs, chunksize=2):
            n += 1
            counts[r["status"]] += 1
            frames += r.get("T", 0)
            if r["status"] != "cached":
                f.write(json.dumps(r) + "\n")
                f.flush()
            if n % 50 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"[{n}/{len(jobs)}] {counts} {el:.0f}s  {frames/max(el,1e-9):.1f} frames/s "
                      f"ETA {(len(jobs)-n)*el/n/60:.1f} min", flush=True)
    print("done", counts, f"{time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
