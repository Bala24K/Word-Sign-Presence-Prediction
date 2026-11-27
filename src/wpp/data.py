
from __future__ import annotations

import pathlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FEATURES = PROCESSED / "features"
MANIFESTS = PROCESSED / "manifests"

CSV = {
    "train": RAW / "train" / "train_dataset_final.csv",
    "val": RAW / "val" / "val_WPP.csv",
    "test": RAW / "test" / "test_WPP.csv",
}
KINDS = ("query", "sentence")


def load_split(split: str, dedupe: bool = True) -> pd.DataFrame:
    """Load an annotation CSV. Labels exist only for train. Row order is preserved."""
    df = pd.read_csv(CSV[split], dtype={"sentence_id": str, "query_id": str})
    if dedupe:
        df = df.drop_duplicates(["sentence_id", "query_id"]).reset_index(drop=True)
    return df


@lru_cache(maxsize=1)
def video_index() -> dict[tuple[str, str], pathlib.Path]:
    """Map (kind, video_id) -> one path. Searches nested folders of all splits."""
    idx: dict[tuple[str, str], pathlib.Path] = {}
    for split in ("train", "val", "test"):
        for kind in KINDS:
            for d in (RAW / split).glob(f"*_{kind}_videos"):
                for p in d.rglob("*.mp4"):
                    idx.setdefault((kind, p.stem), p)
    return idx


def feature_path(kind: str, vid: str, version: str) -> pathlib.Path:
    return FEATURES / version / kind / f"{vid}.npz"


@dataclass
class Holistic:
    """Raw per-frame landmarks for one video (NaN = not detected)."""
    pose: np.ndarray   # (T, 33, 4) x, y, z, visibility  (image-normalized coords)
    lh: np.ndarray     # (T, 21, 3)
    rh: np.ndarray     # (T, 21, 3)
    face: np.ndarray   # (T, F, 3) reduced face subset
    fps: float         # effective fps of the stored frames
    src_fps: float
    n_src_frames: int

    @property
    def T(self) -> int:
        return self.pose.shape[0]


def load_holistic(kind: str, vid: str, version: str) -> Holistic:
    z = np.load(feature_path(kind, vid, version))
    return Holistic(z["pose"], z["lh"], z["rh"], z["face"], float(z["fps"]),
                    float(z["src_fps"]), int(z["n_src_frames"]))


def split_ids(split: str) -> dict[str, list[str]]:
    df = load_split(split)
    return {"query": sorted(df.query_id.unique()), "sentence": sorted(df.sentence_id.unique())}
