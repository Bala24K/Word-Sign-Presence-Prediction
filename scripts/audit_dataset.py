"""Read-only dataset + environment audit for WSLP 2026 WPP.

Supported layouts (may be mixed):
  * split directories   <root>/<Split-Dir>/*.csv + *.zip and/or extracted video folders
  * flat root           <root>/train_dataset_final.csv + <root>/train_query_videos/... (extracted MP4s)
Video sources are either ZIP archives or extracted directories (searched recursively, so extra
nesting such as train_query_videos/train_query_videos/*.mp4 is fine).

Never writes inside --root. ZIP members are only streamed to a system temp directory for metadata
sampling and deleted immediately; extracted videos are opened in place, read-only. No feature
extraction, no MediaPipe, no training.

Git Bash (from the project root, venv active):
    python scripts/audit_dataset.py --root data/raw --out reports/dataset_audit.md
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata as md
import importlib.util
import itertools
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

SCRIPT_VERSION = "3.0"
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
NULL_TOKENS = {"", "nan", "none", "null", "na", "n/a"}
ID_COLS = ("sentence_id", "query_id")
LABEL_COL = "is_present"
LABEL_MAP = {"0": 0, "1": 1, "0.0": 0, "1.0": 1}
JUNK_BASENAMES = {".ds_store", "thumbs.db", "desktop.ini"}


# ----------------------------------------------------------------- helpers
class Findings:
    """Collects warnings by category; levels: ERROR > WARN > INFO."""

    def __init__(self):
        self.items = []

    def add(self, category, level, msg):
        self.items.append((category, level, msg))

    def count(self, level):
        return sum(1 for _, l, _ in self.items if l == level)


def fmt_bytes(n):
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "n/a"


def examples(items, k):
    items = sorted(items, key=str)
    s = ", ".join(str(x) for x in items[:k])
    return s + (f", ... (+{len(items) - k} more)" if len(items) > k else "")


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x).replace("|", "\\|") for x in r) + " |")
    return out


def norm_id(x):
    """Strip whitespace and a trailing video extension so CSV ids and file stems are comparable."""
    s = str(x).strip()
    low = s.lower()
    for e in VIDEO_EXTS:
        if low.endswith(e):
            return s[: -len(e)]
    return s


def is_null(series):
    return series.str.strip().str.lower().isin(NULL_TOKENS)


def split_rank(name):
    n = name.lower()
    return 0 if "train" in n else 1 if "val" in n else 2 if "test" in n else 3


def is_test_like(name):
    return "test" in name.lower()


def split_tag(name):
    """Map a file/dir name to train / validation / test, or None."""
    n = name.lower()
    if "train" in n:
        return "train"
    if "val" in n:
        return "validation"
    if "test" in n:
        return "test"
    return None


def is_reference_csv(name):
    return "submission" in name.lower()


def find_files(d, exts):
    """Recursive, case-insensitive, deterministic file search (read-only)."""
    out = []
    for dp, dn, fn in os.walk(d):
        dn[:] = sorted(x for x in dn if not x.startswith("."))
        out += [Path(dp) / f for f in sorted(fn) if f.lower().endswith(exts)]
    return out


def has_ext(d, exts):
    for dp, dn, fn in os.walk(d):
        dn[:] = [x for x in dn if not x.startswith(".")]
        if any(f.lower().endswith(exts) for f in fn):
            return True
    return False


def crc32_file(path):
    c = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            c = zlib.crc32(chunk, c)
    return c & 0xFFFFFFFF


# ------------------------------------------------------------- environment
def audit_env(F, root, need_cv2):
    lines = []
    rows = [("Python", f"{sys.version.split()[0]} ({platform.python_implementation()})"),
            ("Platform", platform.platform()),
            ("Interpreter", sys.executable),
            ("Virtual env active", str(sys.prefix != getattr(sys, "base_prefix", sys.prefix))),
            ("CPU logical cores", os.cpu_count())]
    try:
        import psutil
        rows.append(("RAM total / available",
                     f"{fmt_bytes(psutil.virtual_memory().total)} / {fmt_bytes(psutil.virtual_memory().available)}"))
    except Exception:
        rows.append(("RAM", "not reported (psutil not installed)"))
    try:
        rows.append(("Free disk at dataset root", fmt_bytes(shutil.disk_usage(root).free)))
        rows.append(("Free disk at temp dir", fmt_bytes(shutil.disk_usage(tempfile.gettempdir()).free)))
    except Exception:
        pass

    pkgs = [("numpy", ["numpy"]), ("pandas", ["pandas"]), ("scipy", ["scipy"]),
            ("sklearn", ["scikit-learn"]), ("matplotlib", ["matplotlib"]),
            ("cv2", ["opencv-python", "opencv-python-headless", "opencv-contrib-python"]),
            ("torch", ["torch"]), ("mediapipe", ["mediapipe"]),
            ("ultralytics", ["ultralytics"]), ("psutil", ["psutil"])]
    for mod, dists in pkgs:
        if importlib.util.find_spec(mod) is None:
            rows.append((f"pkg: {mod}", "NOT installed"))
            continue
        ver = None
        for d in dists:
            try:
                ver = md.version(d)
                break
            except md.PackageNotFoundError:
                pass
        rows.append((f"pkg: {mod}", ver or "installed (version unknown)"))

    cuda_ok = None
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch
            cuda_ok = torch.cuda.is_available()
            rows.append(("torch / CUDA build", f"{torch.__version__} / {torch.version.cuda}"))
            rows.append(("torch.cuda.is_available()", str(cuda_ok)))
            if cuda_ok:
                p = torch.cuda.get_device_properties(0)
                rows.append(("CUDA device 0", f"{p.name}, {p.total_memory / 2**30:.1f} GiB, "
                                             f"capability {p.major}.{p.minor}"))
        except Exception as e:  # noqa: BLE001
            F.add("Environment", "WARN", f"torch is installed but failed to import/query: {type(e).__name__}: {e}")
    else:
        F.add("Environment", "INFO", "PyTorch is not installed (not needed for the audit; needed for the learned-model stage).")
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
        rows.append(("nvidia-smi", (r.stdout.strip() or r.stderr.strip() or "no output")))
    except Exception as e:  # noqa: BLE001
        rows.append(("nvidia-smi", f"unavailable ({type(e).__name__})"))
    if cuda_ok is False:
        F.add("Environment", "INFO", "torch is installed but CUDA is not usable (CPU-only build, driver, or no NVIDIA GPU).")
    if need_cv2 and importlib.util.find_spec("cv2") is None:
        F.add("Environment", "WARN", "OpenCV (cv2) missing: video metadata sampling will be skipped.")
    lines += md_table(["Item", "Value"], rows)
    return lines


# -------------------------------------------------------------------- CSVs
def read_csv(path):
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, dtype=str, keep_default_na=False, encoding=enc), enc, None
        except UnicodeDecodeError:
            continue
        except Exception as e:  # noqa: BLE001
            return None, None, f"{type(e).__name__}: {e}"
    return None, None, "could not decode"


def resolve_cols(df, F, where):
    cm = {}
    for want in (*ID_COLS, LABEL_COL):
        if want in df.columns:
            cm[want] = want
            continue
        loose = [c for c in df.columns if c.strip().lower() == want]
        if loose:
            cm[want] = loose[0]
            F.add("Data quality", "WARN", f"{where}: column {loose[0]!r} only loosely matches {want!r} (case/whitespace).")
    return cm


def analyze_csv(path, rel, split, F):
    info = dict(path=path, rel=rel, split=split, error=None, rows=0, columns=[], cm={}, candidate=False,
                clean=None, stats={})
    df, enc, err = read_csv(path)
    where = f"{split}/{rel}"
    if err:
        info["error"] = err
        F.add("Data quality", "ERROR", f"{where}: cannot read CSV ({err}).")
        return info
    if enc != "utf-8-sig":
        F.add("Data quality", "INFO", f"{where}: not UTF-8; decoded as {enc}.")
    info["rows"], info["columns"] = len(df), list(df.columns)
    cm = resolve_cols(df, F, where)
    info["cm"] = cm
    info["candidate"] = all(c in cm for c in ID_COLS)
    if not info["candidate"]:
        return info

    st = {}
    raw = {c: df[cm[c]] for c in ID_COLS}
    nulls = {c: int(is_null(raw[c]).sum()) for c in ID_COLS}
    ids = {}
    for c in ID_COLS:
        nl = is_null(raw[c])
        ids[c] = raw[c].map(norm_id).where(~nl)
        padded = int(((raw[c] != raw[c].str.strip()) & ~nl).sum())
        ext = int((raw[c].str.strip().str.lower().str.endswith(VIDEO_EXTS) & ~nl).sum())
        if padded:
            F.add("Data quality", "WARN", f"{where}: {padded} {c} values have leading/trailing whitespace (stripped for analysis).")
        if ext:
            F.add("Data quality", "INFO", f"{where}: {ext} {c} values include a video extension (stripped for matching).")

    has_label = LABEL_COL in cm
    if has_label:
        lab_raw = df[cm[LABEL_COL]].str.strip()
        lab_null = is_null(df[cm[LABEL_COL]])
        lab = lab_raw.map(LABEL_MAP)
        invalid = (~lab_null) & lab.isna()
        st["label_null"], st["label_invalid"] = int(lab_null.sum()), int(invalid.sum())
        st["pos"], st["neg"] = int((lab == 1).sum()), int((lab == 0).sum())
        st["invalid_values"] = Counter(lab_raw[invalid]).most_common(5)
        if st["label_null"]:
            F.add("Data quality", "WARN", f"{where}: {st['label_null']} null {LABEL_COL} values.")
        if st["label_invalid"]:
            F.add("Data quality", "WARN", f"{where}: {st['label_invalid']} invalid {LABEL_COL} values "
                                           f"(not 0/1), most common: {st['invalid_values']}.")
    else:
        lab, lab_raw = pd.Series(np.nan, index=df.index), pd.Series("", index=df.index)
        lvl = "INFO" if is_test_like(split) else "WARN"
        F.add("Data quality", lvl, f"{where}: no {LABEL_COL} column"
              + (" (expected for a hidden-label test split)." if lvl == "INFO" else " in a non-test split."))
    st["nulls"] = nulls
    for c in ID_COLS:
        if nulls[c]:
            F.add("Data quality", "WARN", f"{where}: {nulls[c]} null {c} values.")

    clean = pd.DataFrame({"sid": ids["sentence_id"], "qid": ids["query_id"], "label": lab, "lab_raw": lab_raw})
    valid = clean.dropna(subset=["sid", "qid"])
    st["unique_sid"], st["unique_qid"] = valid["sid"].nunique(), valid["qid"].nunique()
    st["rows_valid_ids"] = len(valid)
    st["exact_dup_extra"] = int(valid.duplicated(["sid", "qid", "lab_raw"]).sum())
    g = valid.groupby(["sid", "qid"], sort=False)
    size = g.size()
    dup = size > 1
    st["dup_pairs"], st["rows_in_dup"] = int(dup.sum()), int(size[dup].sum())
    st["dup_extra_rows"] = st["rows_in_dup"] - st["dup_pairs"]
    nun = g["label"].nunique()
    st["conflicting"] = int(((nun > 1) & dup).sum())
    info["clean"], info["valid"], info["stats"] = clean, valid, st
    if st["dup_pairs"]:
        F.add("Data quality", "WARN",
              f"{where}: {st['dup_pairs']} unique (sentence, query) pairs occur more than once "
              f"({st['rows_in_dup']} rows; {st['dup_extra_rows']} redundant rows; "
              f"{st['exact_dup_extra']} are exact duplicate rows incl. label); "
              f"{st['conflicting']} of these pairs have CONFLICTING labels.")
    if st["conflicting"]:
        F.add("Data quality", "ERROR" if has_label else "WARN",
              f"{where}: {st['conflicting']} pairs carry conflicting labels; decide a de-duplication policy before training.")
    return info


def select_annotation(split, infos, overrides, F):
    cands = [i for i in infos if i["candidate"]]
    for i in infos:
        if not i["candidate"] and not i["error"]:
            F.add("Annotation selection", "INFO", f"{split}/{i['rel']}: not an annotation file "
                  f"(columns: {i['columns']}).")
    forced = [i for i in cands if any(o in (i["rel"], Path(i["rel"]).name) for o in overrides.get(split, []))]
    if forced:
        if len(forced) > 1:
            F.add("Annotation selection", "ERROR", f"{split}: --select matched several files; be more specific.")
            return None
        F.add("Annotation selection", "INFO", f"{split}: annotation file chosen by --select: {forced[0]['rel']}.")
        return forced[0]
    if not cands:
        F.add("Annotation selection", "ERROR", f"{split}: no CSV with both sentence_id and query_id found; "
              "ID/archive checks for this split are skipped.")
        return None
    if len(cands) == 1:
        return cands[0]
    detail = []
    for a, b in itertools.combinations(cands, 2):
        pa = set(zip(a["valid"]["sid"], a["valid"]["qid"]))
        pb = set(zip(b["valid"]["sid"], b["valid"]["qid"]))
        detail.append(f"{a['rel']} vs {b['rel']}: {len(pa & pb)} shared pairs "
                      f"(of {len(pa)} / {len(pb)})")
    F.add("Annotation selection", "ERROR",
          f"{split}: AMBIGUOUS - {len(cands)} CSVs look like annotation files "
          f"({', '.join(c['rel'] + ' [' + str(c['rows']) + ' rows]' for c in cands)}). "
          f"Nothing was selected, so archive/overlap checks for this split are skipped. "
          f"Pair overlap: {'; '.join(detail)}. Re-run with --select \"{split}=<file name>\".")
    return None


# ----------------------------------------------------------- video sources
def new_source(kind, path, rel, split):
    return dict(kind=kind, path=path, rel=rel, split=split, disk=0, error=None, videos=[], ext=Counter(),
                junk=0, uncompressed=0, collisions={}, top_dirs=Counter(), leaf_dirs=Counter(), nested=False,
                max_depth=0)


def finish_source(a, F):
    """Findings shared by ZIP and directory sources."""
    where = f"{a['split']}/{a['rel']}"
    c = Counter(v["nid"] for v in a["videos"])
    a["collisions"] = {k: n for k, n in c.items() if n > 1}
    a["max_depth"] = max((len(PurePosixPath(v["name"]).parts) - 1 for v in a["videos"]), default=0)
    if a["collisions"]:
        F.add("Video sources", "WARN", f"{where}: {len(a['collisions'])} duplicate video stems (same id in more than one "
                                       f"file/folder, e.g. {examples(a['collisions'], 3)}); id -> file mapping is ambiguous.")
    if a["junk"]:
        F.add("Video sources", "INFO", f"{where}: {a['junk']} junk entries ignored (__MACOSX, ._*, .DS_Store, Thumbs.db).")
    nonvid = {e: n for e, n in a["ext"].items() if e not in VIDEO_EXTS}
    if nonvid:
        F.add("Video sources", "INFO", f"{where}: non-video files present: {nonvid}.")
    if a["nested"]:
        tops = list(a["top_dirs"])
        if a["kind"] == "dir" and len(tops) == 1 and tops[0].lower() == a["path"].name.lower():
            F.add("Video sources", "INFO", f"{where}: extra nested level `{tops[0]}/{tops[0]}/` detected and handled "
                                           "(ids come from file stems, not from folders).")
        else:
            F.add("Video sources", "INFO", f"{where}: videos are in sub-folders (depth {a['max_depth']}): "
                                           f"{dict(a['top_dirs'].most_common(5))}.")
    if not a["videos"]:
        F.add("Video sources", "ERROR", f"{where}: contains no video files.")


def scan_zip(path, rel, split, F):
    a = new_source("zip", path, rel, split)
    a["disk"] = path.stat().st_size
    try:
        with zipfile.ZipFile(path) as zf:
            for zi in zf.infolist():
                if zi.is_dir():
                    continue
                name = zi.filename.replace("\\", "/")
                parts = PurePosixPath(name).parts
                base = parts[-1].lower()
                if "__macosx" in [x.lower() for x in parts] or base.startswith("._") or base in JUNK_BASENAMES:
                    a["junk"] += 1
                    continue
                suffix = PurePosixPath(name).suffix.lower()
                a["ext"][suffix or "(none)"] += 1
                a["uncompressed"] += zi.file_size
                a["top_dirs"][parts[0] if len(parts) > 1 else "(root)"] += 1
                if len(parts) > 1:
                    a["nested"] = True
                if suffix in VIDEO_EXTS:
                    a["videos"].append(dict(zipname=zi.filename, name=name, nid=norm_id(PurePosixPath(name).stem),
                                            size=zi.file_size, crc=zi.CRC))
    except zipfile.BadZipFile as e:
        a["error"] = f"BadZipFile: {e}"
        F.add("Video sources", "ERROR", f"{split}/{rel}: not a valid ZIP ({e}).")
        return a
    finish_source(a, F)
    return a


def scan_dir(path, rel, split, F, hash_dirs=False):
    """Recursive, read-only scan of an extracted video directory."""
    a = new_source("dir", path, rel, split)
    try:
        for dp, dn, fn in os.walk(path):
            dn[:] = sorted(x for x in dn if not x.startswith(".") and x.lower() != "__macosx")
            for f in sorted(fn):
                full = Path(dp) / f
                if f.startswith("._") or f.lower() in JUNK_BASENAMES:
                    a["junk"] += 1
                    continue
                relp = full.relative_to(path).as_posix()
                parts = PurePosixPath(relp).parts
                size = full.stat().st_size
                suffix = full.suffix.lower()
                a["ext"][suffix or "(none)"] += 1
                a["disk"] += size
                a["uncompressed"] += size
                a["top_dirs"][parts[0] if len(parts) > 1 else "(root)"] += 1
                if len(parts) > 1:
                    a["nested"] = True
                if suffix in VIDEO_EXTS:
                    a["leaf_dirs"][PurePosixPath(relp).parent.as_posix()] += 1
                    a["videos"].append(dict(zipname=None, name=relp, nid=norm_id(full.stem), size=size,
                                            crc=crc32_file(full) if hash_dirs else None))
    except OSError as e:
        a["error"] = f"{type(e).__name__}: {e}"
        F.add("Video sources", "ERROR", f"{split}/{rel}: cannot read directory ({a['error']}).")
        return a
    finish_source(a, F)
    return a


def associate(arch, sel, F):
    """Decide which annotation column a video source belongs to by id intersection (name is only a cross-check)."""
    S = {v["nid"] for v in arch["videos"]}
    hits = {c: len(S & sel["sets"][c]) for c in ID_COLS}
    name = arch["path"].name.lower()
    hint = "query_id" if "query" in name else "sentence_id" if "sentence" in name else None
    where = f"{arch['split']}/{arch['rel']}"
    best = max(hits, key=hits.get)
    col = best if hits[best] > 0 and (hits["sentence_id"] != hits["query_id"]) else None
    arch["hits"], arch["hint"], arch["assoc"] = hits, hint, col
    if col is None:
        F.add("Video sources", "ERROR",
              f"{where}: could not associate with an annotation column (matches: sentence_id={hits['sentence_id']}, "
              f"query_id={hits['query_id']}). Sample video ids: {examples(S, 3)}; sample CSV ids: "
              f"{examples(sel['sets']['sentence_id'] | sel['sets']['query_id'], 3)}.")
    elif hint and hint != col:
        F.add("Video sources", "ERROR", f"{where}: name suggests {hint} but ids match {col} "
                                         f"(matches: {hits}). Source may be mislabeled or the CSV columns swapped.")
    elif hint is None:
        F.add("Video sources", "INFO", f"{where}: name gives no hint; associated with {col} purely by id matching.")
    other = [c for c in ID_COLS if c != col]
    if col and other and hits[other[0]] > 0:
        F.add("Video sources", "INFO", f"{where}: {hits[other[0]]} video ids also appear in {other[0]} "
                                       f"(sentence and query id namespaces overlap).")


# ------------------------------------------------------- video sampling
def pick_indices(n, k):
    if n <= k:
        return list(range(n))
    return sorted({int(round(x)) for x in np.linspace(0, n - 1, k)})


def probe_video(cv2, path, rec):
    cap = cv2.VideoCapture(str(path))
    rec["opened"] = bool(cap.isOpened())
    if rec["opened"]:
        rec.update(w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                   fps=float(cap.get(cv2.CAP_PROP_FPS)), frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        ok, _ = cap.read()
        rec["decoded"] = bool(ok)
    cap.release()


def sample_source(arch, k):
    import cv2
    vids = sorted(arch["videos"], key=lambda v: v["name"])
    out = []

    def new_rec(i, v):
        return dict(index=i, name=v["name"], size=v["size"], opened=False, decoded=False, w=None, h=None,
                    fps=None, frames=None, error=None)

    if arch["kind"] == "dir":  # opened in place, read-only
        for i in pick_indices(len(vids), k):
            v = vids[i]
            rec = new_rec(i, v)
            try:
                probe_video(cv2, arch["path"].joinpath(*PurePosixPath(v["name"]).parts), rec)
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {e}"
            out.append(rec)
        return out
    with zipfile.ZipFile(arch["path"]) as zf, tempfile.TemporaryDirectory(prefix="wpp_audit_") as td:
        for i in pick_indices(len(vids), k):
            v = vids[i]
            tmp = Path(td) / f"sample_{i}{PurePosixPath(v['name']).suffix.lower()}"
            rec = new_rec(i, v)
            try:
                with zf.open(v["zipname"]) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                probe_video(cv2, tmp, rec)
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {e}"
            finally:
                try:
                    tmp.unlink()
                except OSError:
                    pass
            out.append(rec)
    return out


# ------------------------------------------------------------- discovery
def discover(root, F):
    """Group CSVs, ZIPs and extracted video folders into per-split 'units'. Nothing is invented."""
    units, root_files, flat_dirs = {}, [], []
    subdirs = sorted([d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")], key=lambda d: d.name)
    for d in subdirs:
        if has_ext(d, (".csv", ".zip")):
            kids = [c for c in sorted(d.iterdir()) if c.is_dir() and not c.name.startswith(".") and has_ext(c, VIDEO_EXTS)]
            units[d.name] = dict(base=d, mode="split directory", csvs=find_files(d, (".csv",)),
                                 zips=find_files(d, (".zip",)), dirs=kids)
        elif has_ext(d, VIDEO_EXTS):
            flat_dirs.append(d)
        else:
            F.add("Splits", "INFO", f"{d.name}/: contains no CSV, ZIP or video files; ignored.")
    items = [("csvs", p) for p in sorted(root.iterdir()) if p.is_file() and p.suffix.lower() == ".csv"]
    items += [("zips", p) for p in sorted(root.iterdir()) if p.is_file() and p.suffix.lower() == ".zip"]
    items += [("dirs", d) for d in flat_dirs]
    groups, untagged = {}, []
    for kind, p in items:
        if kind == "csvs" and is_reference_csv(p.name):
            root_files.append(p)
            continue
        tag = split_tag(p.name)
        if tag:
            groups.setdefault(tag, dict(csvs=[], zips=[], dirs=[]))[kind].append(p)
        else:
            untagged.append((kind, p))
    if untagged and not groups and not units:
        g = groups.setdefault("(root)", dict(csvs=[], zips=[], dirs=[]))
        for kind, p in untagged:
            g[kind].append(p)
        F.add("Splits", "INFO", "No file or folder name mentions train/validation/test; everything under the root "
                                "is treated as one unnamed split '(root)'.")
    else:
        for kind, p in untagged:
            if kind == "csvs":
                root_files.append(p)
                F.add("Splits", "INFO", f"{p.name}: root-level CSV not assigned to any split (no train/val/test in its "
                                        "name); listed in 1.9 but not used as annotation.")
            else:
                F.add("Splits", "WARN", f"{p.name}: root-level {'archive' if kind == 'zips' else 'video folder'} not "
                                        "assigned to any split (no train/val/test in its name); NOT audited.")
    for tag, g in groups.items():
        key = tag if tag not in units else f"{tag} (root-level)"
        units[key] = dict(base=root, mode="flat (files directly under root)", **g)
    return units, root_files


def unit_tags(name, u):
    names = [name] + [p.name for p in u["csvs"] + u["zips"] + u["dirs"]]
    return {split_tag(n) for n in names} - {None}


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="Folder holding the CSVs / video folders / split directories")
    ap.add_argument("--out", default="reports/dataset_audit.md")
    ap.add_argument("--sample-per-source", "--sample-per-zip", dest="sample_per_source", type=int, default=5,
                    help="videos sampled per ZIP/directory (0 = skip)")
    ap.add_argument("--max-examples", type=int, default=5)
    ap.add_argument("--select", action="append", default=[], metavar="SPLIT=FILE",
                    help="resolve ambiguous annotation CSV, e.g. --select train=train_dataset_final.csv")
    ap.add_argument("--hash-dirs", action="store_true",
                    help="CRC32 every video in extracted directories (reads all bytes; only needed to compare "
                         "content across splits)")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        sys.exit(f"--root is not a directory: {root}")
    if (root / "Shared_task_WPP").is_dir() and not list(root.glob("*/*.csv")) and not list(root.glob("*.csv")):
        root = root / "Shared_task_WPP"
    out = Path(args.out).expanduser().resolve()
    try:
        out.relative_to(root)
        sys.exit("Refusing to write the report inside the dataset root (dataset must stay read-only).")
    except ValueError:
        pass
    overrides = defaultdict(list)
    for sel_arg in args.select:
        if "=" not in sel_arg:
            sys.exit(f"--select expects SPLIT=FILE, got {sel_arg!r}")
        k, v = sel_arg.split("=", 1)
        overrides[k.strip()].append(v.strip())

    F = Findings()
    env_lines = audit_env(F, root, args.sample_per_source > 0)
    units, root_files = discover(root, F)
    _rank = {"train": 0, "validation": 1, "test": 2}
    units = dict(sorted(units.items(), key=lambda kv: (min((_rank[t] for t in unit_tags(*kv)), default=3), kv[0])))
    if not units:
        F.add("Splits", "ERROR", "No CSV, ZIP or video folders found under the root. Check --root.")

    S = {}
    for name, u in units.items():
        base = u["base"]
        rel = lambda p: p.relative_to(base).as_posix()  # noqa: E731
        loose = [p for p in base.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS] if u["mode"] == "split directory" else []
        if loose:
            F.add("Video sources", "INFO", f"{name}: {len(loose)} loose video files directly in the split folder (not audited).")
        infos = [analyze_csv(p, rel(p), name, F) for p in u["csvs"]]
        if not u["csvs"]:
            F.add("Data quality", "ERROR", f"{name}: no CSV files found.")
        sel = select_annotation(name, infos, overrides, F)
        if sel:
            sel["sets"] = {"sentence_id": set(sel["valid"]["sid"]), "query_id": set(sel["valid"]["qid"])}
        srcs = [scan_zip(p, rel(p), name, F) for p in u["zips"]]
        srcs += [scan_dir(p, rel(p), name, F, args.hash_dirs) for p in u["dirs"]]
        if not srcs:
            F.add("Video sources", "WARN", f"{name}: no video sources (ZIP archives or extracted video folders) found.")
        if sel:
            for a in srcs:
                if not a["error"] and a["videos"]:
                    associate(a, sel, F)
        S[name] = dict(unit=u, infos=infos, sel=sel, srcs=srcs, tags=unit_tags(name, u))

    # ---- which standard splits exist (no invention)
    split_rows = []
    for exp in ("train", "validation", "test"):
        ms = [n for n, sp in S.items() if exp in sp["tags"]]
        if not ms:
            split_rows.append((exp, "NOT FOUND", "-", "-", "-"))
            F.add("Splits", "INFO", f"No {exp} data found under the root; nothing was audited or inferred for it."
                  + (" Threshold tuning and cross-split leakage checks need validation data." if exp == "validation" else "")
                  + (" (Test labels may be hidden by the organisers anyway.)" if exp == "test" else ""))
            continue
        for n in ms:
            sp = S[n]
            have_csv = bool(sp["sel"])
            have_vid = any(a.get("assoc") for a in sp["srcs"])
            status = ("PRESENT" if have_csv and have_vid else "PARTIAL: annotation only" if have_csv
                      else "PARTIAL: video sources only" if sp["srcs"] and not sp["infos"] else
                      "PARTIAL: annotation ambiguous/unusable" if sp["infos"] else "PARTIAL")
            split_rows.append((exp, status, sp["sel"]["rel"] if sp["sel"] else "(none selected)",
                               "; ".join(f"{a['rel']} [{a['kind']}]" for a in sp["srcs"]) or "(none)",
                               f"{sp['unit']['mode']}; unit '{n}'"))
    for n, sp in S.items():
        if not sp["tags"]:
            split_rows.append((f"unnamed split {n}", "audited", sp["sel"]["rel"] if sp["sel"] else "(none selected)",
                               "; ".join(f"{a['rel']} [{a['kind']}]" for a in sp["srcs"]) or "(none)",
                               f"{sp['unit']['mode']}; unit '{n}'"))

    # ---- per (split, column) coverage
    cover_rows = []
    for name, sp in S.items():
        sel = sp["sel"]
        if not sel:
            continue
        missing_by_col = {}
        for col in ID_COLS:
            al = [a for a in sp["srcs"] if a.get("assoc") == col]
            ids = sel["sets"][col]
            if not al:
                F.add("Video sources", "WARN", f"{name}: no video source associated with {col} ({len(ids)} ids unmatched).")
                continue
            if len(al) > 1:
                F.add("Video sources", "WARN", f"{name}: {len(al)} sources associated with {col}: "
                                               f"{[a['rel'] for a in al]}; coverage computed over their union.")
            stems = {v["nid"] for a in al for v in a["videos"]}
            missing, unref = ids - stems, stems - ids
            missing_by_col[col] = missing
            cover_rows.append((name, col, len(ids), ", ".join(a["rel"] for a in al), len(ids & stems),
                               len(missing), len(unref)))
            if missing:
                F.add("Video sources", "ERROR", f"{name}: {len(missing)} {col} values have no video file "
                                                f"(e.g. {examples(missing, args.max_examples)}).")
            if unref:
                F.add("Video sources", "INFO", f"{name}: {len(unref)} video files in the {col} source(s) are not referenced "
                                               f"by the annotation CSV (e.g. {examples(unref, args.max_examples)}).")
        if missing_by_col:
            v = sel["valid"]
            bad = pd.Series(False, index=v.index)
            if "sentence_id" in missing_by_col:
                bad |= v["sid"].isin(missing_by_col["sentence_id"])
            if "query_id" in missing_by_col:
                bad |= v["qid"].isin(missing_by_col["query_id"])
            if int(bad.sum()):
                F.add("Video sources", "ERROR", f"{name}: {int(bad.sum())} annotation rows reference at least one missing video.")

    # ---- video metadata sampling
    if args.sample_per_source > 0 and importlib.util.find_spec("cv2") is not None:
        for sp in S.values():
            for a in sp["srcs"]:
                if a["videos"] and not a["error"]:
                    a["samples"] = sample_source(a, args.sample_per_source)
                    bad = [x for x in a["samples"] if not x["opened"] or not x["decoded"] or x["error"]]
                    if bad:
                        F.add("Video metadata", "ERROR", f"{a['split']}/{a['rel']}: {len(bad)} of {len(a['samples'])} sampled "
                                                          f"videos failed to open/decode: {[b['name'] for b in bad][:3]}.")
                    zero = [x for x in a["samples"] if x["decoded"] and (not x["frames"] or not x["fps"])]
                    if zero:
                        F.add("Video metadata", "WARN", f"{a['split']}/{a['rel']}: {len(zero)} sampled videos report "
                                                         "0 frames or 0 fps in container metadata.")

    # ---- cross-split overlap (overlap is reported separately from leakage verdicts)
    labeled = [n for n, sp in S.items() if sp["sel"]]
    ov_rows, pair_rows, content_rows = [], [], []
    for a, b in itertools.combinations(labeled, 2):
        for col in ID_COLS:
            A, B = S[a]["sel"]["sets"][col], S[b]["sel"]["sets"][col]
            inter = A & B
            ov_rows.append((col, a, b, len(A), len(B), len(inter), pct(len(inter), len(A)), pct(len(inter), len(B))))
        va, vb = S[a]["sel"]["valid"], S[b]["sel"]["valid"]
        la = va.groupby(["sid", "qid"])["label"].agg(lambda x: frozenset(x.dropna().astype(int)))
        lb = vb.groupby(["sid", "qid"])["label"].agg(lambda x: frozenset(x.dropna().astype(int)))
        common = la.index.intersection(lb.index)
        disagree = sum(1 for k in common if len(la[k]) == 1 and len(lb[k]) == 1 and la[k] != lb[k])
        pair_rows.append((a, b, len(la), len(lb), len(common), disagree))
        if len(common):
            F.add("Leakage", "WARN", f"{a} and {b} share {len(common)} identical (sentence_id, query_id) pairs "
                                      f"({disagree} with disagreeing labels). Identical by ID only: check the content table in 1.7 - "
                                      "if both videos are byte-identical this is direct leakage; if content differs it is an ID collision.")
    for r in ov_rows:
        if r[5]:
            lvl = "WARN" if r[0] == "sentence_id" else "INFO"
            note = ("same sentence ids in two splits - the content table in 1.7 shows whether these are the same videos "
                    "(reuse) or different videos with colliding ids." if r[0] == "sentence_id" else
                    "query ids shared across splits; may be intended (same sign vocabulary) - check the task rules.")
            F.add("Leakage", lvl, f"{r[0]} overlap {r[1]} vs {r[2]}: {r[5]} shared ids ({r[6]} / {r[7]}). {note}")

    for col in ID_COLS:
        per_split = {}
        for n in labeled:
            vs = [v for a in S[n]["srcs"] if a.get("assoc") == col for v in a["videos"]]
            if vs:
                per_split[n] = {v["nid"]: (v["size"], v["crc"]) for v in vs}
        for a, b in itertools.combinations(per_split, 2):
            shared = set(per_split[a]) & set(per_split[b])
            same = diff = unver = 0
            for k in shared:
                (sa, ca), (sb, cb) = per_split[a][k], per_split[b][k]
                if sa != sb:
                    diff += 1
                elif ca is None or cb is None:
                    unver += 1
                elif ca == cb:
                    same += 1
                else:
                    diff += 1
            content_rows.append((col, a, b, len(shared), same, diff, unver))
            if diff:
                F.add("Leakage", "WARN", f"{col} {a} vs {b}: {diff} shared ids point to DIFFERENT video content "
                                          "(id collision) - never join videos across splits by id alone.")
            if unver:
                F.add("Leakage", "INFO", f"{col} {a} vs {b}: {unver} shared ids have equal file size but content was not "
                                          "compared (extracted directories); re-run with --hash-dirs to verify.")
            if same and col == "sentence_id":
                F.add("Leakage", "WARN", f"{col} {a} vs {b}: {same} sentence videos are byte-identical (CRC32+size) "
                                          "across splits - leakage candidate.")
            elif same:
                F.add("Leakage", "INFO", f"{col} {a} vs {b}: {same} query videos are byte-identical across splits.")
        groups = defaultdict(set)
        for n, d_ in per_split.items():
            for k, (sz, crc) in d_.items():
                if sz > 0 and crc is not None:
                    groups[(sz, crc)].add((n, k))
        cross = [g for g in groups.values() if len({n for n, _ in g}) > 1 and len({k for _, k in g}) > 1]
        within = [g for g in groups.values() if len(g) > 1 and len({n for n, _ in g}) == 1]
        if cross:
            F.add("Leakage", "WARN", f"{col}: {len(cross)} groups of byte-identical videos appear under DIFFERENT ids in "
                                      f"different splits (e.g. {examples([sorted(g) for g in cross], 2)}) - hidden duplicates.")
        if within:
            F.add("Leakage", "INFO", f"{col}: {len(within)} groups of byte-identical videos under different ids inside one split.")
    if len(labeled) < 2:
        F.add("Leakage", "INFO", f"Only {len(labeled)} split(s) with a usable annotation CSV: cross-split overlap/leakage "
                                  "checks were not possible. Within-split duplicates are reported in 1.3.")

    # ---- root-level reference files (e.g. sample_submission.csv)
    sub_lines = []
    for p in root_files:
        df, enc, err = read_csv(p)
        if err:
            sub_lines.append(f"- `{p.name}`: unreadable ({err})")
            continue
        sub_lines.append(f"- `{p.name}`: {len(df)} rows, columns {list(df.columns)}")
        if {"sentence_id", "query_id"} <= set(df.columns):
            sp_pairs = set(zip(df["sentence_id"].map(norm_id), df["query_id"].map(norm_id)))
            for n in labeled:
                if is_test_like(n):
                    tp = set(zip(S[n]["sel"]["valid"]["sid"], S[n]["sel"]["valid"]["qid"]))
                    sub_lines.append(f"  - pairs shared with `{n}` annotation: {len(sp_pairs & tp)} of "
                                     f"{len(sp_pairs)} (submission) / {len(tp)} (test CSV)")
                    if sp_pairs != tp:
                        F.add("Annotation selection", "WARN", f"{p.name} pairs differ from the {n} CSV pairs.")

    # ================================================================ report
    present = [r[0] for r in split_rows if r[1] != "NOT FOUND"]
    missing_splits = [r[0] for r in split_rows if r[1] == "NOT FOUND"]
    R = ["# Dataset audit report", "",
         f"- Generated: {dt.datetime.now().isoformat(timespec='seconds')}  |  script v{SCRIPT_VERSION}",
         f"- Dataset root (read-only): `{root}`",
         f"- Splits found: **{', '.join(present) or 'none'}**; not found: {', '.join(missing_splits) or 'none'}",
         f"- Result: **{F.count('ERROR')} errors, {F.count('WARN')} warnings, {F.count('INFO')} notes** (details in section 2)",
         f"- Video sampling: {args.sample_per_source} per source, evenly spaced over the name-sorted list (deterministic)", ""]

    R += ["## 1. Summary", "", "### 1.1 Available splits", ""]
    R += md_table(["Split", "Status", "Annotation CSV", "Video sources", "Layout"], split_rows)
    R += ["", "Splits marked NOT FOUND were not inferred, simulated or substituted."]

    R += ["", "### 1.2 Annotation files", ""]
    rows = []
    for name, sp in S.items():
        for i in sp["infos"]:
            role = ("SELECTED" if i is sp["sel"] else "candidate (NOT used - ambiguous)" if i["candidate"]
                    else "unreadable" if i["error"] else "not annotation")
            st = i["stats"]
            if st:
                nl = st["nulls"]
                lab = (f"{st.get('pos', 'n/a')} / {st.get('neg', 'n/a')}" if LABEL_COL in i["cm"] else "no label column")
                rows.append((name, i["rel"], role, i["rows"], lab,
                             f"{nl['sentence_id']}/{nl['query_id']}/{st.get('label_null', 'n/a')}",
                             st.get("label_invalid", "n/a"), st["unique_sid"], st["unique_qid"]))
            else:
                rows.append((name, i["rel"], role, i["rows"], "-", "-", "-", "-", "-"))
    R += md_table(["Split", "File", "Role", "Rows", "is_present 1 / 0", "Nulls sid/qid/label", "Invalid labels",
                   "Unique sentences", "Unique queries"], rows) if rows else ["No CSV files found."]

    R += ["", "### 1.3 Duplicates (annotation rows)", ""]
    rows = []
    for name, sp in S.items():
        for i in sp["infos"]:
            st = i["stats"]
            if st:
                rows.append((name, i["rel"], st["exact_dup_extra"], st["dup_pairs"], st["rows_in_dup"],
                             st["dup_extra_rows"], st["conflicting"]))
    R += md_table(["Split", "File", "Exact duplicate rows (extra copies)", "Unique duplicated pairs",
                   "Rows in duplicated pairs", "Redundant rows", "Pairs with conflicting labels"], rows) if rows else ["n/a"]

    R += ["", "### 1.4 Video sources (ZIP archives and extracted directories)", ""]
    rows = []
    for name, sp in S.items():
        for a in sp["srcs"]:
            if a["error"]:
                rows.append((name, a["kind"], a["rel"], fmt_bytes(a["disk"]), "ERROR", "-", "-", "-", a["error"]))
                continue
            exts = ", ".join(f"{e}:{n}" for e, n in a["ext"].most_common(4))
            rows.append((name, a["kind"], a["rel"], fmt_bytes(a["disk"]), len(a["videos"]), exts, a["junk"],
                         f"yes (depth {a['max_depth']})" if a["nested"] else "no",
                         f"{a.get('assoc') or 'UNKNOWN'} (name hint: {a.get('hint') or 'none'})" if "assoc" in a else "not checked"))
    R += md_table(["Split", "Kind", "Source", "Size", "Video files", "Extensions (non-junk)", "Junk ignored",
                   "Nested", "Associated column"], rows) if rows else ["No video sources found."]

    R += ["", "### 1.5 ID coverage (annotation vs video files)", ""]
    R += md_table(["Split", "Column", "Unique ids in CSV", "Source(s)", "Ids with a video", "MISSING video",
                   "Unreferenced videos"], cover_rows) if cover_rows else ["No coverage could be computed (see warnings)."]

    R += ["", "### 1.6 Video metadata (deterministic sample)", ""]
    rows = []
    for name, sp in S.items():
        for a in sp["srcs"]:
            sm = a.get("samples")
            if not sm:
                continue
            ok = [x for x in sm if x["decoded"]]
            res = Counter(f"{x['w']}x{x['h']}" for x in ok)
            fps = [x["fps"] for x in ok if x["fps"]]
            fr = [x["frames"] for x in ok if x["frames"]]
            rows.append((name, a["rel"], f"{len(ok)}/{len(sm)}", dict(res), f"{min(fps):.1f}-{max(fps):.1f}" if fps else "n/a",
                         f"{min(fr)} / {int(statistics.median(fr))} / {max(fr)}" if fr else "n/a",
                         fmt_bytes(statistics.median([x["size"] for x in sm]))))
    R += md_table(["Split", "Source", "Decoded/sampled", "Resolutions", "FPS range", "Frames min/median/max",
                   "Median file size"], rows) if rows else ["Not sampled (cv2 missing or --sample-per-source 0)."]

    R += ["", "### 1.7 Cross-split overlap (reported separately from leakage verdicts)", "",
          f"Splits with a selected annotation CSV: {labeled or 'none'}; excluded: {[n for n in S if n not in labeled] or 'none'}.", ""]
    if ov_rows:
        R += md_table(["Column", "Split A", "Split B", "|A|", "|B|", "Shared ids", "% of A", "% of B"], ov_rows)
        R += ["", "Annotation pairs shared between splits:", ""]
        R += md_table(["Split A", "Split B", "Pairs A", "Pairs B", "Shared pairs", "Shared with disagreeing labels"], pair_rows)
        if content_rows:
            R += ["", "Video content for shared ids (ZIP CRC32 + size, or --hash-dirs CRC32 for directories):", ""]
            R += md_table(["Column", "Split A", "Split B", "Shared names", "Identical content", "Different content",
                           "Same size, unverified"], content_rows)
    else:
        R += ["Not applicable: cross-split checks need at least two splits with a usable annotation CSV."]

    R += ["", "### 1.8 Environment", ""] + env_lines
    if sub_lines:
        R += ["", "### 1.9 Root-level reference CSV files", ""] + sub_lines

    R += ["", "## 2. Warnings", ""]
    order = {"ERROR": 0, "WARN": 1, "INFO": 2}
    for cat in ["Splits", "Annotation selection", "Data quality", "Video sources", "Video metadata", "Leakage", "Environment"]:
        items = sorted([i for i in F.items if i[0] == cat], key=lambda i: order[i[1]])
        if not items:
            continue
        R += [f"### {cat}", ""] + [f"- **{lvl}** - {msg}" for _, lvl, msg in items] + [""]
    if not F.items:
        R += ["No findings."]

    R += ["", "## 3. Details", ""]
    for name, sp in S.items():
        R += [f"### {name}", "", f"Layout: {sp['unit']['mode']}", ""]
        for i in sp["infos"]:
            R += [f"- `{i['rel']}` columns: {i['columns']}"]
            if i["stats"].get("invalid_values"):
                R += [f"  - invalid label values: {i['stats']['invalid_values']}"]
        for a in sp["srcs"]:
            if a["error"]:
                continue
            R += [f"- `{a['rel']}` ({a['kind']}): {len(a['videos'])} videos, total {fmt_bytes(a['uncompressed'])}, "
                  f"first-level folders {dict(a['top_dirs'].most_common(5))}, extension counts {dict(a['ext'])}"]
            if a["kind"] == "dir" and a["leaf_dirs"]:
                R += [f"  - folders holding videos: {dict(a['leaf_dirs'].most_common(5))}"]
            if a["collisions"]:
                R += [f"  - duplicate stems: {dict(list(a['collisions'].items())[:10])}"]
            if a.get("samples"):
                R += [""] + md_table(["#", "File", "Size", "WxH", "FPS", "Frames", "Decoded"],
                                     [(x["index"], x["name"], fmt_bytes(x["size"]),
                                       f"{x['w']}x{x['h']}" if x["opened"] else "-", f"{x['fps']:.2f}" if x["fps"] else "-",
                                       x["frames"] if x["frames"] is not None else "-",
                                       "yes" if x["decoded"] else f"NO {x['error'] or ''}") for x in a["samples"]])
        R += [""]
    R += ["Note: frame counts come from container metadata and can be inexact; only the first frame was decoded."]

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(R), encoding="utf-8")
    print("\n".join(R))
    print(f"\n[audit] report written to {out}")


if __name__ == "__main__":
    main()