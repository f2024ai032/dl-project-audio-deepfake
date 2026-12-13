"""Load the three datasets into pandas tables, check them, and subsample for quick tests (Week 2).

Every table has the columns: dataset, split, path, label (0 = real, 1 = fake), plus extras.
"""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------------------- loaders
def build_asvspoof_df(root):
    """ASVspoof 2019 LA with its OFFICIAL train / dev / eval split."""
    root = Path(root)
    try:
        proto_dir = next(root.rglob("ASVspoof2019_LA_cm_protocols"))
    except StopIteration:
        raise FileNotFoundError(f"ASVspoof protocol folder not found under {root}. Did the unzip finish?")
    la_dir = proto_dir.parent
    files = {"train": "ASVspoof2019.LA.cm.train.trn.txt",
             "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
             "eval": "ASVspoof2019.LA.cm.eval.trl.txt"}
    rows = []
    for split, fname in files.items():
        with open(proto_dir / fname) as f:
            for line in f:
                p = line.split()
                if len(p) < 5:
                    continue
                speaker, utt, _, attack, key = p[:5]
                rows.append({
                    "dataset": "ASVspoof2019_LA", "split": split, "speaker": speaker, "attack": attack,
                    "label": int(key == "spoof"),
                    "path": str(la_dir / f"ASVspoof2019_LA_{split}" / "flac" / f"{utt}.flac")})
    return pd.DataFrame(rows)


def build_itw_df(root):
    """In-the-Wild: every clip is a test clip (used only for cross-dataset testing)."""
    root = Path(root)
    try:
        meta_path = next(root.rglob("meta.csv"))
    except StopIteration:
        raise FileNotFoundError(f"meta.csv not found under {root}. Did the unzip finish?")
    meta = pd.read_csv(meta_path)
    meta.columns = [c.strip().lower() for c in meta.columns]
    print("In-the-Wild meta.csv columns:", list(meta.columns))
    lab = meta["label"].astype(str).str.lower()
    label = lab.map(lambda s: 0 if ("bona" in s or "real" in s or "genuine" in s) else 1)
    base = meta_path.parent
    paths = [base / f for f in meta["file"]]
    if not paths[0].exists():                       # fall back to searching for the files
        index = {p.name: p for p in root.rglob("*.wav")}
        paths = [index.get(f, base / f) for f in meta["file"]]
    return pd.DataFrame({
        "dataset": "InTheWild", "split": "test",
        "speaker": meta["speaker"] if "speaker" in meta.columns else "unknown",
        "attack": "unknown", "label": label.values, "path": [str(p) for p in paths]})


def build_for_df(root):
    """Fake-or-Real (for-norm). Folder names give the split (training/validation/testing) and label (fake/real)."""
    rows = []
    for p in Path(root).rglob("*.wav"):
        parts = [x.lower() for x in p.parts]
        if "fake" in parts:
            label = 1
        elif "real" in parts:
            label = 0
        else:
            continue
        split = next((s for s in ("training", "validation", "testing") if s in parts), "unknown")
        rows.append({"dataset": "FoR_norm", "split": "test" if split == "testing" else split,
                     "speaker": "unknown", "attack": "unknown", "label": label, "path": str(p)})
    if not rows:
        raise FileNotFoundError(f"No fake/real .wav files found under {root}. Check the tar extraction.")
    return pd.DataFrame(rows)


# --------------------------------------------------------------- checks
def add_audio_info(df, workers=16):
    """Add duration (seconds), sample rate and channels by reading file headers. Unreadable files get NaN."""
    import soundfile as sf

    def info(p):
        try:
            i = sf.info(p)
            return i.duration, i.samplerate, i.channels
        except Exception:
            return np.nan, np.nan, np.nan

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(info, df["path"]))
    df = df.copy()
    df[["duration", "sr", "channels"]] = pd.DataFrame(res, index=df.index)
    return df


def _md5(path):
    h = hashlib.md5()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def find_duplicates(df, workers=16):
    """Hash every file. Returns (df with md5 column, number of duplicate files, number shared across splits)."""
    with ThreadPoolExecutor(workers) as ex:
        hashes = list(ex.map(_md5, df["path"]))
    df = df.copy()
    df["md5"] = hashes
    valid = df.dropna(subset=["md5"])
    n_dup = int(valid.duplicated("md5", keep="first").sum())
    key = valid["dataset"] + "|" + valid["md5"]
    n_cross = int((valid.groupby(key)["split"].nunique() > 1).sum())
    return df, n_dup, n_cross


def check_no_leakage(df):
    """ASVspoof: official splits must share no file and no speaker. Raises an error if they do."""
    asv = df[df["dataset"] == "ASVspoof2019_LA"]
    if asv.empty:
        return
    sets = {s: set(g["path"]) for s, g in asv.groupby("split")}
    spk = {s: set(g["speaker"]) for s, g in asv.groupby("split")}
    names = list(sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            assert not (sets[a] & sets[b]), f"file overlap between {a} and {b}"
            assert not (spk[a] & spk[b]), f"speaker overlap between {a} and {b}"
    print("Leakage check passed: ASVspoof train/dev/eval share no files and no speakers.")


def subsample(df, n, seed=42):
    """Random subset of about n rows with both classes kept (used for DEBUG runs)."""
    if n is None or len(df) <= n:
        return df.reset_index(drop=True)
    parts = [g.sample(min(len(g), n // 2), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
