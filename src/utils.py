"""Shared helpers: seed, metrics, audio loading and log-Mel features (Week 2)."""
import os
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

SEED = 42
SR = 16000                    # sample rate used everywhere
CLIP_SECONDS = 4              # every clip is cut or tiled to 4 seconds
CLIP_SAMPLES = SR * CLIP_SECONDS
N_FFT, HOP, N_MELS = 1024, 256, 64   # log-Mel spectrogram: 64 x 251 per clip


def set_seed(seed=SEED):
    """Fix the random seed in Python, NumPy and PyTorch (instructor rule: seed 42)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ----------------------------------------------------------------- metrics
# Label convention everywhere: 0 = real (bona fide), 1 = fake (spoof).
# A "score" is the model's probability that the clip is fake.
def compute_eer(y_true, scores):
    """Equal Error Rate: the point where false-accept and false-reject rates are equal."""
    fpr, tpr, _ = roc_curve(y_true, scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[idx] + fnr[idx]) / 2)


def compute_metrics(y_true, scores, threshold=0.5):
    """All metrics for one test set. The threshold is fixed at 0.5 and never tuned on test data."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    y_pred = (scores >= threshold).astype(int)
    try:
        auc = float(roc_auc_score(y_true, scores))
        eer = compute_eer(y_true, scores)
    except ValueError:        # only one class present (can happen in tiny debug subsets)
        auc, eer = float("nan"), float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_fake": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "eer": eer,
        "auc": auc,
    }


# ------------------------------------------------------------------- audio
def load_fixed_waveform(path, n_samples=CLIP_SAMPLES, sr=SR):
    """Read an audio file as mono float32 at 16 kHz, then centre-crop or tile to exactly 4 s.
    Tiling (not zero padding) is used for short clips so that clip length is not a hidden clue."""
    import soundfile as sf
    wav, file_sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if len(wav) == 0:
        raise ValueError("empty audio file")
    if file_sr != sr:
        import torch
        import torchaudio
        wav = torchaudio.functional.resample(torch.from_numpy(wav), file_sr, sr).numpy()
    if len(wav) >= n_samples:
        start = (len(wav) - n_samples) // 2
        wav = wav[start:start + n_samples]
    else:
        wav = np.tile(wav, int(np.ceil(n_samples / len(wav))))[:n_samples]
    return wav.astype(np.float32)


def extract_logmel(paths, batch_size=128, num_workers=2, device=None):
    """Return (features, ok_mask). features: float16 array (N, 64, 251); ok_mask False = unreadable file."""
    import torch
    import torchaudio
    from torch.utils.data import DataLoader, Dataset
    from tqdm.auto import tqdm

    paths = list(paths)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    class WavDataset(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            try:
                return torch.from_numpy(load_fixed_waveform(paths[i])), i, 1
            except Exception:
                return torch.zeros(CLIP_SAMPLES), i, 0

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS).to(device)
    to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80).to(device)

    feats = None
    ok = np.ones(len(paths), dtype=bool)
    loader = DataLoader(WavDataset(), batch_size=batch_size, num_workers=num_workers)
    for wav, idx, good in tqdm(loader, desc="log-Mel"):
        with torch.no_grad():
            x = to_db(mel(wav.to(device)).unsqueeze(1)).squeeze(1)   # (B, 64, T), dB per clip
        x = x.cpu().numpy().astype(np.float16)
        if feats is None:
            feats = np.zeros((len(paths),) + x.shape[1:], dtype=np.float16)
        feats[idx.numpy()] = x
        ok[idx.numpy()] = good.numpy().astype(bool)
    return feats, ok


def cached_features(name, paths, cache_dir):
    """Compute log-Mel features once and save them to cache_dir (use a Google Drive folder)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    f, m = cache_dir / f"{name}_logmel.npy", cache_dir / f"{name}_ok.npy"
    if f.exists() and m.exists():
        print(f"[cache] loaded {name}")
        return np.load(f), np.load(m)
    feats, ok = extract_logmel(paths)
    np.save(f, feats)
    np.save(m, ok)
    return feats, ok
