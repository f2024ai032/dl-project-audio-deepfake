"""Waveform-level augmentation for Week 3: codec round trips (MP3, Opus), additive noise, and feature builders."""
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .utils import CLIP_SAMPLES, HOP, N_FFT, N_MELS, SR, load_fixed_waveform

# Codec settings used to AUGMENT training data (and the validation subset).
TRAIN_BANK = [("mp3", 24), ("mp3", 48), ("mp3", 64), ("opus", 12), ("opus", 20), ("opus", 32)]
# Conditions used for the ROBUSTNESS tests. Bitrates differ from the training bank on purpose (unseen settings).
TEST_CONDITIONS = {"mp3_32k": ("mp3", 32), "opus_16k": ("opus", 16), "noise_10dB": ("noise", 10)}


def check_ffmpeg():
    """Stop early with a clear message if ffmpeg or its MP3/Opus encoders are missing."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found. In Colab run: !apt-get -qq install ffmpeg")
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    for enc in ("libmp3lame", "libopus"):
        if enc not in out:
            raise RuntimeError(f"ffmpeg is missing the {enc} encoder")
    print("ffmpeg OK (libmp3lame and libopus available)")


def _ffmpeg(args, data):
    cmd = ["ffmpeg", "-loglevel", "error", "-nostdin"] + args
    return subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          check=True, timeout=60).stdout


def _fix_length(wav, n=CLIP_SAMPLES):
    return wav[:n] if len(wav) >= n else np.pad(wav, (0, n - len(wav)))


def codec_roundtrip(wav, codec, kbps):
    """Encode a 16 kHz mono float32 clip with MP3 or Opus at the given bitrate, then decode it back."""
    pcm = (np.clip(wav, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    src = ["-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0"]
    if codec == "mp3":
        enc = src + ["-c:a", "libmp3lame", "-b:a", f"{kbps}k", "-f", "mp3", "pipe:1"]
    elif codec == "opus":
        enc = src + ["-c:a", "libopus", "-b:a", f"{kbps}k", "-application", "voip", "-f", "ogg", "pipe:1"]
    else:
        raise ValueError(codec)
    coded = _ffmpeg(enc, pcm)
    raw = _ffmpeg(["-i", "pipe:0", "-f", "s16le", "-ar", str(SR), "-ac", "1", "pipe:1"], coded)
    return _fix_length(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)


def add_noise(wav, snr_db, rng):
    """Add white Gaussian noise so that the signal-to-noise ratio equals snr_db."""
    power = float(np.mean(wav ** 2)) + 1e-10
    noise = rng.standard_normal(len(wav)).astype(np.float32) * np.sqrt(power / (10 ** (snr_db / 10)))
    return (wav + noise).astype(np.float32)


def train_augment(wav, rng):
    """Training augmentation: noise with probability 0.5 (SNR 10 to 30 dB), then a random codec from TRAIN_BANK."""
    if rng.random() < 0.5:
        wav = add_noise(wav, rng.uniform(10, 30), rng)
    codec, kbps = TRAIN_BANK[int(rng.integers(len(TRAIN_BANK)))]
    return codec_roundtrip(wav, codec, kbps)


def make_condition(name):
    """Return a function (wav, rng) -> wav for a robustness test condition."""
    kind, val = TEST_CONDITIONS[name]
    if kind == "noise":
        return lambda w, rng: add_noise(w, val, rng)
    return lambda w, rng: codec_roundtrip(w, kind, val)


def build_features(paths, transform, seed=0, workers=4, batch=256, device=None):
    """Load each clip, apply transform(wav, rng), and return (log-Mel float16 array (N,64,251), ok_mask).
    The random generator of clip i depends only on (seed, i), so results do not depend on thread timing."""
    import torch
    import torchaudio
    from tqdm.auto import tqdm

    paths = list(paths)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS).to(device)
    to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80).to(device)

    def work(i):
        try:
            return _fix_length(transform(load_fixed_waveform(paths[i]), np.random.default_rng(seed * 1_000_003 + i)))
        except Exception:
            return None

    feats, ok = None, np.ones(len(paths), dtype=bool)
    with ThreadPoolExecutor(workers) as ex:
        for s in tqdm(range(0, len(paths), batch), desc="features"):
            idx = list(range(s, min(len(paths), s + batch)))
            wavs = list(ex.map(work, idx))
            for j, w in enumerate(wavs):
                if w is None:
                    ok[idx[j]] = False
                    wavs[j] = np.zeros(CLIP_SAMPLES, dtype=np.float32)
            x = torch.from_numpy(np.stack(wavs).astype(np.float32)).to(device)
            with torch.no_grad():
                f = to_db(mel(x).unsqueeze(1)).squeeze(1).cpu().numpy().astype(np.float16)
            if feats is None:
                feats = np.zeros((len(paths),) + f.shape[1:], dtype=np.float16)
            feats[idx] = f
    return feats, ok


def cached_condition_features(name, paths, transform, cache_dir, seed=0, workers=4):
    """Compute features for an augmented/degraded copy of the clips once, and save them in cache_dir (Drive)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    f, m = cache_dir / f"{name}_logmel.npy", cache_dir / f"{name}_ok.npy"
    if f.exists() and m.exists():
        print(f"[cache] loaded {name}")
        return np.load(f), np.load(m)
    feats, ok = build_features(paths, transform, seed=seed, workers=workers)
    np.save(f, feats)
    np.save(m, ok)
    return feats, ok
