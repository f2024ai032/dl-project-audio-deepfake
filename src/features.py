"""Re-use the Week 2 cached log-Mel features, after checking they match this session's file order."""
from pathlib import Path

import numpy as np

from .utils import cached_features, extract_logmel


def _aligned(X, paths, n_check=8, tol_db=0.5):
    """Recompute a few clips and compare with the cached rows. True if the cache matches the file order."""
    if len(X) != len(paths):
        return False
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(paths), size=min(n_check, len(paths)), replace=False))
    fresh, ok = extract_logmel([paths[i] for i in idx], batch_size=8, num_workers=0)
    if not ok.all():
        return False
    diff = np.abs(fresh.astype(np.float32) - X[idx].astype(np.float32)).mean(axis=(1, 2))
    return bool((diff < tol_db).all())


def load_part_features(name, paths, cache_dir):
    """Return (features, ok_mask) for one data part. Uses the Week 2 cache when it matches, otherwise recomputes."""
    cache_dir = Path(cache_dir)
    f, m = cache_dir / f"{name}_logmel.npy", cache_dir / f"{name}_ok.npy"
    if f.exists() and m.exists():
        X, ok = np.load(f), np.load(m)
        if _aligned(X, paths):
            print(f"[week 2 cache] {name}: matches this session's file order")
            return X, ok
        print(f"[week 2 cache] {name}: does NOT match this session's file order -> recomputing (takes longer)")
    return cached_features(f"w3_{name}", paths, cache_dir)


def balanced_indices(y, n, seed=42):
    """Indices of a random subset with up to n//2 clips per class (sorted), the same on every run."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    parts = []
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        parts.append(rng.choice(idx, size=min(len(idx), n // 2), replace=False))
    return np.sort(np.concatenate(parts))
