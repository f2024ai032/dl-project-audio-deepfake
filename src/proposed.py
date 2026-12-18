"""Week 3: the proposed training recipe for the small CNN (same architecture as the Week 2 baseline).

Improvements that can be switched on one by one (for the ablation study):
  * tuned optimiser / learning rate / batch size / dropout / weight decay, plus a learning-rate scheduler
  * per-clip normalisation (removes signal level and fixed channel colouring from every clip)
  * SpecAugment (random time and frequency masks on the spectrogram)
  * compression and noise augmentation (extra training copies made from the waveform, see augment.py)
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from . import cnn as week2
from .utils import compute_metrics, set_seed

# The Week 2 baseline recipe (used as configuration A of the ablation).
BASE_RECIPE = dict(optimizer="adam", lr=1e-3, weight_decay=0.0, batch_size=128, dropout=0.3,
                   max_epochs=30, patience=5, scheduler=False, per_clip_norm=False, spec_augment=False)


class Pool:
    """Training data made of one or more feature arrays (for example original + augmented), without copying."""

    def __init__(self, arrays, labels):
        self.arrays = arrays
        self.y = np.concatenate([np.asarray(l, dtype=np.int64) for l in labels])
        self.offsets = np.cumsum([0] + [len(a) for a in arrays])

    def __len__(self):
        return int(self.offsets[-1])

    def batch(self, idx):
        idx = np.asarray(idx)
        out = np.empty((len(idx),) + self.arrays[0].shape[1:], dtype=np.float32)
        for k, a in enumerate(self.arrays):
            m = (idx >= self.offsets[k]) & (idx < self.offsets[k + 1])
            if m.any():
                out[m] = a[idx[m] - self.offsets[k]]
        return torch.from_numpy(out), torch.from_numpy(self.y[idx])


def norm_stats(X, per_clip, chunk=4096):
    """Mean and std for input scaling, from training data only. With per_clip=True the per-band mean of each
    clip is removed first, exactly as the model does at run time."""
    n, s, s2 = 0, 0.0, 0.0
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk].astype(np.float64)
        if per_clip:
            x = x - x.mean(axis=2, keepdims=True)
        n += x.size
        s += x.sum()
        s2 += (x ** 2).sum()
    mean = s / n
    return float(mean), float(np.sqrt(max(s2 / n - mean ** 2, 1e-8)))


class ProposedCNN(nn.Module):
    """Same layers as the Week 2 SmallCNN (23,650 parameters). Optional per-clip normalisation at the input."""

    def __init__(self, mean, std, dropout=0.3, per_clip_norm=False):
        super().__init__()
        self.per_clip_norm = per_clip_norm
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(64, 2))

    def forward(self, x):                      # x: (batch, 64, frames) log-Mel in dB
        if self.per_clip_norm:
            x = x - x.mean(dim=2, keepdim=True)    # remove each band's average over time (level + channel colouring)
        else:
            x = x - self.mean
        x = (x / self.std).unsqueeze(1)
        return self.head(self.pool(self.features(x)))


def spec_augment(x, n_time=2, max_t=30, n_freq=2, max_f=8):
    """SpecAugment: hide random blocks of time frames and mel bands (filled with the clip's mean value)."""
    B, F, T = x.shape
    fill = x.mean(dim=(1, 2), keepdim=True)
    t_idx = torch.arange(T, device=x.device).view(1, 1, T)
    f_idx = torch.arange(F, device=x.device).view(1, F, 1)
    for _ in range(n_time):
        w = torch.randint(0, max_t + 1, (B, 1, 1), device=x.device)
        s = (torch.rand(B, 1, 1, device=x.device) * (T - w).float()).long()
        x = torch.where((t_idx >= s) & (t_idx < s + w), fill, x)
    for _ in range(n_freq):
        w = torch.randint(0, max_f + 1, (B, 1, 1), device=x.device)
        s = (torch.rand(B, 1, 1, device=x.device) * (F - w).float()).long()
        x = torch.where((f_idx >= s) & (f_idx < s + w), fill, x)
    return x


def _validate(model, val_sets, device, loss_fn):
    per = {}
    for name, (X, y) in val_sets.items():
        scores, loss = week2.predict_scores(model, X, device, np.asarray(y, dtype=np.int64), loss_fn)
        m = compute_metrics(y, scores)
        per[name] = {"loss": float(loss), "eer": m["eer"], "f1": m["f1_macro"], "acc": m["accuracy"]}
    return per


def train_run(cfg, pool, val_sets, seed, log_dir, device=None):
    """Train one model. Early stopping and the best checkpoint use the VALIDATION loss (clean + compressed dev
    subset, averaged). The test sets are never touched here. Returns (model, info dict)."""
    set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    mean, std = norm_stats(pool.arrays[0], cfg["per_clip_norm"])
    model = ProposedCNN(mean, std, cfg["dropout"], cfg["per_clip_norm"]).to(device)
    counts = np.maximum(np.bincount(pool.y, minlength=2), 1)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(pool.y) / (2.0 * counts), dtype=torch.float32, device=device))
    Opt = torch.optim.AdamW if cfg["optimizer"] == "adamw" else torch.optim.Adam
    opt = Opt(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
             if cfg["scheduler"] else None)
    writer = SummaryWriter(log_dir)
    rng = np.random.default_rng(seed)
    best, bad, history, t0 = None, 0, [], time.time()

    for ep in range(1, cfg["max_epochs"] + 1):
        model.train()
        tot, correct, n = 0.0, 0, 0
        order = rng.permutation(len(pool))
        for s in range(0, len(order), cfg["batch_size"]):
            xb, yb = pool.batch(order[s:s + cfg["batch_size"]])
            xb, yb = xb.to(device), yb.to(device)
            if cfg["spec_augment"]:
                xb = spec_augment(xb)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            n += len(yb)
        tr_loss, tr_acc = tot / n, correct / n

        per = _validate(model, val_sets, device, loss_fn)
        val_loss = float(np.mean([p["loss"] for p in per.values()]))
        val_acc = float(np.mean([p["acc"] for p in per.values()]))
        row = {"epoch": ep, "train_loss": tr_loss, "val_loss": val_loss, "train_acc": tr_acc, "val_acc": val_acc,
               "lr": opt.param_groups[0]["lr"], **{f"val_eer_{k}": v["eer"] for k, v in per.items()}}
        history.append(row)
        writer.add_scalar("Loss/train", tr_loss, ep)
        writer.add_scalar("Loss/val", val_loss, ep)
        writer.add_scalar("Accuracy/train", tr_acc, ep)
        writer.add_scalar("Accuracy/val", val_acc, ep)
        writer.add_scalar("LR", row["lr"], ep)
        for k, v in per.items():
            writer.add_scalar(f"EER/val_{k}", v["eer"], ep)
        print(f"epoch {ep:02d} | train loss {tr_loss:.4f} | val loss {val_loss:.4f} | "
              + " | ".join(f"EER {k} {v['eer']:.3f}" for k, v in per.items()))
        if sched:
            sched.step(val_loss)
        if best is None or val_loss < best["loss"] - 1e-4:
            best = {"loss": val_loss, "epoch": ep, "per": per, "state": copy.deepcopy(model.state_dict())}
            bad = 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print(f"early stopping after epoch {ep}")
                break
    writer.close()
    model.load_state_dict(best["state"])
    info = {"cfg": cfg, "seed": seed, "best_epoch": best["epoch"], "epochs_run": len(history),
            "train_time_s": time.time() - t0, "n_params": sum(p.numel() for p in model.parameters()),
            "val_loss": best["loss"], "val": best["per"],
            "val_eer_mean": float(np.mean([v["eer"] for v in best["per"].values()])), "history": history}
    return model, info


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = ProposedCNN(0.0, 1.0, cfg["dropout"], cfg["per_clip_norm"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval()


def evaluate_model(model, tests, robust, device):
    """tests: {part: (X, y)} full clean test sets. robust: {part: {condition: (X, y)}}.
    Returns {'clean': {part: metrics}, 'robust': {part: {condition: metrics}}}."""
    res = {"clean": {}, "robust": {}}
    for part, (X, y) in tests.items():
        res["clean"][part] = compute_metrics(y, week2.predict_scores(model, X, device))
    for part, conds in robust.items():
        res["robust"][part] = {c: compute_metrics(y, week2.predict_scores(model, X, device))
                               for c, (X, y) in conds.items()}
    return res
