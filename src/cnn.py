"""Baseline 2: a small CNN on log-Mel spectrograms, trained in PyTorch with TensorBoard logging (Week 2)."""
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from .utils import compute_eer, set_seed


class SmallCNN(nn.Module):
    """3 conv blocks (16, 32, 64 filters) + global average pooling + dropout + linear layer.
    Input: (batch, 64, 251) log-Mel. Output: 2 logits (real, fake)."""

    def __init__(self, mean, std, dropout=0.3):
        super().__init__()
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(64, 2))

    def forward(self, x):
        x = (x.unsqueeze(1) - self.mean) / self.std
        return self.head(self.pool(self.features(x)))


def norm_stats(X, chunk=4096):
    """One mean and one std over all training values (computed on training data only)."""
    n, s, s2 = 0, 0.0, 0.0
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk].astype(np.float64)
        n += x.size
        s += x.sum()
        s2 += (x ** 2).sum()
    mean = s / n
    return float(mean), float(np.sqrt(max(s2 / n - mean ** 2, 1e-8)))


def _batches(X, y, bs, rng=None):
    idx = rng.permutation(len(X)) if rng is not None else np.arange(len(X))
    for s in range(0, len(idx), bs):
        b = np.sort(idx[s:s + bs]) if rng is None else idx[s:s + bs]
        yield torch.from_numpy(X[b].astype(np.float32)), (torch.from_numpy(y[b]) if y is not None else None)


@torch.no_grad()
def predict_scores(model, X, device, y=None, loss_fn=None, bs=256):
    """Probability that each clip is fake (and the average loss if y and loss_fn are given)."""
    model.eval()
    scores, total = [], 0.0
    for xb, yb in _batches(X, y, bs):
        out = model(xb.to(device))
        scores.append(torch.softmax(out, dim=1)[:, 1].cpu().numpy())
        if loss_fn is not None and yb is not None:
            total += loss_fn(out, yb.to(device)).item() * len(xb)
    scores = np.concatenate(scores)
    return scores if loss_fn is None else (scores, total / len(X))


def train_cnn(X_train, y_train, X_val, y_val, mean, std, epochs=15, bs=128, lr=1e-3,
              patience=5, log_dir="runs/baseline_cnn", seed=42):
    """Train with class-weighted cross-entropy. Keeps the epoch with the best validation EER.
    Returns (model, history DataFrame, training_seconds). Test data is never touched here."""
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SmallCNN(mean, std).to(device)
    y_train, y_val = np.asarray(y_train, dtype=np.int64), np.asarray(y_val, dtype=np.int64)
    counts = np.maximum(np.bincount(y_train, minlength=2), 1)
    weights = torch.tensor(len(y_train) / (2.0 * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    writer = SummaryWriter(log_dir)
    rng = np.random.default_rng(seed)

    best_eer, best_state, bad, history = 9.0, None, 0, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, correct, n = 0.0, 0, 0
        for xb, yb in _batches(X_train, y_train, bs, rng):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            n += len(yb)
        tr_loss, tr_acc = tot_loss / n, correct / n

        va_scores, va_loss = predict_scores(model, X_val, device, y_val, loss_fn)
        va_acc = float(((va_scores >= 0.5).astype(int) == y_val).mean())
        try:
            va_eer = compute_eer(y_val, va_scores)
        except ValueError:
            va_eer = float("nan")

        writer.add_scalar("Loss/train", tr_loss, ep)
        writer.add_scalar("Loss/val", va_loss, ep)
        writer.add_scalar("Accuracy/train", tr_acc, ep)
        writer.add_scalar("Accuracy/val", va_acc, ep)
        writer.add_scalar("EER/val", va_eer, ep)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss,
                        "train_acc": tr_acc, "val_acc": va_acc, "val_eer": va_eer})
        print(f"epoch {ep:02d} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.3f} EER {va_eer:.3f}")

        if va_eer < best_eer:
            best_eer, bad = va_eer, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                print(f"early stopping after epoch {ep} (no validation EER gain for {patience} epochs)")
                break
    writer.close()
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(history), time.time() - t0
