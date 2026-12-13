"""Baseline 1: Logistic Regression on simple spectrogram statistics (Week 2)."""
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def summary_features(X, chunk=2048):
    """Per-clip features: mean and standard deviation of every mel band over time (64 + 64 = 128 numbers)."""
    out = []
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk].astype(np.float32)
        out.append(np.concatenate([x.mean(axis=2), x.std(axis=2)], axis=1))
    return np.concatenate(out)


def train_logreg(X_train, y_train, seed=42):
    """Train and return (model, training_seconds). class_weight='balanced' handles the 1:9 class imbalance."""
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))
    feats = summary_features(X_train)
    t0 = time.time()
    model.fit(feats, y_train)
    return model, time.time() - t0


def predict_scores(model, X):
    """Probability that each clip is fake."""
    return model.predict_proba(summary_features(X))[:, 1]
