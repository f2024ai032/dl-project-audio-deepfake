"""EDA plots and tables (Week 2). Each function saves a PNG and returns the figure."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = {0: "real", 1: "fake"}
COLORS = {"real": "#2E75B6", "fake": "#C0504D"}


def summary_table(df):
    """Samples per dataset / split / class, plus missing and unreadable counts."""
    t = (df.assign(cls=df["label"].map(NAMES))
           .pivot_table(index=["dataset", "split"], columns="cls", values="path", aggfunc="count", fill_value=0))
    t["total"] = t.sum(axis=1)
    t["fake_share_%"] = (100 * t["fake"] / t["total"]).round(1)
    return t.reset_index()


def plot_class_distribution(df, out):
    t = summary_table(df)
    t["group"] = t["dataset"].str.replace("_", " ") + "\n" + t["split"]
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - 0.2, t["real"], 0.4, label="real", color=COLORS["real"])
    ax.bar(x + 0.2, t["fake"], 0.4, label="fake", color=COLORS["fake"])
    ax.set_xticks(x)
    ax.set_xticklabels(t["group"], fontsize=8)
    ax.set_ylabel("number of clips")
    ax.set_title("Class distribution per dataset and split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return fig


def plot_attack_distribution(df, out):
    asv = df[(df["dataset"] == "ASVspoof2019_LA") & (df["label"] == 1)]
    if asv.empty:
        return None
    t = asv.pivot_table(index="attack", columns="split", values="path", aggfunc="count", fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 4))
    t.plot(kind="bar", ax=ax)
    ax.set_ylabel("fake clips")
    ax.set_title("ASVspoof 2019 LA: attack types per split (eval has attacks not seen in training)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return fig


def plot_duration_hist(df, out, max_seconds=15):
    d = df.dropna(subset=["duration"])
    datasets = list(d["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 3.8), squeeze=False)
    for ax, name in zip(axes[0], datasets):
        sub = d[d["dataset"] == name]
        for lab in (0, 1):
            ax.hist(sub[sub["label"] == lab]["duration"].clip(upper=max_seconds), bins=40, alpha=0.6,
                    label=NAMES[lab], color=COLORS[NAMES[lab]])
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel(f"duration in seconds (clipped at {max_seconds})")
        ax.legend()
    axes[0][0].set_ylabel("clips")
    fig.suptitle("Clip durations by class (a large gap between classes is a possible shortcut)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return fig


def plot_sample_grid(feats, labels, out, n_per_class=4, seed=42):
    """Grid of log-Mel spectrograms: first row real, second row fake."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, n_per_class, figsize=(3.2 * n_per_class, 5.5), squeeze=False)
    for r, lab in enumerate((0, 1)):
        idx = np.where(np.asarray(labels) == lab)[0]
        pick = rng.choice(idx, size=min(n_per_class, len(idx)), replace=False)
        for c, i in enumerate(pick):
            axes[r][c].imshow(feats[i].astype(np.float32), origin="lower", aspect="auto", cmap="magma")
            axes[r][c].set_title(f"{NAMES[lab]} (clip {i})", fontsize=9)
            axes[r][c].set_xlabel("time frame")
            axes[r][c].set_ylabel("mel band")
    fig.suptitle("Sample log-Mel spectrograms (top: real, bottom: fake)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return fig


def plot_mean_spectrum(feats, labels, out):
    """Average energy per mel band for real vs fake: shows where the classes differ."""
    labels = np.asarray(labels)
    fig, ax = plt.subplots(figsize=(7, 4))
    for lab in (0, 1):
        m = feats[labels == lab].astype(np.float32).mean(axis=(0, 2))
        ax.plot(m, label=NAMES[lab], color=COLORS[NAMES[lab]])
    ax.set_xlabel("mel band (low to high frequency)")
    ax.set_ylabel("mean log-Mel value (dB)")
    ax.set_title("Average spectrum: real vs fake (training set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return fig
