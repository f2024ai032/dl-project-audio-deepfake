"""Grad-CAM for the spectrogram CNN, plus helpers for the explainability and error-analysis figures (Week 3)."""
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def grad_cam(model, x, targets, device):
    """Grad-CAM heat maps. x: float tensor (B, 64, T) of log-Mel values. targets: class index to explain per clip
    (1 = fake, 0 = real). Returns an array (B, 64, T) with values in 0..1 (bright = evidence for that class)."""
    model.eval()
    x = x.to(device)
    store = {}
    layer = model.features[2][2]                       # ReLU of the last convolution block
    handle = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    out = model(x)
    handle.remove()
    t = torch.as_tensor(targets, device=device)
    score = out[torch.arange(len(x)), t].sum()
    grads = torch.autograd.grad(score, store["a"])[0]
    w = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * store["a"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    lo, hi = cam.amin(dim=(1, 2), keepdim=True), cam.amax(dim=(1, 2), keepdim=True)
    return ((cam - lo) / (hi - lo + 1e-8)).detach().cpu().numpy()


def plot_cam_grid(items, out_path, ncols=6):
    """items: list of dicts with keys feats (64,T), cam (64,T), title. Row 1: spectrogram. Row 2: Grad-CAM overlay."""
    n = len(items)
    cols = min(ncols, n)
    rows_of_items = int(np.ceil(n / cols))
    fig, axes = plt.subplots(2 * rows_of_items, cols, figsize=(3.1 * cols, 5.2 * rows_of_items), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, it in enumerate(items):
        r, c = divmod(k, cols)
        a1, a2 = axes[2 * r][c], axes[2 * r + 1][c]
        a1.axis("on")
        a2.axis("on")
        spec = it["feats"].astype(np.float32)
        a1.imshow(spec, origin="lower", aspect="auto", cmap="magma")
        a1.set_title(it["title"], fontsize=8)
        a2.imshow(spec, origin="lower", aspect="auto", cmap="gray")
        a2.imshow(it["cam"], origin="lower", aspect="auto", cmap="jet", alpha=0.45, vmin=0, vmax=1)
        a2.set_xlabel("time frame", fontsize=7)
        a1.set_ylabel("mel band", fontsize=7)
        a2.set_ylabel("Grad-CAM", fontsize=7)
        for a in (a1, a2):
            a.tick_params(labelsize=6)
            a.grid(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    return fig


def clip_stats(feats):
    """Simple facts about one clip that help explain a wrong prediction."""
    spec = feats.astype(np.float32)
    frame_level = spec.mean(axis=0)
    return {"level_db": float(spec.mean()),
            "silence_share": float((frame_level < frame_level.max() - 25).mean())}


def failure_hint(dataset, duration, stats):
    """A rule-based hint about why a clip may have been misclassified (to be checked against the Grad-CAM figure)."""
    hints = []
    if duration < 2.0:
        hints.append(f"short clip ({duration:.1f} s) that is repeated to fill 4 s")
    if stats["silence_share"] > 0.4:
        hints.append("mostly silence")
    elif stats["silence_share"] < 0.05:
        hints.append("almost no silent frames")
    if dataset != "ASVspoof2019_LA":
        hints.append("recording conditions differ from the training data")
    return "; ".join(hints) if hints else "no obvious cue; see Grad-CAM"
