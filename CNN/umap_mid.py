"""
UMAP of the pooled features after layer2 and layer3 for pretrained, FFT and LoRA: the same 8 hand-picked classes
(50 val images each) and method as compare.py, one map per depth fitted on all three models.

Run from the repo root: python CNN/umap_mid.py  (~1 min). Saves CNN/results/umap_mid_features.npz;
the figure (figures/umap_mid.png) is drawn by make_figures.py.
"""
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision

from config import RESULTS, FIGURES, UMAP_CLASSES, CLASS_COLORS

MODELS = ["Pretrained", "FFT", "LoRA"]
DEPTHS = ["layer2", "layer3"]


def extract():
    """Forward the 400 images through the three models; save the pooled layer2 / layer3 features."""
    from common import device, imagenet_val_dataset, imagenet_val_labels, imagenet_loader, load_finetuned
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    pre = torchvision.models.resnet18(weights=weights)
    models = {"Pretrained": pre, "FFT": load_finetuned(f"{RESULTS}/fft.pth", pre.fc),
              "LoRA": load_finetuned(f"{RESULTS}/lora.pth", pre.fc)}
    cats = weights.meta["categories"]
    class_ids = [cats.index(c) for c in UMAP_CLASSES]
    idx = [i for i, l in enumerate(imagenet_val_labels()) if l in class_ids]
    loader = imagenet_loader(imagenet_val_dataset(weights.transforms()), 64, indices=idx)
    out = {}
    for name, m in models.items():
        net = copy.deepcopy(m).to(device).eval()
        fs = {d: [] for d in DEPTHS}
        labs = []
        with torch.no_grad():
            for x, y in loader:
                h = net.maxpool(net.relu(net.bn1(net.conv1(x.to(device)))))
                for s in ("layer1", "layer2", "layer3"):
                    h = getattr(net, s)(h)
                    if s in DEPTHS:
                        fs[s].append(h.mean((2, 3)).cpu())
                labs.append(y)
        for d in DEPTHS:
            out[f"{name}|{d}"] = torch.cat(fs[d]).numpy()
        out["labels"] = torch.cat(labs).numpy()
    np.savez_compressed(f"{RESULTS}/umap_mid_features.npz", class_ids=np.array(class_ids), **out)


def plot(out=FIGURES):
    """One row per depth, one column per model; one joint UMAP per row."""
    import umap
    z = np.load(f"{RESULTS}/umap_mid_features.npz")
    labels, class_ids = z["labels"], z["class_ids"]
    fig, axes = plt.subplots(len(DEPTHS), len(MODELS), figsize=(13.5, 9), sharex="row", sharey="row")
    for row, d in zip(axes, DEPTHS):
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit(
            np.concatenate([z[f"{m}|{d}"] for m in MODELS]))
        for ax, m in zip(row, MODELS):
            xy = reducer.transform(z[f"{m}|{d}"])
            for cid, cname, c in zip(class_ids, UMAP_CLASSES, CLASS_COLORS):
                pts = xy[labels == cid]
                ax.scatter(pts[:, 0], pts[:, 1], s=9, color=c, alpha=0.8, label=cname)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(f"after {d} ({z[f'Pretrained|{d}'].shape[1]}-d, pooled)", fontsize=11)
    for ax, m in zip(axes[0], MODELS):
        ax.set_title(m)
    axes[0, 0].legend(markerscale=2, fontsize=8, frameon=False, loc="best")
    fig.suptitle("UMAP of ImageNet features at intermediate depths (8 hand-picked classes, 50 images each; "
                 "one map per row, fitted on all three models)", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{out}/umap_mid.png", dpi=150)


if __name__ == "__main__":
    extract()
