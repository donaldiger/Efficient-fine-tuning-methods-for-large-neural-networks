"""
Linear CKA between pretrained and fine-tuned (FFT, LoRA) ImageNet features at six depths: stem, layer1-4 (pooled
to 7x7) and the pooled head input. 2,000 val images (2 per class, a subset of the 10k subset).
Also split into classes with / without a CIFAR-10 counterpart. CKA rises when there are fewer images, so "without"
is compared at the same size as "with" (50 random subsets).
95 % interval = estimate +- 1.96 SD over 200 bootstrap resamples. Percentile intervals are not used, because images
drawn twice push CKA up.

Run from the repo root: python CNN/cka.py  (~3 min). Saves CNN/results/cka.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision

from common import (device, imagenet_val_dataset, imagenet_val_labels, imagenet_loader, load_finetuned,
                    per_class_subset, linear_cka, stage_features)
from config import RESULTS, FIGURES, SEED, SUBSET_SEED, COLOR

DEPTHS = ["stem", "layer1", "layer2", "layer3", "layer4", "pooled"]


def center(k):
    """H K H (H = I - 1/n) using row / column means."""
    return k - k.mean(0, keepdim=True) - k.mean(1, keepdim=True) + k.mean()


def cka_on(g0, g1, idx_sets):
    """CKA recomputed on chosen images (rows / cols of the uncentred Gram matrices)."""
    out = []
    for ix in idx_sets:
        ix = torch.as_tensor(ix)
        out.append(linear_cka(gx=center(g0[ix][:, ix]), gy=center(g1[ix][:, ix])))
    return np.array(out)


def plot(res, out=FIGURES):
    """CKA vs depth: all images (with band), related classes, unrelated classes at the same size."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    xs = np.arange(len(DEPTHS))
    for m in ("FFT", "LoRA"):
        ax.plot(xs, [res["cka"][m][d] for d in DEPTHS], "o-", color=COLOR[m], lw=2, label=f"{m}, all 2,000 images")
        ax.fill_between(xs, [res["ci95"][m][d][0] for d in DEPTHS], [res["ci95"][m][d][1] for d in DEPTHS],
                        color=COLOR[m], alpha=0.15, lw=0)
        ax.plot(xs, [res["with_counterpart"][m][d] for d in DEPTHS], "s--", color=COLOR[m], lw=1.2, ms=4,
                label=f"{m}, classes with a CIFAR-10 counterpart ({res['n_with_counterpart']} images)")
        ax.plot(xs, [res["without_size_matched"][m][d] for d in DEPTHS], "^:", color=COLOR[m], lw=1.2, ms=4,
                label=f"{m}, classes without (size-matched)")
    ax.set_xticks(xs)
    ax.set_xticklabels(["stem\n(conv1+maxpool)", "layer1", "layer2", "layer3", "layer4", "pooled\n(head input)"])
    ax.set_ylabel("linear CKA with the pretrained model")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    ax.set_title("How much each depth's ImageNet representation changed (1 = unchanged)")
    plt.tight_layout()
    plt.savefig(f"{out}/cka.png", dpi=150)


if __name__ == "__main__":
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    pre = torchvision.models.resnet18(weights=weights)
    nets = {"Pretrained": pre, "FFT": load_finetuned(f"{RESULTS}/fft.pth", pre.fc),
            "LoRA": load_finetuned(f"{RESULTS}/lora.pth", pre.fc)}
    nets = {m: n.to(device).eval() for m, n in nets.items()}
    subset = per_class_subset(np.array(imagenet_val_labels()), 2, SUBSET_SEED)

    feats, ys = {m: {d: [] for d in DEPTHS} for m in nets}, []
    with torch.no_grad():
        for x, y in imagenet_loader(imagenet_val_dataset(weights.transforms()), 100, indices=subset):
            for m, net in nets.items():
                for d, f in stage_features(net, x.to(device)).items():
                    feats[m][d].append(f.cpu())
            ys.append(y)
    y = torch.cat(ys).numpy()

    w = np.isin(y, json.load(open(f"{RESULTS}/class_map.json"))["with_counterpart"])
    rng = np.random.RandomState(SEED)
    boots = [rng.randint(0, len(y), len(y)) for _ in range(200)]
    matched = [rng.choice(np.where(~w)[0], w.sum(), replace=False) for _ in range(50)]
    keys = ["cka", "ci95", "boot_sd", "with_counterpart", "without_counterpart", "without_size_matched"]
    res = {"n_images": len(y), "n_with_counterpart": int(w.sum()), "n_without": int((~w).sum()),
           **{k: {"FFT": {}, "LoRA": {}} for k in keys}, "diff_lora_minus_fft": {}}
    for d in DEPTHS:
        x0 = torch.cat(feats["Pretrained"][d]).double()
        g0, b = x0 @ x0.T, {}
        for m in ("FFT", "LoRA"):
            x1 = torch.cat(feats[m][d]).double()
            g1 = x1 @ x1.T
            est = res["cka"][m][d] = linear_cka(x0, x1)
            b[m] = cka_on(g0, g1, boots)
            sd = res["boot_sd"][m][d] = float(b[m].std(ddof=1))
            res["ci95"][m][d] = [est - 1.96 * sd, est + 1.96 * sd]
            res["with_counterpart"][m][d] = linear_cka(x0[w], x1[w])
            res["without_counterpart"][m][d] = linear_cka(x0[~w], x1[~w])
            res["without_size_matched"][m][d] = float(cka_on(g0, g1, matched).mean())
        res["diff_lora_minus_fft"][d] = {"estimate": res["cka"]["LoRA"][d] - res["cka"]["FFT"][d],
                                         "boot_sd": float((b["LoRA"] - b["FFT"]).std(ddof=1))}
        print(d, {m: round(res["cka"][m][d], 3) for m in ("FFT", "LoRA")}, flush=True)
    json.dump(res, open(f"{RESULTS}/cka.json", "w"), indent=1)
