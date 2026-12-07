"""
ImageNet predictions of pretrained, FFT and LoRA (original head) on all 50,000 val images, and top-1 split into
classes with / without a CIFAR-10 counterpart (class_map.json).

Saves imagenet_preds.npz (labels + top-5 per model) and group_accuracy.json in CNN/results.
Run from the repo root: python CNN/predictions.py [--stats-only]
  --stats-only: recompute the json from imagenet_preds.npz (seconds). Full pass: ~16 min plugged in.
"""
import argparse
import json

import numpy as np
import torch
import torchvision

from common import device, imagenet_val_dataset, imagenet_loader, load_finetuned
from config import RESULTS, FIGURES, COLOR

MODELS = ["Pretrained", "FFT", "LoRA"]


def group_accuracy(top1, labels, cmap):
    """Top-1 (%) overall, with / without counterpart, per CIFAR-10 class, and 'right CIFAR-10 group' accuracy."""
    classes = [c for c, ls in cmap["groups"].items() if ls]
    group_of = np.full(1000, -1)
    for i, c in enumerate(classes):
        group_of[cmap["groups"][c]] = i
    ok = top1 == labels
    w = group_of[labels] >= 0

    def pct(mask):
        p = ok[mask].mean()
        return {"acc": 100 * p, "n": int(mask.sum()), "se": 100 * np.sqrt(p * (1 - p) / mask.sum())}

    same = group_of[top1[w]] == group_of[labels[w]]
    return {"all": pct(np.ones_like(ok)), "with_counterpart": pct(w), "without_counterpart": pct(~w),
            "per_cifar_class": {c: pct(group_of[labels] == i) for i, c in enumerate(classes)},
            "with_counterpart_same_group": {"acc": 100 * same.mean(), "n": int(w.sum())}}


def drop_difference(top1, labels, cmap, n_boot=2000):
    """
    Per model: drop(with) - drop(without) in points, with a 95 % bootstrap CI (images resampled within each group,
    pretrained and model on the same draws); share of errors on related images that stay in the right group;
    dog breeds: top-1 and 'predicted some dog'.
    """
    w = np.isin(labels, cmap["with_counterpart"])
    iw, io = np.where(w)[0], np.where(~w)[0]
    ok = {m: p == labels for m, p in top1.items()}
    group_of = np.full(1000, -1)
    for i, ls in enumerate(cmap["groups"].values()):
        group_of[ls] = i
    dogs = np.isin(labels, cmap["groups"]["dog"])
    out = {}
    for m, p in top1.items():
        err = w & (p != labels)
        out[m] = {"errors_with_in_right_group": 100 * (group_of[p[err]] == group_of[labels[err]]).mean(),
                  "dog_top1": 100 * ok[m][dogs].mean(),
                  "dog_predicted_some_dog": 100 * np.isin(p[dogs], cmap["groups"]["dog"]).mean()}
        if m == "Pretrained":
            continue
        rng = np.random.RandomState(0)

        def diff(a, b):
            return 100 * ((ok["Pretrained"][a].mean() - ok[m][a].mean()) - (ok["Pretrained"][b].mean() - ok[m][b].mean()))
        bs = [diff(rng.choice(iw, len(iw)), rng.choice(io, len(io))) for _ in range(n_boot)]
        out[m].update({"drop_with_minus_without": diff(iw, io),
                       "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                       "retention_with": 100 * ok[m][iw].mean() / ok["Pretrained"][iw].mean(),
                       "retention_without": 100 * ok[m][io].mean() / ok["Pretrained"][io].mean()})
    return out


def plot_groups(res, out=FIGURES):
    """Bar chart of the group accuracies."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = [("all", "all 1,000 classes"), ("with_counterpart", "212 classes WITH a\nCIFAR-10 counterpart"),
            ("without_counterpart", "788 classes WITHOUT"),
            ("with_counterpart_same_group", "WITH, counted correct if\nin the right CIFAR-10 group")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, m in enumerate(MODELS):
        vals = [res["groups"][m][c]["acc"] for c, _ in cols]
        xs = np.arange(len(cols)) + (i - 1) * 0.27
        ax.bar(xs, vals, 0.25, color=COLOR[m], label=m)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1, f"{v:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([t for _, t in cols], fontsize=8.5)
    ax.set_ylabel("ImageNet top-1 (%), original head")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    ax.set_title("Forgetting by class group (all 50,000 val images)")
    plt.tight_layout()
    plt.savefig(f"{out}/group_accuracy.png", dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stats-only", action="store_true")
    args = p.parse_args()
    if args.stats_only:
        z = np.load(f"{RESULTS}/imagenet_preds.npz")
        labels, top5 = z["labels"], {m: z[f"top5|{m}"] for m in MODELS}
    else:
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        pre = torchvision.models.resnet18(weights=weights)
        nets = {"Pretrained": pre, "FFT": load_finetuned(f"{RESULTS}/fft.pth", pre.fc),
                "LoRA": load_finetuned(f"{RESULTS}/lora.pth", pre.fc)}
        nets = {m: n.to(device).eval() for m, n in nets.items()}
        top5, ys = {m: [] for m in MODELS}, []
        with torch.no_grad():
            for b, (x, y) in enumerate(imagenet_loader(imagenet_val_dataset(weights.transforms()), 128)):
                for m, net in nets.items():
                    top5[m].append(net(x.to(device)).topk(5, dim=1).indices.cpu().short())
                ys.append(y)
                if b % 40 == 0:
                    print("batch", b, flush=True)
        labels, top5 = torch.cat(ys).numpy(), {m: torch.cat(v).numpy() for m, v in top5.items()}
        np.savez_compressed(f"{RESULTS}/imagenet_preds.npz", labels=labels, **{f"top5|{m}": v for m, v in top5.items()})

    cmap = json.load(open(f"{RESULTS}/class_map.json"))
    top1 = {m: v[:, 0].astype(int) for m, v in top5.items()}
    res = {"n_images": len(labels), "top5_acc": {m: 100 * (v == labels[:, None]).any(1).mean() for m, v in top5.items()},
           "groups": {m: group_accuracy(top1[m], labels, cmap) for m in MODELS},
           "drop_difference": drop_difference(top1, labels, cmap)}
    json.dump(res, open(f"{RESULTS}/group_accuracy.json", "w"), indent=1)
    for m, g in res["groups"].items():
        print(f"{m:<11} all {g['all']['acc']:.2f}  with {g['with_counterpart']['acc']:.2f}  "
              f"without {g['without_counterpart']['acc']:.2f}  same group {g['with_counterpart_same_group']['acc']:.2f}")
