"""
Intruder dimensions - Part 2: do LoRA's intruders cause part of its forgetting? (intervention as in Shuttleworth et al.)
No training. Every setting modifies the merged weights of a saved model and is evaluated on:
  - CIFAR-10 test (10,000 images, its own CIFAR head)
  - a FIXED ImageNet subset of 10,000 val images (10 per class, seed 0; the same subset as forgetting.py), original head
Settings (k = 10, eps = 0.5, intruders found as in intruders.py):
  LoRA intruders, lambda in {0, 0.25, 0.5, 0.75}: W1' = W1 - (1 - lambda) * s_j u_j v_j^T for each intruder j
  LoRA control, same lambdas: the same number of NON-intruder singular directions of W1, each the non-intruder closest
      in rank to an intruder of that layer
  LoRA per stage, lambda = 0: intruders (and, separately, the control) of one stage only
  FFT (no intruders): the same operation on the same rank positions as LoRA's intruders in each layer
--full: also evaluates LoRA unmodified, intruders lambda 0 and control lambda 0 on all 50,000 ImageNet val images.
--full --lam075: the same for the two lambda = 0.75 settings.
Per-image top-1 predictions are saved (.npz) so later analyses need no re-run.
Saves CNN/results/intruder_intervention.json, intruder_preds_*.npz, intruder_intervention.png

Run from the repo root: python CNN/intruder_intervention.py [--full [--lam075]] [--plot-only]
"""
import argparse
import copy
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision

from config import RESULTS, SUBSET_SEED
from common import (device, set_seed, cifar_loaders, cifar_model, imagenet_val_dataset, imagenet_val_labels,
                    imagenet_loader, weight_matrix, intruder_scores, intruders, scale_directions,
                    load_finetuned, per_class_subset)

parser = argparse.ArgumentParser()
parser.add_argument("--full", action="store_true")
parser.add_argument("--lam075", action="store_true")   # with --full: the lambda = 0.75 settings instead
parser.add_argument("--plot-only", action="store_true")   # redraw the figure from the saved json
parser.add_argument("--out", default=None)                # with --plot-only: folder for the figure
args = parser.parse_args()
set_seed(0)
OUT = RESULTS
K, EPS, LAMS = 10, 0.5, [0.0, 0.25, 0.5, 0.75]


def plot(acc_c: dict, acc_i: dict, out: str = OUT) -> None:
    """Accuracy vs lambda (intruders, control, FFT same positions) on ImageNet 10k and CIFAR-10."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    lams = LAMS + [1.0]
    for ax, acc, title in ((axes[0], acc_i, "ImageNet top-1 (10k subset, original head)"),
                           (axes[1], acc_c, "CIFAR-10 test")):
        for kind, col, ls in (("LoRA intruders", "#1baf7a", "-"), ("LoRA control", "#1baf7a", ":"),
                              ("FFT same positions", "#eb6834", ":")):
            unmod = acc["FFT unmodified" if kind.startswith("FFT") else "LoRA unmodified"]
            ax.plot(lams, [acc[f"{kind} lambda={l}"] for l in LAMS] + [unmod], "o", color=col, ls=ls, lw=2, label=kind)
        ax.set_xlabel("lambda (1 = unmodified, 0 = directions removed)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].axhline(acc_i["Pretrained"], color="#2a78d6", lw=1, ls="--", label="pretrained")
    axes[0].legend(fontsize=8)
    axes[0].set_ylabel("accuracy (%)")
    plt.tight_layout()
    plt.savefig(f"{out}/intruder_intervention.png", dpi=150)


if args.plot_only:
    saved = json.load(open(f"{OUT}/intruder_intervention.json"))
    plot(saved["cifar"], saved["imagenet_10k"], args.out or OUT)
    raise SystemExit(0)

weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
pre = torchvision.models.resnet18(weights=weights)


def load(name):
    """Fine-tuned model with its CIFAR-10 head."""
    return load_finetuned(f"{OUT}/{name}.pth")


base = {"LoRA": load("lora"), "FFT": load("fft")}
conv_names = [n for n, m in pre.named_modules() if isinstance(m, nn.Conv2d)]
P0 = dict(pre.named_modules())


def stage(n):
    """Stage of a conv name (layer1..layer4 or conv1)."""
    return n.split(".")[0]


# SVD of every fine-tuned conv, intruders of LoRA, matched control directions
svd, sel_intr, sel_ctrl = {}, {}, {}
for meth, model in base.items():
    M = dict(model.named_modules())
    for n in conv_names:
        svd[meth, n] = intruder_scores(weight_matrix(P0[n]), weight_matrix(M[n]), k=K)
for n in conv_names:
    intr = intruders(svd["LoRA", n]["maxcos"], K, EPS)
    non = [j for j in range(len(svd["LoRA", n]["s1"])) if j not in intr]
    ctrl = []
    for j in intr:                                        # nearest non-intruder in rank, not yet used
        c = min((x for x in non if x not in ctrl), key=lambda x: (abs(x - j), x))
        ctrl.append(c)
    if intr:
        sel_intr[n], sel_ctrl[n] = intr, ctrl
print("LoRA intruders (rank positions, 0-based):", sel_intr)
print("LoRA control directions:                ", sel_ctrl)
assert sum(map(len, sel_intr.values())) == sum(map(len, sel_ctrl.values()))


def modified(meth, sel, lam):
    """Copy of the fine-tuned model (CIFAR head) with the selected directions of W1 scaled by lam."""
    m = copy.deepcopy(base[meth])
    M = dict(m.named_modules())
    with torch.no_grad():
        for n, idx in sel.items():
            s = svd[meth, n]
            w1 = weight_matrix(M[n])
            new = scale_directions(w1, s["u1"], s["s1"], s["v1t"], idx, lam)
            M[n].weight.copy_(new.view_as(M[n].weight).float())
    return m


# test before use: lambda = 1 is a no-op; lambda = 0 removes exactly the chosen singular values
t = modified("LoRA", sel_intr, 1.0)
assert all(torch.allclose(dict(t.named_modules())[n].weight, dict(base["LoRA"].named_modules())[n].weight, atol=1e-6)
           for n in conv_names)
n0 = next(iter(sel_intr))
w = weight_matrix(dict(modified("LoRA", {n0: sel_intr[n0]}, 0.0).named_modules())[n0])
kept = [j for j in range(20) if j not in sel_intr[n0]]
assert torch.allclose(torch.linalg.svdvals(w)[:len(kept)], svd["LoRA", n0]["s1"][kept], rtol=1e-4)
print("intervention self-test passed")

settings = {"Pretrained": copy.deepcopy(pre), "LoRA unmodified": base["LoRA"], "FFT unmodified": base["FFT"]}
for lam in LAMS:
    settings[f"LoRA intruders lambda={lam}"] = modified("LoRA", sel_intr, lam)
    settings[f"LoRA control lambda={lam}"] = modified("LoRA", sel_ctrl, lam)
    settings[f"FFT same positions lambda={lam}"] = modified("FFT", sel_intr, lam)
for st in sorted({stage(n) for n in sel_intr}):
    settings[f"LoRA intruders {st} only lambda=0"] = modified("LoRA", {n: i for n, i in sel_intr.items() if stage(n) == st}, 0.0)
    settings[f"LoRA control {st} only lambda=0"] = modified("LoRA", {n: i for n, i in sel_ctrl.items() if stage(n) == st}, 0.0)
print(len(settings), "settings")


def imagenet_version(m):
    """Copy of a model with the original ImageNet head, on the device, in eval mode."""
    m = copy.deepcopy(m)
    m.fc = copy.deepcopy(pre.fc)
    return m.to(device).eval()


def run(names, loader, make):
    """Evaluate the named settings batch by batch on one loader; returns labels, predictions, accuracies."""
    nets = {s: make(settings[s]) for s in names}
    preds = {s: [] for s in names}
    ys = []
    t0 = time.time()
    with torch.no_grad():
        for b, (x, y) in enumerate(loader):
            x = x.to(device)
            for s, net in nets.items():
                preds[s].append(net(x).argmax(1).cpu())
            ys.append(y)
            if b % 20 == 0:
                print(f"  batch {b}, {time.time() - t0:.0f} s", flush=True)
    ys = torch.cat(ys)
    preds = {s: torch.cat(p) for s, p in preds.items()}
    return ys.numpy(), {s: p.numpy() for s, p in preds.items()}, {s: 100 * (p == ys).float().mean().item() for s, p in preds.items()}


labels = np.array(imagenet_val_labels())
subset = per_class_subset(labels, 10, SUBSET_SEED)                  # fixed 10,000 images: 10 per class
inet = imagenet_val_dataset(weights.transforms())
_, _, cifar_test = cifar_loaders(128)
res_path = f"{OUT}/intruder_intervention.json"
if not args.full:
    names = [s for s in settings if s != "Pretrained"]
    y_c, p_c, acc_c = run(names, cifar_test, lambda m: cifar_model(copy.deepcopy(m)).to(device).eval())
    y_i, p_i, acc_i = run(list(settings), imagenet_loader(inet, 128, indices=subset), imagenet_version)
    np.savez_compressed(f"{OUT}/intruder_preds_sweep.npz", cifar_labels=y_c, imagenet_labels=y_i,
                        imagenet_indices=subset, **{f"cifar|{s}": p for s, p in p_c.items()},
                        **{f"imagenet10k|{s}": p for s, p in p_i.items()})
    res = {"k": K, "eps": EPS, "intruders": sel_intr, "control": sel_ctrl, "cifar": acc_c, "imagenet_10k": acc_i}
    json.dump(res, open(res_path, "w"), indent=1)
    ref_c, ref_i = acc_c["LoRA unmodified"], acc_i["LoRA unmodified"]
    print(f"\n{'setting':<42}{'CIFAR-10':>10}{'ImageNet 10k':>14}{'dCIFAR':>8}{'dImNet':>8}")
    for s in settings:
        c = acc_c.get(s, float("nan"))
        ref = (acc_c["FFT unmodified"], acc_i["FFT unmodified"]) if s.startswith("FFT") else (ref_c, ref_i)
        print(f"{s:<42}{c:>10.2f}{acc_i[s]:>14.2f}{c - ref[0]:>8.2f}{acc_i[s] - ref[1]:>8.2f}")
    plot(acc_c, acc_i)
else:
    keys = ["LoRA unmodified", "LoRA intruders lambda=0.0", "LoRA control lambda=0.0"]
    if args.lam075:
        keys = ["LoRA intruders lambda=0.75", "LoRA control lambda=0.75"]
    y_i, p_i, acc_i = run(keys, imagenet_loader(inet, 128), imagenet_version)
    np.savez_compressed(f"{OUT}/intruder_preds_full50k{'_lam075' if args.lam075 else ''}.npz", imagenet_labels=y_i,
                        **{f"imagenet50k|{s}": p for s, p in p_i.items()})
    res = json.load(open(res_path))
    res.setdefault("imagenet_50k", {}).update(acc_i)
    json.dump(res, open(res_path, "w"), indent=1)
    for s in keys:
        print(f"{s:<32} ImageNet 50k: {acc_i[s]:.2f}")
print("done")
