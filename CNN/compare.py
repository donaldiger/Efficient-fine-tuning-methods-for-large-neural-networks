"""
Collects all results: the accuracies of every model and the geometry graphs.

Needs (run these first, from the repo root):
  CNN/results/from_scratch_cnn.pth  from python CNN/scratch.py   (small CNN trained from scratch, "FS")
  CNN/results/fft.json, .pth         from python CNN/FFT.py
  CNN/results/lora.json, .pth        from python CNN/LoRA.py
  CNN/results/geolora.json, .pth     from python CNN/GeoLoRA.py

Produces in CNN/results/:
  accuracies.png      CIFAR-10 test (FS, FFT, LoRA, GeoLoRA) and ImageNet val (pretrained, FFT, LoRA, GeoLoRA)
  weight_spectra.png  geometry of the WEIGHTS: singular values of W for pretrained / FFT / LoRA / GeoLoRA
  update_spectra.png  geometry of the CHANGE dW = W_ft - W0 for FFT / LoRA / GeoLoRA (how many directions it uses)
  umap.png            geometry of the FEATURES: ImageNet images of 8 classes as 2D points, per model
  umap_layers.png     same, after each of the 4 stages (layer1..layer4), to see WHERE the features change
  summary.json        all numbers

Run from the repo root: python CNN/compare.py
"""
import copy
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms

from config import RESULTS, DATA, FROM_SCRATCH_CKPT, COLOR, UMAP_CLASSES, CLASS_COLORS
from scratch import ConvNet          # the from-scratch architecture (same class that trained the weights)
from common import (device, imagenet_val_dataset, imagenet_val_labels, imagenet_loader, evaluate, weight_matrix,
                    load_finetuned)

OUT = RESULTS
PRETRAINED_IMAGENET_TOP1 = 69.75   # measured with this pipeline (official torchvision value: 69.758)
LAYERS = ["layer1.0.conv1", "layer2.0.conv1", "layer3.0.conv1", "layer4.0.conv1"]   # one per stage
LAYER_COLORS = CLASS_COLORS[:4]


def style(ax):
    """Light grid, no top/right spines."""
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ---------------------------------------------------------------------------
# 1. From-scratch CNN (ConvNet imported from scratch.py)
# ---------------------------------------------------------------------------
fs = ConvNet().to(device)
fs.load_state_dict(torch.load(FROM_SCRATCH_CKPT, map_location=device))
fs_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
fs_test = torch.utils.data.DataLoader(
    torchvision.datasets.CIFAR10(root=DATA, train=False, download=False, transform=fs_transform), batch_size=100)
_, (fs_acc,) = evaluate(fs, fs_test)

fft = json.load(open(f"{OUT}/fft.json"))
lora = json.load(open(f"{OUT}/lora.json"))
geolora = json.load(open(f"{OUT}/geolora.json"))

# ---------------------------------------------------------------------------
# 2. Accuracies
# ---------------------------------------------------------------------------
print(f"\n{'Model':<28}{'CIFAR-10 test':>15}{'ImageNet top-1':>16}{'trainable params':>18}")
print(f"{'From scratch (FS)':<28}{fs_acc:>14.2f}%{'-':>16}{sum(p.numel() for p in fs.parameters()):>18,}")
print(f"{'Pretrained ResNet18':<28}{'-':>15}{PRETRAINED_IMAGENET_TOP1:>15.2f}%{'-':>18}")
print(f"{'FFT':<28}{fft['cifar_test']:>14.2f}%{fft['imagenet_top1']:>15.2f}%{fft['trainable_params']:>18,}")
print(f"{'LoRA (r=' + str(lora['rank']) + ')':<28}{lora['cifar_test']:>14.2f}%{lora['imagenet_top1']:>15.2f}%"
      f"{lora['trainable_params']:>18,}")
print(f"{'GeoLoRA (adaptive rank)':<28}{geolora['cifar_test']:>14.2f}%{geolora['imagenet_top1']:>15.2f}%"
      f"{geolora['trainable_params']:>18,}\n")

# weight geometry, averaged over the 20 convolutions (per-layer values are in the json files)
print(f"{'Change dW = W_ft - W0':<28}{'rel_change':>12}{'rank90 %':>10}{'overlap':>9}{'(random)':>10}")
for name, res in [("FFT", fft), ("LoRA", lora), ("GeoLoRA", geolora)]:
    g = res["geometry"]
    mean = lambda k: sum(r[k] for r in g) / len(g)
    print(f"{name:<28}{mean('rel_change'):>12.3f}{100 * mean('rank90_frac'):>9.1f}%{mean('overlap'):>9.3f}"
          f"{mean('overlap_random'):>10.3f}")
print()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
groups = [("CIFAR-10 test\n(new task)", [("From scratch", fs_acc), ("FFT", fft["cifar_test"]),
                                          ("LoRA", lora["cifar_test"]), ("GeoLoRA", geolora["cifar_test"])]),
          ("ImageNet-1k val, original head\n(old task)", [("Pretrained", PRETRAINED_IMAGENET_TOP1),
                                                           ("FFT", fft["imagenet_top1"]),
                                                           ("LoRA", lora["imagenet_top1"]),
                                                           ("GeoLoRA", geolora["imagenet_top1"])])]
for ax, (title, bars) in zip(axes, groups):
    names, values = zip(*bars)
    ax.bar(names, values, color=[COLOR[n] for n in names], width=0.6)
    for i, v in enumerate(values):
        ax.text(i, v + 1.5, f"{v:.1f} %", ha="center", fontsize=10)
    ax.set_title(title)
    ax.set_ylim(0, 105)
    style(ax)
axes[0].set_ylabel("accuracy (%)")
plt.tight_layout()
plt.savefig(f"{OUT}/accuracies.png", dpi=150)

# ---------------------------------------------------------------------------
# 3. Weight geometry
# ---------------------------------------------------------------------------
weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
models = {"Pretrained": torchvision.models.resnet18(weights=weights),
          "FFT": load_finetuned(f"{OUT}/fft.pth"),
          "LoRA": load_finetuned(f"{OUT}/lora.pth"),
          "GeoLoRA": load_finetuned(f"{OUT}/geolora.pth")}

# 3a. singular values of W itself, one graph per model (same layers, same axes)
fig, axes = plt.subplots(1, len(models), figsize=(4.7 * len(models), 4.5), sharey=True)
for ax, (name, m) in zip(axes, models.items()):
    for layer, c in zip(LAYERS, LAYER_COLORS):
        s = torch.linalg.svdvals(weight_matrix(m.get_submodule(layer))).numpy()
        ax.plot(np.arange(1, len(s) + 1) / len(s), s, color=c, linewidth=2, label=layer)
    ax.set_yscale("log")
    ax.set_title(f"{name}: singular values of W")
    ax.set_xlabel("direction index / number of directions")
    style(ax)
axes[0].set_ylabel("singular value (log scale)")
axes[0].legend(frameon=False)
plt.tight_layout()
plt.savefig(f"{OUT}/weight_spectra.png", dpi=150)

# 3b. how many directions the CHANGE uses: cumulative energy of the singular values of dW
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, name in zip(axes, ["FFT", "LoRA", "GeoLoRA"]):
    for layer, c in zip(LAYERS, LAYER_COLORS):
        dw = weight_matrix(models[name].get_submodule(layer)) - weight_matrix(models["Pretrained"].get_submodule(layer))
        s = torch.linalg.svdvals(dw).numpy()
        energy = np.cumsum(s ** 2) / np.sum(s ** 2)
        ax.plot(np.arange(1, len(s) + 1), energy, color=c, linewidth=2, label=layer)
        if name == "GeoLoRA":                       # the rank GeoLoRA chose for this layer
            ax.axvline(geolora["ranks"][layer], color=c, linewidth=1, linestyle=":")
    ax.axhline(0.9, color="grey", linewidth=1, linestyle="--")
    if name == "LoRA":
        ax.axvline(lora["rank"], color="grey", linewidth=1, linestyle=":")
    ax.set_xscale("log")
    ax.set_title(f"{name}: directions used by the change dW")
    ax.set_xlabel("number of directions (log scale)")
    style(ax)
axes[0].set_ylabel("share of dW's energy covered")
axes[0].legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.savefig(f"{OUT}/update_spectra.png", dpi=150)

# ---------------------------------------------------------------------------
# 4. Feature geometry: UMAP of ImageNet features, one graph per model, all in the same 2D map
# ---------------------------------------------------------------------------
import umap

categories = weights.meta["categories"]
class_ids = [categories.index(c) for c in UMAP_CLASSES]
labels_all = imagenet_val_labels()
indices = [i for i, l in enumerate(labels_all) if l in class_ids]            # 50 images per class
loader = imagenet_loader(imagenet_val_dataset(weights.transforms()), 64, indices=indices)

# features after each of the 4 stages, averaged over the spatial positions:
# layer1 -> 64-d, layer2 -> 128-d, layer3 -> 256-d, layer4 -> 512-d (= exactly the features the head sees)
STAGES = ["layer1", "layer2", "layer3", "layer4"]
feats = {}
for name, m in models.items():
    net = copy.deepcopy(m).to(device).eval()
    captured, out, labs = {}, {s: [] for s in STAGES}, []
    hooks = [net.get_submodule(s).register_forward_hook(                      # store each stage's output
                 lambda mod, inp, o, s=s: captured.__setitem__(s, o.mean(dim=(2, 3)).cpu())) for s in STAGES]
    with torch.no_grad():
        for x, y in loader:
            net(x.to(device))
            for s in STAGES:
                out[s].append(captured[s])
            labs.append(y)
    for h in hooks:
        h.remove()
    feats[name] = {s: torch.cat(v).numpy() for s, v in out.items()}
labels = torch.cat(labs).numpy()


def umap_row(axes, stage):
    """One UMAP fitted on the features of all the models at this stage, so positions are comparable
    between the models in the row (not between rows: every stage gets its own map)."""
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit(
        np.concatenate([feats[name][stage] for name in models]))
    for ax, name in zip(axes, models):
        xy = reducer.transform(feats[name][stage])
        for cid, cname, c in zip(class_ids, UMAP_CLASSES, CLASS_COLORS):
            pts = xy[labels == cid]
            ax.scatter(pts[:, 0], pts[:, 1], s=10, color=c, alpha=0.8, label=cname)
        ax.set_xticks([])
        ax.set_yticks([])


# 4a. last layer only (the features the classifier sees)
fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5), sharex=True, sharey=True)
umap_row(axes, "layer4")
for ax, name in zip(axes, models):
    ax.set_title(f"{name}")
axes[0].legend(markerscale=2, fontsize=8, frameon=False, loc="best")
plt.tight_layout()
plt.savefig(f"{OUT}/umap.png", dpi=150)

# 4b. after every stage: rows = layer1..layer4 (shallow -> deep), columns = models
fig, axes = plt.subplots(len(STAGES), len(models), figsize=(5 * len(models), 5 * len(STAGES)),
                         sharex="row", sharey="row")
for row, stage in zip(axes, STAGES):
    umap_row(row, stage)
    row[0].set_ylabel(f"after {stage} ({feats['Pretrained'][stage].shape[1]}-d)", fontsize=12)
for ax, name in zip(axes[0], models):
    ax.set_title(f"{name}")
axes[0, 0].legend(markerscale=2, fontsize=8, frameon=False, loc="best")
plt.tight_layout()
plt.savefig(f"{OUT}/umap_layers.png", dpi=150)

json.dump({"from_scratch_cifar_test": fs_acc, "pretrained_imagenet_top1": PRETRAINED_IMAGENET_TOP1,
           "fft": {k: fft[k] for k in ("cifar_test", "imagenet_top1", "imagenet_top5", "trainable_params")},
           "lora": {k: lora[k] for k in ("cifar_test", "imagenet_top1", "imagenet_top5", "trainable_params")},
           "geolora": {k: geolora[k] for k in ("cifar_test", "imagenet_top1", "imagenet_top5", "trainable_params",
                                               "ranks")}},
          open(f"{OUT}/summary.json", "w"), indent=2)
print(f"Saved {OUT}/accuracies.png, weight_spectra.png, update_spectra.png, umap.png, umap_layers.png, summary.json")
