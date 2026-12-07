"""
Quantifies forgetting beyond the original-head accuracy, and tests hypotheses about its cause. No retraining.

MEASURES
  1. Linear probe: a NEW 1000-class linear layer trained on the frozen 512-d features of each model.
     Original-head drop = information lost OR only moved; probe drop = no longer linearly readable.
     Data: ImageNet val split per class into 40 train / 10 test (3 random splits). The L2 strength is chosen
     on 8 of the 40 training images per class, so the test images never influence it.
  2. Linear CKA per stage (1 = same representation as pretrained up to rotation and scale).
INTERVENTIONS (10,000 images: 10 per class, original head; CIFAR on the test set)
  3. Stage swap: pretrained model with the convolutions of ONE part replaced by the fine-tuned ones.
  4. Rank cut: FFT with each convolution's dW cut to its top r singular directions.
     Control: dW scaled down to the SAME norm per layer, keeping all directions.

PREDICTIONS (written before running)
  H1 directions: cutting FFT's dW to rank 8 recovers much more ImageNet accuracy than scaling it to equal norm.
  H2 location:   GeoLoRA's loss comes mostly from conv1 + layer1 + layer2; its layer3/4 swaps cost little.
  H3 moved:      the probe shows smaller differences between methods than the original head does.

Run from the repo root: python CNN/forgetting.py      Saves CNN/results/forgetting.json
"""
import copy
import json
import numpy as np
import torch
import torch.nn as nn
import torchvision
from config import RESULTS, SUBSET_SEED
from common import (device, set_seed, cifar_loaders, cifar_model, evaluate, imagenet_val_dataset,
                    imagenet_val_labels, imagenet_loader, load_finetuned, per_class_subset)

OUT = RESULTS
STAGES = ["layer1", "layer2", "layer3", "layer4"]
PARTS = ["conv1"] + STAGES
set_seed(0)
weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
pre = torchvision.models.resnet18(weights=weights)


def load(name):
    """Fine-tuned model with its CIFAR-10 head."""
    return load_finetuned(f"{OUT}/{name}.pth")


cifar = {"FFT": load("fft"), "LoRA": load("lora"), "GeoLoRA": load("geolora")}     # with their CIFAR heads


def imagenet_version(m):
    """Copy of a fine-tuned model with the original ImageNet head put back."""
    m = copy.deepcopy(m)
    m.fc = copy.deepcopy(pre.fc)
    return m


def convs(m):
    """All convolutions of a model, by name."""
    return {n: c for n, c in m.named_modules() if isinstance(c, nn.Conv2d)}


def cut(m, r, scale_only=False):
    """dW cut to rank r; or, as control, the full dW scaled to the norm that the cut dW has."""
    m, w0 = copy.deepcopy(m), convs(pre)
    with torch.no_grad():
        for n, c in convs(m).items():
            dw = (c.weight - w0[n].weight).flatten(1)
            u, s, vt = torch.linalg.svd(dw, full_matrices=False)
            low = (u[:, :r] * s[:r]) @ vt[:r]
            new = dw * (low.norm() / dw.norm()) if scale_only else low
            c.weight.copy_(w0[n].weight + new.view_as(c.weight))
    return m


models = {"Pretrained": pre, **{n: imagenet_version(m) for n, m in cifar.items()}}
variants = {}                                                     # evaluated on the 10,000 images
for n, m in models.items():
    variants[f"{n} full"] = m
    if n != "Pretrained":
        for part in PARTS:
            v = copy.deepcopy(pre)
            src, dst = convs(m), convs(v)
            with torch.no_grad():
                for k in dst:
                    if k.split(".")[0] == part:
                        dst[k].weight.copy_(src[k].weight)
            variants[f"{n} swap {part}"] = v
cut_cifar = {}
for r in (2, 8, 32):
    for kind, so in (("rank", False), ("scaled", True)):
        c = cut(cifar["FFT"], r, so)
        cut_cifar[f"FFT {kind} {r}"] = c
        variants[f"FFT {kind} {r}"] = imagenet_version(c)
for d in (models, variants):
    for k in d:
        d[k] = d[k].to(device).eval()

labels = torch.tensor(imagenet_val_labels())
subset = torch.zeros(len(labels), dtype=torch.bool)                 # fixed 10,000 images: 10 per class
subset[per_class_subset(labels.numpy(), 10, SUBSET_SEED)] = True

feats = {n: {s: [] for s in STAGES} for n in models}
head_ok = {n: [] for n in models}
correct = {v: 0 for v in variants}
pos = 0
with torch.no_grad():
    for x, y in imagenet_loader(imagenet_val_dataset(weights.transforms()), 128):
        x = x.to(device)
        for n, m in models.items():
            h = m.maxpool(m.relu(m.bn1(m.conv1(x))))
            for s in STAGES:
                h = getattr(m, s)(h)
                f = h.mean((2, 3))
                feats[n][s].append(f.cpu())
            head_ok[n].append((m.fc(f).argmax(1).cpu() == y))
        sel = subset[pos:pos + len(y)]
        if sel.any():
            xs, ys = x[sel.to(device)], y[sel]
            for v, m in variants.items():
                correct[v] += (m(xs).argmax(1).cpu() == ys).sum().item()
        pos += len(y)
        if (pos // 128) % 40 == 0:
            print(pos, flush=True)
feats = {n: {s: torch.cat(v) for s, v in d.items()} for n, d in feats.items()}
head_ok = {n: torch.cat(v) for n, v in head_ok.items()}
res = {"head_top1_50k": {n: 100 * v.float().mean().item() for n, v in head_ok.items()},
       "variants_10k": {v: 100 * c / int(subset.sum()) for v, c in correct.items()}}


def cka(a, b):
    """Linear CKA between two feature matrices [n, d] (feature form)."""
    a, b = a.double(), b.double()
    a, b = a - a.mean(0), b - b.mean(0)
    return ((a.T @ b).norm() ** 2 / ((a.T @ a).norm() * (b.T @ b).norm())).item()


res["cka"] = {n: {s: cka(feats["Pretrained"][s], feats[n][s]) for s in STAGES} for n in models}
res["head_agreement_cosine"] = {n: torch.cosine_similarity(feats[n]["layer4"], feats["Pretrained"]["layer4"]).mean().item()
                                for n in models}
json.dump(res, open(f"{OUT}/forgetting.json", "w"), indent=2)
print(json.dumps(res, indent=1), flush=True)

# 1. linear probe
CE = nn.CrossEntropyLoss()


def fit(x, y, l2):
    """Train a 1000-class linear probe (full batch, Adam, 300 steps) with L2 strength l2."""
    torch.manual_seed(0)
    lin = nn.Linear(512, 1000).to(device)
    nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
    opt = torch.optim.Adam(lin.parameters(), lr=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 300)
    for _ in range(300):                                           # full batch
        opt.zero_grad()
        (CE(lin(x), y) + l2 * lin.weight.pow(2).sum()).backward()
        opt.step(); sched.step()
    return lin


def acc(lin, x, y):
    """Top-1 accuracy (%) of a linear probe."""
    with torch.no_grad():
        return 100 * (lin(x).argmax(1) == y).float().mean().item()


L2S = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]   # first grid stopped at 1e-3, which was always chosen: extended
res["probe"] = {n: {"runs": [], "l2": [], "head_same_images": []} for n in models}
for seed in range(3):
    rk, seen = np.zeros(len(labels), int), {}
    for i in np.random.RandomState(100 + seed).permutation(len(labels)):
        c = int(labels[i]); rk[i] = seen.get(c, 0); seen[c] = rk[i] + 1
    te, va, tr = [torch.tensor(q) for q in (rk < 10, (rk >= 10) & (rk < 18), rk >= 18)]
    for n in models:
        f = feats[n]["layer4"]
        g = lambda mask, mu, sd: (((f[mask] - mu) / sd).to(device), labels[mask].to(device))
        mu, sd = f[tr].mean(0), f[tr].std(0) + 1e-6
        a, b = g(tr, mu, sd), g(va, mu, sd)
        best = max(L2S, key=lambda l: acc(fit(*a, l), *b))
        full = tr | va
        mu, sd = f[full].mean(0), f[full].std(0) + 1e-6
        p = res["probe"][n]
        p["runs"].append(acc(fit(*g(full, mu, sd), best), *g(te, mu, sd)))
        p["l2"].append(best)
        p["head_same_images"].append(100 * head_ok[n][te].float().mean().item())
        print(seed, n, p["runs"][-1], best, p["head_same_images"][-1], flush=True)
    json.dump(res, open(f"{OUT}/forgetting.json", "w"), indent=2)

# 4b. CIFAR accuracy of the cut / scaled FFT models
_, _, test_loader = cifar_loaders(128)
res["cifar"] = {}
for n, m in {**cifar, **cut_cifar}.items():
    _, (a,) = evaluate(cifar_model(copy.deepcopy(m)), test_loader)
    res["cifar"][n] = a
    print("CIFAR", n, a, flush=True)
    json.dump(res, open(f"{OUT}/forgetting.json", "w"), indent=2)
