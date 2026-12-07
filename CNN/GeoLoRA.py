"""
GeoLoRA fine-tuning of an ImageNet-pretrained ResNet18 on CIFAR-10
(Schotthoefer et al., "GeoLoRA: Geometric integration for parameter efficient fine-tuning", ICLR 2025).

Every convolution keeps its pretrained weight W0 frozen and learns a low-rank update in SVD-like form:
    W = W0 + U S V^T        (U: [out, r], V: [in*k*k, r] orthonormal, S: [r, r])
Unlike LoRA, the rank r of every layer ADAPTS during training (basis augmentation + SVD truncation with
tolerance tau), so the method itself decides how many directions each layer may change.
Trainable: U, S, V of all 20 convolutions + the new 10-class head. Frozen: everything else, incl. BatchNorm.

Same data, BatchNorm handling, early stopping and measurements as FFT.py and LoRA.py. The optimizer and
schedule are the authors' (AdamW, lr 1e-3, tau 0.15, augmentation every 51 batches), see train_geolora.
Saves CNN/results/geolora.json (numbers) and CNN/results/geolora.pth (merged weights, a plain ResNet18).

Run from the repo root: python CNN/GeoLoRA.py
"""
import argparse
import copy
import json
import os

import torch
import torch.nn as nn
import torchvision

from config import RESULTS
from common import (set_seed, cifar_loaders, imagenet_val_dataset, imagenet_loader, evaluate, with_head,
                    cifar_model, add_geolora, train_geolora, merge_lora, weight_geometry, print_geometry)

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=1e-3)          # authors' value (run_vit_dlrt_lora.sh)
parser.add_argument("--rank", type=int, default=8)             # INITIAL rank (same as LoRA); it then adapts
parser.add_argument("--tau", type=float, default=0.15)         # truncation tolerance (authors' value)
parser.add_argument("--coeff_steps", type=int, default=50)     # batches between augmentations (authors' value)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
set_seed(args.seed)
os.makedirs(RESULTS, exist_ok=True)
batch_size = 64

# 1. pretrained model, GeoLoRA adapters, new head
weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
pretrained = torchvision.models.resnet18(weights=weights)
imagenet_head = copy.deepcopy(pretrained.fc)            # original 1000-class head, never trained on CIFAR
resnet = copy.deepcopy(pretrained)
layers = add_geolora(resnet, r=args.rank)               # freezes everything, adds U, S, V
resnet.fc = nn.Linear(512, 10)                          # new head for the 10 CIFAR classes (trainable)
model = cifar_model(resnet)
head_params = sum(p.numel() for p in resnet.fc.parameters())

# 2. train
train_loader, val_loader, test_loader = cifar_loaders(batch_size, seed=args.seed)
train_geolora(model, layers, train_loader, val_loader, lr=args.lr, epochs=args.epochs, tau=args.tau,
              coeff_steps=args.coeff_steps)
ranks = {name: m.r for name, m in resnet.named_modules() if hasattr(m, "rank")}
params = sum(l.n_params() for l in layers) + head_params      # parameters in use at the final ranks
print(f"Final ranks: {ranks}")
print(f"Parameters at the final ranks: {params:,} "
      f"({100 * params / sum(p.numel() for p in pretrained.parameters()):.1f} % of the model)")
merged = merge_lora(resnet)                             # plain ResNet18 with W = W0 + dW in every conv
torch.save(merged.state_dict(), f"{RESULTS}/geolora.pth")

# 3. new task
_, (cifar_test,) = evaluate(model, test_loader)
print(f"GeoLoRA on CIFAR-10 test: {cifar_test:.2f} %")

# 4. old task (ImageNet images are already 224x224, so no upsampling)
imagenet = imagenet_loader(imagenet_val_dataset(weights.transforms()), batch_size)
_, (imnet_top1, imnet_top5) = evaluate(with_head(merged, imagenet_head), imagenet, topk=(1, 5))
print(f"GeoLoRA on ImageNet-1k val (original head): top-1 {imnet_top1:.2f} %, top-5 {imnet_top5:.2f} %")

# 5. geometry
geometry = weight_geometry(pretrained, merged.cpu())
print_geometry(geometry)

with open(f"{RESULTS}/geolora.json", "w") as f:
    json.dump({"method": "GeoLoRA", "lr": args.lr, "rank_init": args.rank, "tau": args.tau,
               "coeff_steps": args.coeff_steps, "seed": args.seed, "ranks": ranks, "trainable_params": params,
               "cifar_test": cifar_test, "imagenet_top1": imnet_top1, "imagenet_top5": imnet_top5,
               "geometry": geometry}, f, indent=2)
print(f"Saved {RESULTS}/geolora.json and {RESULTS}/geolora.pth")
