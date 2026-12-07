"""
LoRA fine-tuning of an ImageNet-pretrained ResNet18 on CIFAR-10.

Every convolution keeps its pretrained weight W0 frozen and learns only a low-rank update:
    W = W0 + (alpha / r) * B @ A        (B: [out, r], A: [r, in*k*k], so rank(dW) <= r)
Trainable: the LoRA matrices A, B of all 20 convolutions + the new 10-class head.
Frozen: all pretrained weights, including BatchNorm's scale/shift and statistics.

Same steps, data, training loop and measurements as FFT.py, so the two can be compared directly.
Saves CNN/results/lora.json (numbers) and CNN/results/lora.pth (merged weights, a plain ResNet18).

Run from the repo root: python CNN/LoRA.py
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
                    cifar_model, count_trainable, train, add_lora, merge_lora, weight_geometry, print_geometry)

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=0.01)
parser.add_argument("--rank", type=int, default=8)
parser.add_argument("--alpha", type=float, default=16)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
set_seed(args.seed)
os.makedirs(RESULTS, exist_ok=True)
batch_size = 64

# 1. pretrained model, LoRA adapters, new head
weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
pretrained = torchvision.models.resnet18(weights=weights)
imagenet_head = copy.deepcopy(pretrained.fc)            # original 1000-class head, never trained on CIFAR
resnet = add_lora(copy.deepcopy(pretrained), r=args.rank, alpha=args.alpha)   # freezes everything, adds A, B
resnet.fc = nn.Linear(512, 10)                          # new head for the 10 CIFAR classes (trainable)
model = cifar_model(resnet)
print(f"Trainable parameters: {count_trainable(model):,} "
      f"({100 * count_trainable(model) / sum(p.numel() for p in pretrained.parameters()):.1f} % of FFT)")

# 2. train
train_loader, val_loader, test_loader = cifar_loaders(batch_size, seed=args.seed)
train(model, train_loader, val_loader, lr=args.lr, epochs=args.epochs)
merged = merge_lora(resnet)                             # plain ResNet18 with W = W0 + dW in every conv
torch.save(merged.state_dict(), f"{RESULTS}/lora.pth")

# 3. new task
_, (cifar_test,) = evaluate(model, test_loader)
print(f"LoRA on CIFAR-10 test: {cifar_test:.2f} %")

# 4. old task (ImageNet images are already 224x224, so no upsampling)
imagenet = imagenet_loader(imagenet_val_dataset(weights.transforms()), batch_size)
_, (imnet_top1, imnet_top5) = evaluate(with_head(merged, imagenet_head), imagenet, topk=(1, 5))
print(f"LoRA on ImageNet-1k val (original head): top-1 {imnet_top1:.2f} %, top-5 {imnet_top5:.2f} %")

# 5. geometry
geometry = weight_geometry(pretrained, merged.cpu())
print_geometry(geometry)

with open(f"{RESULTS}/lora.json", "w") as f:
    json.dump({"method": "LoRA", "lr": args.lr, "rank": args.rank, "alpha": args.alpha, "seed": args.seed,
               "trainable_params": count_trainable(model), "cifar_test": cifar_test,
               "imagenet_top1": imnet_top1, "imagenet_top5": imnet_top5, "geometry": geometry}, f, indent=2)
print(f"Saved {RESULTS}/lora.json and {RESULTS}/lora.pth")
