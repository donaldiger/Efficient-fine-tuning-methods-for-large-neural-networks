"""
Full fine-tuning (FFT) of an ImageNet-pretrained ResNet18 on CIFAR-10: every convolution weight and the new
head are trainable. BatchNorm (statistics and scale/shift) is frozen, exactly as in LoRA.py, so the two
methods train the same weights and differ only in how those weights may change.

  1. Replace the 1000-class ImageNet head by a new 10-class head (keep a copy of the old head)
  2. Train on CIFAR-10 (shared training loop in common.py: BatchNorm statistics frozen, no weight decay)
  3. CIFAR-10 test accuracy                              -> how well it learned the new task
  4. ImageNet-1k val accuracy with the ORIGINAL head    -> how much of the old task it forgot
  5. Weight geometry: how each weight matrix changed (dW = W_ft - W_0)
Saves CNN/results/fft.json (numbers) and CNN/results/fft.pth (weights).

Run from the repo root: python CNN/FFT.py   (then LoRA.py, then compare.py)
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
                    cifar_model, count_trainable, freeze_bn_params, train, weight_geometry, print_geometry)

parser = argparse.ArgumentParser()
# 0.001, not 0.01: with frozen BatchNorm statistics, lr 0.01 makes training diverge (loss -> NaN)
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
set_seed(args.seed)
os.makedirs(RESULTS, exist_ok=True)
batch_size = 64

# 1. pretrained model, new head
weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
pretrained = torchvision.models.resnet18(weights=weights)
imagenet_head = copy.deepcopy(pretrained.fc)            # original 1000-class head, never trained on CIFAR
resnet = copy.deepcopy(pretrained)
resnet.fc = nn.Linear(512, 10)                          # new head for the 10 CIFAR classes
freeze_bn_params(resnet)                                # BatchNorm fully frozen, exactly as in LoRA
model = cifar_model(resnet)
print(f"Trainable parameters: {count_trainable(model):,} (every conv weight + the head; BatchNorm frozen)")

# 2. train
train_loader, val_loader, test_loader = cifar_loaders(batch_size, seed=args.seed)
train(model, train_loader, val_loader, lr=args.lr, epochs=args.epochs)
torch.save(resnet.state_dict(), f"{RESULTS}/fft.pth")

# 3. new task
_, (cifar_test,) = evaluate(model, test_loader)
print(f"FFT on CIFAR-10 test: {cifar_test:.2f} %")

# 4. old task (ImageNet images are already 224x224, so no upsampling: use the resnet itself)
imagenet = imagenet_loader(imagenet_val_dataset(weights.transforms()), batch_size)
_, (imnet_top1, imnet_top5) = evaluate(with_head(resnet, imagenet_head), imagenet, topk=(1, 5))
print(f"FFT on ImageNet-1k val (original head): top-1 {imnet_top1:.2f} %, top-5 {imnet_top5:.2f} %")

# 5. geometry
geometry = weight_geometry(pretrained, resnet.cpu())
print_geometry(geometry)

with open(f"{RESULTS}/fft.json", "w") as f:
    json.dump({"method": "FFT", "lr": args.lr, "seed": args.seed, "trainable_params": count_trainable(model),
               "cifar_test": cifar_test, "imagenet_top1": imnet_top1, "imagenet_top5": imnet_top5,
               "geometry": geometry}, f, indent=2)
print(f"Saved {RESULTS}/fft.json and {RESULTS}/fft.pth")
