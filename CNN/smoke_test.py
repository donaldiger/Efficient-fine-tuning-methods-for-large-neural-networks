"""
Check that the code still reproduces the saved results (~2 min, no training):
headline numbers, intruder statistics recomputed from the weights, and predictions on 256 ImageNet / 1,000 CIFAR images.
Run from the repo root: python CNN/smoke_test.py
"""
import copy
import json

import numpy as np
import torch
import torchvision

import intruders
from common import device, cifar_loaders, cifar_model, imagenet_val_dataset, imagenet_loader, load_finetuned
from config import RESULTS

s = json.load(open(f"{RESULTS}/summary.json"))
assert (s["pretrained_imagenet_top1"], s["fft"]["cifar_test"], s["fft"]["imagenet_top1"], s["lora"]["cifar_test"],
        s["lora"]["imagenet_top1"], s["from_scratch_cifar_test"]) == (69.75, 95.51, 36.902, 95.33, 48.74, 80.99)
print("1. headline numbers unchanged")

new, old = intruders.compute(save=False), json.load(open(f"{RESULTS}/intruders.json"))
assert new["total"] == old["total"] and new["per_stage"] == old["per_stage"]
print("2. intruder statistics == intruders.json")

weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
pre = torchvision.models.resnet18(weights=weights)
saved = np.load(f"{RESULTS}/imagenet_preds.npz")
loader = imagenet_loader(imagenet_val_dataset(weights.transforms()), 128, indices=range(256))
for m, net in {"Pretrained": pre, "FFT": load_finetuned(f"{RESULTS}/fft.pth", pre.fc),
               "LoRA": load_finetuned(f"{RESULTS}/lora.pth", pre.fc)}.items():
    net = net.to(device).eval()
    with torch.no_grad():
        p = torch.cat([net(x.to(device)).argmax(1).cpu() for x, _ in loader]).numpy()
    assert (p == saved[f"top5|{m}"][:256, 0]).mean() >= 255 / 256      # MPS may flip one tie
print("3. ImageNet predictions match imagenet_preds.npz")

saved = np.load(f"{RESULTS}/intruder_preds_sweep.npz")
_, _, test = cifar_loaders(100)
sub = torch.utils.data.DataLoader(torch.utils.data.Subset(test.dataset, range(1000)), batch_size=100)
for key, name in (("FFT unmodified", "fft"), ("LoRA unmodified", "lora")):
    net = cifar_model(copy.deepcopy(load_finetuned(f"{RESULTS}/{name}.pth"))).eval()
    with torch.no_grad():
        p = torch.cat([net(x.to(device)).argmax(1).cpu() for x, _ in sub]).numpy()
    assert (p == saved[f"cifar|{key}"][:1000]).mean() >= 0.999
print("4. CIFAR-10 predictions match intruder_preds_sweep.npz")
print("SMOKE TEST PASSED")
