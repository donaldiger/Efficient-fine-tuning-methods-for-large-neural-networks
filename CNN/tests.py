"""
Unit tests on synthetic data (no ImageNet needed except for the class map). Run: python CNN/tests.py
  1. intruder functions   2. CKA, subsets, stage features   3. class map   4. outlook derivations (page section 19)
"""
import numpy as np
import torch
import torchvision

from common import (intruder_scores, intruders, random_maxcos, scale_directions, linear_cka, centered_gram,
                    per_class_subset, stage_features)

D = torch.float64
g = torch.Generator().manual_seed(0)


def rand_w0(out, n):
    """Random matrix with a decaying spectrum like a trained layer (s_i = 1/(1+i)^0.7)."""
    a = torch.linalg.qr(torch.randn(out, out, generator=g, dtype=D))[0]
    b = torch.linalg.qr(torch.randn(n, min(out, n), generator=g, dtype=D))[0]
    s = 1.0 / (1 + torch.arange(min(out, n), dtype=D)) ** 0.7
    return a[:, :min(out, n)] @ torch.diag(s) @ b.T


def unit(n):
    x = torch.randn(n, generator=g, dtype=D)
    return x / x.norm()


# 1. intruders
for out, n in ((64, 576), (512, 4608)):
    for seed in range(5):
        w0 = rand_w0(out, n)
        s1 = torch.linalg.svdvals(w0)[0]
        assert intruders(intruder_scores(w0, w0, k=10)["maxcos"], 10, 0.5) == []          # W1 = W0 -> none
        u, v = unit(out), unit(n)
        w1 = w0 + 2 * s1 * torch.outer(u, v)                                               # planted spike
        sc = intruder_scores(w0, w1, k=10)
        assert intruders(sc["maxcos"], 10, 0.5) == [0]                                     # exactly one, on top
        assert abs((sc["u1"][:, 0] @ u).abs() - 1) < 0.05
        noisy = w0 + 1e-3 * s1 * torch.randn(out, n, generator=g, dtype=D) / n ** 0.5
        assert intruders(intruder_scores(w0, noisy, k=10)["maxcos"], 10, 0.5) == []        # small noise -> none
        assert (scale_directions(w1, sc["u1"], sc["s1"], sc["v1t"], [0], 1.0) - w1).abs().max() < 1e-10
        s_after = torch.linalg.svdvals(scale_directions(w1, sc["u1"], sc["s1"], sc["v1t"], [0], 0.0))
        assert torch.allclose(s_after[:9], sc["s1"][1:10], atol=1e-9)                     # lam = 0 removes it
    rb = random_maxcos(torch.linalg.qr(torch.randn(out, out, dtype=D))[0])
    assert rb.min() >= out ** -0.5 - 1e-12                                                 # 1/sqrt(out) floor
from common import weight_matrix
pre = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
for name, conv in ((n, m) for n, m in pre.named_modules() if isinstance(m, torch.nn.Conv2d)):
    w = weight_matrix(conv)                                                                # real weights vs
    assert intruders(intruder_scores(w, w, k=20)["maxcos"], 20, 0.9) == [], name           # themselves -> none
print("intruder tests passed")

# 2. CKA, subsets, stage features
x = torch.randn(500, 40, generator=g, dtype=D)
q = torch.linalg.qr(torch.randn(40, 40, generator=g, dtype=D))[0]
assert abs(linear_cka(x, x) - 1) < 1e-12 and abs(linear_cka(x, 3.7 * x @ q + 5.0) - 1) < 1e-12
assert linear_cka(x[:, :10], torch.randn(500, 10, generator=g, dtype=D)) < 0.05
y = x @ torch.randn(40, 30, generator=g, dtype=D)
a, b = x - x.mean(0), y - y.mean(0)
feature_form = ((a.T @ b).norm() ** 2 / ((a.T @ a).norm() * (b.T @ b).norm())).item()   # formula in forgetting.py
assert abs(linear_cka(gx=centered_gram(x), gy=centered_gram(y)) - feature_form) < 1e-10
labels = np.repeat(np.arange(1000), 50)
s2, s10 = per_class_subset(labels, 2), per_class_subset(labels, 10)
assert len(s2) == 2000 and np.all(np.bincount(labels[s2]) == 2) and set(s2) <= set(s10)
m = torchvision.models.resnet18().eval()
with torch.no_grad():
    z = torch.randn(2, 3, 224, 224)
    assert torch.allclose(m.fc(stage_features(m, z)["pooled"]), m(z), atol=1e-5)
print("CKA tests passed")

# 3. class map, on classes with a known answer
import nltk
from class_map import cifar_group, imagenet_wnids
nltk.download("wordnet", quiet=True)
by_name = {v.split(",")[0].strip().lower(): k for k, v in imagenet_wnids().items()}
expected = {"golden retriever": "dog", "timber wolf": None, "hotdog": None, "tabby": "cat", "tiger": None,
            "tree frog": "frog", "airliner": "airplane", "airship": None, "sports car": "automobile",
            "minivan": "automobile", "container ship": "ship", "fire engine": "truck", "zebra": "horse",
            "goldfinch": "bird", "pizza": None, "goldfish": None}
assert all(cifar_group(by_name[n]) == c for n, c in expected.items())
tv_names = torchvision.models.ResNet18_Weights.IMAGENET1K_V1.meta["categories"]       # same label order?
assert sum(t.lower() not in n.lower() for t, n in zip(tv_names, imagenet_wnids().values())) == 2  # 2 spellings
print("class map tests passed")

# group accuracy on synthetic predictions (real class map)
import json
from config import RESULTS
from predictions import group_accuracy
cmap = json.load(open(f"{RESULTS}/class_map.json"))
labels = np.repeat(np.arange(1000), 3)
assert group_accuracy(labels, labels, cmap)["all"]["acc"] == 100                     # perfect predictions
dogs = cmap["groups"]["dog"]
wrong_breed = labels.copy()
for i, d in enumerate(dogs):
    wrong_breed[labels == d] = dogs[(i + 1) % len(dogs)]                              # every dog -> another breed
r = group_accuracy(wrong_breed, labels, cmap)
assert r["per_cifar_class"]["dog"]["acc"] == 0 and r["with_counterpart_same_group"]["acc"] == 100
print("group accuracy tests passed")

# 4. outlook (page section 19): dW = U_k M V_k^T, W0 [128, 576], k = 8
w0 = torch.randn(128, 576, generator=g, dtype=D) @ torch.diag(torch.linspace(1, 0.01, 576, dtype=D))
U, S, Vt = torch.linalg.svd(w0, full_matrices=False)
k = 8
Uk, Vk, Up = U[:, :k], Vt[:k].T, U[:, k:]
sc = intruder_scores(w0, w0 + Uk @ torch.diag(torch.randn(k, generator=g, dtype=D) * S[0]) @ Vk.T, k=20)
assert sc["maxcos"].min() > 1 - 1e-9                                       # A: old singular vectors only
sc = intruder_scores(w0, w0 + Uk @ (torch.randn(k, k, generator=g, dtype=D) * 3 * S[0]) @ Vk.T, k=20)
for j in range(20):                                                        # B: inside span(U_k) or an old one
    u = sc["u1"][:, j]
    assert min((u - Uk @ (Uk.T @ u)).norm(), (u - Up @ (Up.T @ u)).norm()) < 1e-8
assert sc["maxcos"].min() >= k ** -0.5 - 1e-9
K = torch.randn(k, k, generator=g, dtype=D)
R = torch.linalg.matrix_exp(K - K.T)                                       # C: rotation
w1 = Uk @ R @ torch.diag(S[:k]) @ Vk.T + Up @ torch.diag(S[k:]) @ Vt[k:]
assert torch.allclose(R.T @ R, torch.eye(k, dtype=D)) and abs(torch.det(R) - 1) < 1e-9
assert torch.allclose(w1.T @ w1, w0.T @ w0, atol=1e-10)
print("outlook tests passed")
print("ALL TESTS PASSED")
