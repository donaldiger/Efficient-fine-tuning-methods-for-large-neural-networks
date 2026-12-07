"""
Shared code for the fine-tuning experiments (FFT, LoRA, GeoLoRA) and their analyses.
All methods use these functions, so they are trained and measured in exactly the same way.

Contents
  set_seed               -> reproducible runs
  cifar_loaders          -> CIFAR-10 train / val / test (same 45000/5000 split as scratch.py)
  imagenet_val_dataset   -> ImageNet-1k validation set (Hugging Face)
  imagenet_val_labels    -> its 50,000 labels (without decoding the images)
  imagenet_loader        -> DataLoader over all of it, or over chosen images
  freeze_bn_stats        -> keep the pretrained BatchNorm statistics during fine-tuning
  evaluate               -> loss + top-k accuracy of a model on a loader
  with_head              -> copy of a ResNet with another final layer (e.g. the original ImageNet head)
  cifar_model            -> wrap a ResNet so it takes 32x32 CIFAR images (upsampled to 224 on the GPU)
  train                  -> the training loop used by every method
  LoRAConv2d / add_lora / merge_lora -> LoRA for convolution layers
  GeoLoRAConv2d / add_geolora / train_geolora -> GeoLoRA (rank-adaptive low-rank update, authors' schedule)
  weight_geometry        -> compare each weight matrix before / after fine-tuning (dW = W_ft - W_0)
  intruder_scores / intruders / random_maxcos / scale_directions -> intruder dimensions (Shuttleworth et al.)
  load_finetuned         -> load a saved fine-tuned model (optionally with the original ImageNet head)
  per_class_subset       -> the fixed per-class ImageNet subsets (10 per class, 2 per class)
  centered_gram / linear_cka / stage_features -> linear CKA at six depths of the ResNet
Paths and seeds live in config.py.
"""
import copy
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

from config import DATA, SPLIT_SEED

device = "mps"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed):
    """Same seed -> same weight init, batch order and augmentations (up to small MPS nondeterminism)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def cifar_loaders(batch_size, seed=0):
    """CIFAR-10 loaders. Images stay 32x32 here; cifar_model upsamples them to 224 on the GPU."""
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    transform = transforms.Compose([transforms.ToTensor(), norm])
    train_transform = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                          transforms.RandomHorizontalFlip(),
                                          transforms.ToTensor(), norm])
    train_full = torchvision.datasets.CIFAR10(root=DATA, train=True, download=False, transform=train_transform)
    val_full = torchvision.datasets.CIFAR10(root=DATA, train=True, download=False, transform=transform)
    perm = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(SPLIT_SEED))   # fixed split
    train_data = torch.utils.data.Subset(train_full, perm[:45000].tolist())
    val_data = torch.utils.data.Subset(val_full, perm[45000:].tolist())
    test_data = torchvision.datasets.CIFAR10(root=DATA, train=False, download=False, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True,
                                               generator=torch.Generator().manual_seed(seed))
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def _imagenet_raw():
    """The raw Hugging Face ImageNet-1k validation split (images not decoded yet)."""
    from datasets import load_dataset
    # data_files: download ONLY the validation shards (~6.4 GB), not the ~140 GB training set
    return load_dataset("ILSVRC/imagenet-1k", data_files={"validation": "data/validation-*.parquet"},
                        split="validation")   # labels use the same 0-999 order as torchvision


def imagenet_val_dataset(preprocess):
    """ImageNet-1k validation set (50,000 images), each image preprocessed with `preprocess`."""
    return _imagenet_raw().with_transform(
        lambda b: {"pixels": [preprocess(img.convert("RGB")) for img in b["image"]], "label": b["label"]})


def imagenet_val_labels():
    """The 50,000 labels of the validation set, read without decoding any image."""
    return _imagenet_raw()["label"]


def _collate(batch):
    """Stack preprocessed images and labels into tensors."""
    return torch.stack([x["pixels"] for x in batch]), torch.tensor([x["label"] for x in batch])


def imagenet_loader(dataset, batch_size, indices=None):
    """Loader over the whole ImageNet val set, or only over the images at `indices`."""
    if indices is not None:
        dataset = torch.utils.data.Subset(dataset, list(indices))
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate)


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------
def freeze_bn_stats(model):
    """
    Put every BatchNorm layer in eval mode. Called right after every model.train().

    ResNet18 already has 20 BatchNorm layers. In train mode they keep overwriting their running
    mean / variance with statistics of the CIFAR batches. Those are not weights, so that would be
    forgetting that has nothing to do with weight geometry. In eval mode they keep the ImageNet statistics.
    """
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def freeze_bn_params(model):
    """
    Freeze BatchNorm's learned scale and shift (gamma, beta) as well.
    Used by FFT so that FFT and LoRA train exactly the same kind of weights (the convolutions + the new head)
    and differ only in HOW those weights may change. LoRA already freezes them (add_lora freezes everything).
    """
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            for p in m.parameters():
                p.requires_grad_(False)


def with_head(resnet, head):
    """Copy of the resnet with a different final layer (e.g. the original 1000-class ImageNet head)."""
    m = copy.deepcopy(resnet)
    m.fc = copy.deepcopy(head)
    return m.to(device)


def cifar_model(resnet):
    """CIFAR images are upsampled 32 -> 224 on the GPU, so the pretrained filters see objects at their usual scale."""
    return nn.Sequential(nn.Upsample(size=224, mode="bilinear", align_corners=False), resnet).to(device)


def evaluate(model, loader, topk=(1,)):
    """Return (average cross-entropy loss, [top-k accuracies in %]) of the model on a loader."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, total = 0.0, [0] * len(topk), 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item()
            pred = outputs.topk(max(topk), dim=1).indices
            for j, k in enumerate(topk):
                correct[j] += (pred[:, :k] == labels[:, None]).any(1).sum().item()
            total += labels.size(0)
    return total_loss / total, [100.0 * c / total for c in correct]


def count_trainable(model):
    """Number of parameters with requires_grad=True."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Training loop (identical for every method; only the trainable parameters differ)
# ---------------------------------------------------------------------------
def train(model, train_loader, val_loader, lr, epochs, patience=3):
    """
    SGD with momentum 0.9, no weight decay, cosine learning-rate schedule, BatchNorm statistics frozen,
    early stopping on CIFAR val loss (restores the best epoch). Only parameters with requires_grad=True train.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_loss, best_state, epochs_no_improve = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        freeze_bn_stats(model)
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            loss = criterion(model(images), labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Training diverged (loss = {loss.item()}) at epoch {epoch}, step {i+1}. "
                                   f"Try a smaller --lr than {lr}.")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if (i + 1) % 200 == 0:
                print(f"Epoch [{epoch}/{epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")
        scheduler.step()

        val_loss, (val_acc,) = evaluate(model, val_loader)
        print(f"Epoch [{epoch}/{epochs}] val_loss: {val_loss:.4f}, val_acc: {val_acc:.2f} %")
        if val_loss < best_val_loss:
            best_val_loss, epochs_no_improve = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
    model.load_state_dict(best_state)                 # restore best epoch


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------
class LoRAConv2d(nn.Module):
    """
    A pretrained convolution with a LoRA update:  W = W0 + (alpha / r) * B @ A

    W0 [out, in, k, k] is frozen. Seen as a matrix [out, in*k*k] (one row per filter), the update is the
    product of B [out, r] and A [r, in*k*k], so it has rank at most r. Only A and B are trained.
    B starts at zero, so at the start W = W0 exactly and the model behaves like the pretrained one.
    """
    def __init__(self, conv, r, alpha):
        super().__init__()
        self.conv = conv
        self.conv.weight.requires_grad_(False)
        out_c, in_c, kh, kw = conv.weight.shape
        self.A = nn.Parameter(torch.empty(r, in_c * kh * kw))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))          # same init as the original LoRA code
        self.B = nn.Parameter(torch.zeros(out_c, r))
        self.scale = alpha / r

    def delta_weight(self):
        return (self.scale * self.B @ self.A).view_as(self.conv.weight)

    def forward(self, x):
        c = self.conv
        return F.conv2d(x, c.weight + self.delta_weight(), c.bias, c.stride, c.padding, c.dilation, c.groups)


def add_lora(resnet, r, alpha):
    """Freeze every parameter of the resnet, then replace every Conv2d by a LoRAConv2d (only A, B trainable)."""
    for p in resnet.parameters():
        p.requires_grad_(False)
    for name, module in list(resnet.named_modules()):
        if isinstance(module, nn.Conv2d):
            parent_name, _, child = name.rpartition(".")
            parent = resnet.get_submodule(parent_name) if parent_name else resnet
            setattr(parent, child, LoRAConv2d(module, r, alpha))
    return resnet


def merge_lora(resnet):
    """Copy of the resnet where every LoRAConv2d / GeoLoRAConv2d is turned back into a plain Conv2d, W = W0 + dW."""
    merged = copy.deepcopy(resnet)
    for name, module in list(merged.named_modules()):
        if isinstance(module, (LoRAConv2d, GeoLoRAConv2d)):
            conv = module.conv
            with torch.no_grad():
                conv.weight.copy_(conv.weight + module.delta_weight())
            parent_name, _, child = name.rpartition(".")
            parent = merged.get_submodule(parent_name) if parent_name else merged
            setattr(parent, child, conv)
    for p in merged.parameters():
        p.requires_grad_(True)
    return merged


# ---------------------------------------------------------------------------
# GeoLoRA (Schotthoefer, Zangrando, Ceruti, Tudisco, Kusch, ICLR 2025), ported from the authors' code:
# github.com/ScSteffen/Publication-GeoLoRA-Geometric-integration-for-parameter-efficient-fine-tuning
# (experiment1_VisionTransformer_Finetuning: lora_dlrt/layer.py and lora_dlrt/lora_trainer.py)
# ---------------------------------------------------------------------------
class GeoLoRAConv2d(nn.Module):
    """
    A pretrained convolution with a GeoLoRA update:  W = W0 + U S V^T   (as a matrix [out, in*k*k])

    U [out, r] and V [in*k*k, r] are ORTHONORMAL bases (like the singular vectors of an SVD), S [r, r] is a
    small coefficient matrix. Unlike LoRA, the rank r is not fixed: training regularly
      - augments the bases (step 1): adds r new directions taken from the gradient, so the rank doubles,
      - truncates (step 2): SVD of the small S, keeps only the directions that carry enough of its energy.
    So the method itself decides how many directions each layer needs.

    Storage: U, V, S are allocated at the maximum rank; only the first r columns are used.
    S starts at zero, so at the start W = W0 exactly (as in LoRA). No alpha/r scaling (as in the authors' code).
    """
    def __init__(self, conv, r):
        super().__init__()
        self.conv = conv
        self.conv.weight.requires_grad_(False)
        out_c, in_c, kh, kw = conv.weight.shape
        self.rmax = min(out_c, in_c * kh * kw)
        self.U = nn.Parameter(torch.linalg.qr(torch.randn(out_c, self.rmax))[0])          # orthonormal columns
        self.V = nn.Parameter(torch.linalg.qr(torch.randn(in_c * kh * kw, self.rmax))[0])
        self.S = nn.Parameter(torch.zeros(self.rmax, self.rmax))
        self.register_buffer("S_inv", torch.eye(self.rmax))     # inverse of S, kept up to date by truncate()
        self.register_buffer("rank", torch.tensor(min(r, self.rmax)))   # buffer: saved/restored with the weights

    @property
    def r(self):
        """Current rank of the GeoLoRA update."""
        return int(self.rank)

    def delta_weight(self):
        r = self.r
        return (self.U[:, :r] @ self.S[:r, :r] @ self.V[:, :r].T).view_as(self.conv.weight)

    def forward(self, x):
        c = self.conv
        return F.conv2d(x, c.weight + self.delta_weight(), c.bias, c.stride, c.padding, c.dilation, c.groups)

    def n_params(self):
        """Parameters actually used at the current rank: U, V and S."""
        return self.r * (self.U.shape[0] + self.V.shape[0]) + self.r ** 2

    @torch.no_grad()
    def augment(self, lr):
        """
        Basis augmentation + one gradient step (the authors' `step`). Uses the gradients of the last backward.
        With K = U S and L = V S^T, the gradients w.r.t. K and L are G_U S^-T and G_V S^-1. The new directions
        are the parts of these gradients that the current bases cannot represent (found by a QR decomposition).
        """
        r = self.r
        r2 = min(2 * r, self.rmax)
        dev = self.S.device
        U, V, S = self.U[:, :r].cpu(), self.V[:, :r].cpu(), self.S[:r, :r].cpu()
        G_U, G_V, G_S = self.U.grad[:, :r].cpu(), self.V.grad[:, :r].cpu(), self.S.grad[:r, :r].cpu()
        S_inv = self.S_inv[:r, :r].cpu()
        G_K, G_L = G_U @ S_inv.T, G_V @ S_inv
        U_new = torch.linalg.qr(torch.cat([U, G_K], 1))[0][:, r:r2]     # new output directions, orthogonal to U
        V_new = torch.linalg.qr(torch.cat([V, G_L], 1))[0][:, r:r2]     # new input directions, orthogonal to V
        S_aug = torch.zeros(r2, r2)
        S_aug[:r, :r] = S - lr * G_S
        S_aug[r:, :r] = U_new.T @ (U @ S - lr * G_K)
        S_aug[:r, r:] = (V @ S.T - lr * G_L).T @ V_new
        self.U[:, r:r2] = U_new.to(dev)
        self.V[:, r:r2] = V_new.to(dev)
        self.S[:r2, :r2] = S_aug.to(dev)
        self.rank.fill_(r2)

    @torch.no_grad()
    def truncate(self, tau):
        """
        Rank truncation: SVD of the small S = P diag(d) Q^T. Drop the weakest directions as long as they hold
        less than tau of the norm of d. Rotate U, V so that S becomes diagonal (U, V stay orthonormal).
        """
        r = self.r
        P, d, Qt = torch.linalg.svd(self.S[:r, :r].cpu())
        tail = d.flip(0).pow(2).cumsum(0).flip(0).sqrt()               # tail[j] = ||d[j:]||
        below = (tail < tau * d.norm()).nonzero()
        r1 = int(below[0]) if len(below) else r
        r1 = max(r1, 2)                                                 # minimum rank 2, as in the authors' code
        dev = self.S.device
        self.U[:, :r1] = (self.U[:, :r].cpu() @ P[:, :r1]).to(dev)
        self.V[:, :r1] = (self.V[:, :r].cpu() @ Qt.T[:, :r1]).to(dev)
        self.S[:r1, :r1] = torch.diag(d[:r1]).to(dev)
        self.S_inv[:r1, :r1] = torch.diag(1.0 / d[:r1].clamp_min(1e-8)).to(dev)
        self.rank.fill_(r1)


def add_geolora(resnet, r):
    """Freeze every parameter of the resnet, then replace every Conv2d by a GeoLoRAConv2d. Returns the layers."""
    for p in resnet.parameters():
        p.requires_grad_(False)
    layers = []
    for name, module in list(resnet.named_modules()):
        if isinstance(module, nn.Conv2d):
            parent_name, _, child = name.rpartition(".")
            parent = resnet.get_submodule(parent_name) if parent_name else resnet
            layer = GeoLoRAConv2d(module, r).to(module.weight.device)
            setattr(parent, child, layer)
            layers.append(layer)
    return layers


def train_geolora(model, layers, train_loader, val_loader, lr, epochs, tau, coeff_steps, patience=3):
    """
    The authors' training schedule (train_classic in their lora_trainer.py), in cycles of coeff_steps + 1 batches:
      batch 0 of the cycle          -> augment every layer (bases U, V grow from r to 2r directions)
      the other coeff_steps batches -> AdamW step on the coefficients S (and the new head) only
      batch 3/4 * coeff_steps       -> truncate every layer (rank chosen by tau)
    then one last epoch that only trains S and the head at the final ranks ("coefficient fine-tuning").
    One addition to the authors' code: if an epoch ends between an augmentation and its truncation (704 batches
    per epoch is not a multiple of 51), the layers are truncated at the end of the epoch, so the model is never
    evaluated or saved with its ranks still doubled.
    Optimizer and schedule as in the authors' vision experiment: AdamW (no weight decay), ConstantLR(0.8).
    Same as train(): BatchNorm statistics frozen, NaN guard, early stopping on CIFAR val loss (best epoch restored).
    """
    basis = {id(p) for l in layers for p in (l.U, l.V)}
    params = [p for p in model.parameters() if p.requires_grad and id(p) not in basis]   # all S + the head
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=0.8, total_iters=10)
    criterion = nn.CrossEntropyLoss()

    def run_epoch(epoch, integrate):
        """One epoch of the GeoLoRA schedule (augment / coefficient steps / truncate when integrate=True)."""
        model.train()
        freeze_bn_stats(model)
        pending_truncation = False
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            loss = criterion(model(images), labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Training diverged (loss = {loss.item()}) at epoch {epoch}, step {i+1}.")
            model.zero_grad(set_to_none=True)
            loss.backward()
            if integrate and i % (coeff_steps + 1) == 0:
                for l in layers:
                    l.augment(scheduler.get_last_lr()[0])
                pending_truncation = True
            else:
                optimizer.step()
            if integrate and i % (coeff_steps + 1) == int(3 * coeff_steps / 4):
                for l in layers:
                    l.truncate(tau)
                pending_truncation = False
            if (i + 1) % 200 == 0:
                print(f"Epoch [{epoch}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}, "
                      f"ranks: {[l.r for l in layers]}")
        if pending_truncation:                                    # epoch ended mid-cycle: finish the cycle
            for l in layers:
                l.truncate(tau)
        scheduler.step()

    best_val_loss, best_state, epochs_no_improve = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        run_epoch(epoch, integrate=True)
        val_loss, (val_acc,) = evaluate(model, val_loader)
        print(f"Epoch [{epoch}/{epochs}] val_loss: {val_loss:.4f}, val_acc: {val_acc:.2f} %, "
              f"total rank: {sum(l.r for l in layers)}")
        if val_loss < best_val_loss:
            best_val_loss, epochs_no_improve = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())        # includes each layer's rank (a buffer)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
    model.load_state_dict(best_state)

    print("Coefficient fine-tuning (ranks fixed, only S and the head train)")
    run_epoch("FT", integrate=False)
    val_loss, (val_acc,) = evaluate(model, val_loader)
    print(f"After coefficient fine-tuning: val_loss: {val_loss:.4f}, val_acc: {val_acc:.2f} %")


# ---------------------------------------------------------------------------
# Weight geometry
# ---------------------------------------------------------------------------
def weight_matrix(module):
    """A conv weight [out, in, k, k] as a matrix [out, in*k*k] (one row per filter); a linear weight as is."""
    w = module.weight.detach().cpu().double()
    return w.reshape(w.shape[0], -1)


def _rank90(s):
    """Number of singular values needed to hold 90 % of the energy (sum of squared singular values)."""
    energy = (s ** 2).cumsum(0) / (s ** 2).sum()
    return int((energy < 0.9).sum().item()) + 1


def weight_geometry(model_before, model_after):
    """
    Compare every conv weight matrix before (W0) and after (W1) fine-tuning, via dW = W1 - W0.
    Layers whose shape changed (the replaced classification head) are skipped.
    For LoRA, pass the merged model (merge_lora), so every layer is a plain matrix W0 + dW.

    Per layer:
      rel_change     ||dW|| / ||W0||: how far the layer moved, relative to its size
      rank90         how many directions dW needs to hold 90 % of its energy (low = low-rank update)
      rank90_frac    rank90 divided by the maximum possible rank (0..1)
      overlap        share of dW's energy inside the strongest 10 % output directions of W0
      overlap_random the overlap a random dW would have (= k / number of outputs)
    """
    before = dict(model_before.named_modules())
    rows = []
    for name, m1 in model_after.named_modules():
        if not isinstance(m1, nn.Conv2d) or name not in before:
            continue
        w0, w1 = weight_matrix(before[name]), weight_matrix(m1)
        if w0.shape != w1.shape:
            continue
        dw = w1 - w0
        u0, _, _ = torch.linalg.svd(w0, full_matrices=False)
        s_dw = torch.linalg.svdvals(dw)
        k = math.ceil(0.1 * u0.shape[1])                       # strongest 10 % of W0's directions
        rows.append({
            "layer": name,
            "shape": list(w0.shape),
            "rel_change": (dw.norm() / w0.norm()).item(),
            "rank90": _rank90(s_dw),
            "rank90_frac": _rank90(s_dw) / min(dw.shape),
            "overlap": ((u0[:, :k].T @ dw).norm() ** 2 / dw.norm() ** 2).item(),
            "overlap_random": k / w0.shape[0],
        })
    return rows


def print_geometry(rows):
    """Print the per-layer geometry table and its mean row."""
    print(f"{'layer':<22}{'shape':>14}{'rel_change':>12}{'rank90':>8}{'rank90%':>9}{'overlap':>9}{'random':>8}")
    for r in rows:
        print(f"{r['layer']:<22}{str(r['shape']):>14}{r['rel_change']:>12.4f}{r['rank90']:>8d}"
              f"{100 * r['rank90_frac']:>8.1f}%{r['overlap']:>9.3f}{r['overlap_random']:>8.3f}")
    n = len(rows)
    print(f"{'MEAN':<36}{sum(r['rel_change'] for r in rows) / n:>12.4f}{'':>8}"
          f"{100 * sum(r['rank90_frac'] for r in rows) / n:>8.1f}%"
          f"{sum(r['overlap'] for r in rows) / n:>9.3f}{sum(r['overlap_random'] for r in rows) / n:>8.3f}")


# ---------------------------------------------------------------------------
# Intruder dimensions (Shuttleworth et al., "LoRA vs Full Fine-tuning: An Illusion of Equivalence", NeurIPS 2025)
# ---------------------------------------------------------------------------
# Convention, the same as peft.tuners.lora.intruders.reduce_intruder_dimension (peft 0.21.2):
#   * LEFT singular vectors (columns of U, the output side of W = [out, in*k*k]) are compared;
#   * the top-k left singular vectors of the fine-tuned W1 are each compared with ALL left singular vectors of W0
#     from the reduced SVD (full_matrices=False, so min(out, in*k*k) of them);
#   * u'_j is an intruder if max_i |<u'_j, u_i>| < eps.
# For the 1x1 downsample convs (out > in), W0 has only `in` left singular vectors, which do not span R^out, so the
# 1/sqrt(out) floor does not hold there; the per-layer random baseline below covers every case.

def intruder_scores(w0, w1, k=20):
    """
    For the top-k left singular vectors of w1: max |cos| with any left singular vector of w0, plus the SVD pieces.
    w0, w1: matrices [out, n] (use weight_matrix). Returns a dict of tensors (double precision).
    """
    w0, w1 = w0.double(), w1.double()
    u0, s0, _ = torch.linalg.svd(w0, full_matrices=False)
    u1, s1, v1t = torch.linalg.svd(w1, full_matrices=False)
    k = min(k, u1.shape[1])
    maxcos = (u1[:, :k].T @ u0).abs().max(dim=1).values
    return {"maxcos": maxcos, "u0": u0, "s0": s0, "u1": u1, "s1": s1, "v1t": v1t}


def intruders(maxcos, k, eps):
    """Indices j < k (rank positions in W1's spectrum) whose max |cos| with W0's vectors is below eps."""
    return [j for j in range(min(k, len(maxcos))) if maxcos[j] < eps]


def random_maxcos(u0, n=1000, seed=0):
    """max_i |<r, u_i>| for n random unit vectors r in R^out: what a direction unrelated to W0 would score."""
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(u0.shape[0], n, generator=g, dtype=torch.float64)
    r = r / r.norm(dim=0, keepdim=True)
    return (r.T @ u0.double()).abs().max(dim=1).values


def scale_directions(w1, u1, s1, v1t, idx, lam):
    """W1' = W1 - (1 - lam) * sum_j s1_j u1_j v1_j^T over j in idx (lam = 1: unchanged, lam = 0: removed)."""
    w = w1.double().clone()
    for j in idx:
        w -= (1 - lam) * s1[j] * torch.outer(u1[:, j], v1t[j])
    return w


# ---------------------------------------------------------------------------
# Loading saved models, fixed ImageNet subsets, linear CKA
# ---------------------------------------------------------------------------
def load_finetuned(path, imagenet_head=None):
    """
    A fine-tuned ResNet18 saved with its 10-class CIFAR head (e.g. results/fft.pth), on the CPU.
    If imagenet_head is given (an nn.Linear(512, 1000), e.g. pretrained.fc), it replaces the CIFAR head.
    """
    m = torchvision.models.resnet18()
    m.fc = nn.Linear(512, 10)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    if imagenet_head is not None:
        m.fc = copy.deepcopy(imagenet_head)
    return m


def per_class_subset(labels, per_class, seed=0):
    """
    Indices of a fixed subset with `per_class` images of every class: images are ranked within their class by a
    seeded permutation and the first `per_class` are kept. With seed 0 and per_class=10 this is the 10,000-image
    subset of forgetting.py / intruder_intervention.py; per_class=2 gives a subset of it.
    """
    labels = np.asarray(labels)
    rank_in_class, seen = np.zeros(len(labels), int), {}
    for i in np.random.RandomState(seed).permutation(len(labels)):
        c = int(labels[i])
        rank_in_class[i] = seen.get(c, 0)
        seen[c] = rank_in_class[i] + 1
    return np.where(rank_in_class < per_class)[0]


def centered_gram(x):
    """Doubly centred Gram matrix H X X^T H of features x [n, d] (double precision)."""
    x = x.double()
    x = x - x.mean(0, keepdim=True)          # centring the features = centring the linear Gram matrix
    return x @ x.T


def linear_cka(x=None, y=None, gx=None, gy=None):
    """
    Linear CKA (Kornblith et al., 2019) between two representations of the same n inputs:
        CKA = <Kx, Ky>_F / (||Kx||_F ||Ky||_F),   K = centred Gram matrix.
    Pass features x, y [n, d] or precomputed centred Grams gx, gy [n, n]. 1 = identical up to rotation and
    isotropic scaling; invariant to orthogonal transforms of the features, not to arbitrary linear maps.
    """
    gx = centered_gram(x) if gx is None else gx
    gy = centered_gram(y) if gy is None else gy
    return ((gx * gy).sum() / (gx.norm() * gy.norm())).item()


def stage_features(model, x, grid=7):
    """
    Features of a torchvision ResNet at six depths for a batch x:
      stem (after conv1/bn/relu/maxpool), layer1, layer2, layer3, layer4 -> average-pooled to grid x grid, flattened
      (keeps coarse spatial layout; layer4 is already 7x7, so it is exact), and pooled = global average after layer4
      (the 512-d features the head sees).
    """
    h = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    out = {"stem": F.adaptive_avg_pool2d(h, grid).flatten(1)}
    for s in ("layer1", "layer2", "layer3", "layer4"):
        h = getattr(model, s)(h)
        out[s] = F.adaptive_avg_pool2d(h, grid).flatten(1)
    out["pooled"] = h.mean((2, 3))
    return out
