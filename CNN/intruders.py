"""
Intruder dimensions in FFT, LoRA (and GeoLoRA, for reference) - Part 1: measurement only, no forward passes.
Definition from Shuttleworth et al., "LoRA vs Full Fine-tuning: An Illusion of Equivalence" (NeurIPS 2025), with the
convention of peft's reduce_intruder_dimension: LEFT singular vectors (output side) of each conv as [out, in*k*k];
each of the top-k left singular vectors u'_j of W1 is compared with all left singular vectors u_i of W0 (reduced SVD);
u'_j is an intruder if max_i |<u'_j, u_i>| < eps.

Run from the repo root: python CNN/intruders.py
Saves CNN/results/intruders.json and three figures:
  intruders_vs_eps.png, intruders_heatmaps.png, intruders_strength.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision

from config import RESULTS, COLOR
from common import weight_matrix, intruder_scores, intruders, random_maxcos, load_finetuned

OUT = RESULTS
EPS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
KS = [5, 10, 20]


def stage(name):
    """Stage of a conv; the three 1x1 downsample convs form their own group."""
    return "downsample" if "downsample" in name else name.split(".")[0]


def load(path):
    """Fine-tuned model with its CIFAR-10 head."""
    return load_finetuned(path)




def compute(save: bool = True) -> dict:
    """Intruder statistics of every conv for FFT, LoRA, GeoLoRA; prints the tables and (if save) writes intruders.json."""
    pre = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    models = {"FFT": load(f"{OUT}/fft.pth"), "LoRA": load(f"{OUT}/lora.pth"), "GeoLoRA": load(f"{OUT}/geolora.pth")}
    convs0 = {n: m for n, m in pre.named_modules() if isinstance(m, nn.Conv2d)}


    # sanity check: pretrained vs itself
    for n, m in convs0.items():
        w = weight_matrix(m)
        assert intruders(intruder_scores(w, w, k=20)["maxcos"], 20, 0.9) == [], n
    print("Pretrained vs itself: 0 intruders in all 20 layers at every eps (checked at the largest, 0.9).")

    res = {"convention": "left singular vectors (output side), top-k of W1 vs all of W0 from the reduced SVD, "
                         "as peft.tuners.lora.intruders.reduce_intruder_dimension (peft 0.21.2)",
           "eps": EPS, "k": KS, "layers": {}}
    for n, m0 in convs0.items():
        w0 = weight_matrix(m0)
        s0 = torch.linalg.svdvals(w0)
        u0 = torch.linalg.svd(w0, full_matrices=False)[0]
        rb = random_maxcos(u0, n=1000, seed=0)
        full_basis = u0.shape[1] == w0.shape[0]
        L = {"shape": list(w0.shape), "stage": stage(n), "n_u0": u0.shape[1], "full_basis": full_basis,
             "floor": 1 / w0.shape[0] ** 0.5 if full_basis else None,
             "random_mean": rb.mean().item(), "random_p95": rb.quantile(0.95).item(), "random_p05": rb.quantile(0.05).item(),
             "sigma1_W0": s0[0].item(), "sigma10_W0": s0[9].item(), "methods": {}}
        for meth, model in models.items():
            w1 = weight_matrix(dict(model.named_modules())[n])
            sc = intruder_scores(w0, w1, k=20)
            s_dw = torch.linalg.svdvals(w1 - w0)
            D = {"maxcos": sc["maxcos"].tolist(),
                 "counts": {str(k): {str(e): len(intruders(sc["maxcos"], k, e)) for e in EPS} for k in KS},
                 "sigma1_dW": s_dw[0].item(),
                 "ratio": (s_dw[0] / s0[0]).item(),
                 "dW_top_rank_in_W0": int((s0 > s_dw[0]).sum().item()) + 1,      # where sigma1(dW) would sit in W0
                 "intruders_k10_eps05": [{"rank_in_W1": j + 1, "sigma_W1": sc["s1"][j].item(),
                                          "maxcos": sc["maxcos"][j].item()}
                                         for j in intruders(sc["maxcos"], 10, 0.5)],
                 "heat": (sc["u0"][:, :50].T @ sc["u1"][:, :50]).abs().float().numpy().round(3).tolist()}
            L["methods"][meth] = D
        res["layers"][n] = L

    # totals and per stage
    groups = ["conv1", "layer1", "layer2", "layer3", "layer4", "downsample"]
    res["per_stage"] = {meth: {k: {g: {str(e): sum(L["methods"][meth]["counts"][str(k)][str(e)]
                                                   for L in res["layers"].values() if L["stage"] == g) for e in EPS}
                                   for g in groups} for k in map(str, KS)} for meth in models}
    res["total"] = {meth: {k: {str(e): sum(L["methods"][meth]["counts"][str(k)][str(e)] for L in res["layers"].values())
                               for e in EPS} for k in map(str, KS)} for meth in models}
    # expected false-intruder count if each of the top-k vectors were a random direction: sum over layers of k * P(rand < eps)
    rand_cdf = {}
    for n, m0 in convs0.items():
        u0 = torch.linalg.svd(weight_matrix(m0), full_matrices=False)[0]
        rb = random_maxcos(u0, n=1000, seed=0)
        rand_cdf[n] = {e: (rb < e).float().mean().item() for e in EPS}
    res["random_expected_total_k10"] = {str(e): sum(10 * rand_cdf[n][e] for n in convs0) for e in EPS}
    res["flags"] = [{"layer": n, "eps": e, "why": "eps below random mean" if e < L["random_mean"] else "eps below random 95th pct"}
                    for n, L in res["layers"].items() for e in EPS if e < L["random_p95"]]

    for k in map(str, KS):
        for meth in models:
            print(f"k={k:>2} {meth:<8} total vs eps:", [res["total"][meth][k][str(e)] for e in EPS])
    print("random directions would give (k=10):", [round(res["random_expected_total_k10"][str(e)], 1) for e in EPS])
    print(f"\n{'layer':<22}{'out':>5}{'nU0':>5}{'floor':>7}{'rnd mean':>9}{'rnd p95':>8}"
          f"{'FFT k10 e.5':>12}{'LoRA':>6}{'Geo':>5}{'s1dW/s1W0 FFT':>15}{'LoRA':>7}{'pos FFT':>8}{'LoRA':>6}")
    for n, L in res["layers"].items():
        M = L["methods"]
        fl = f"{L['floor']:.3f}" if L["floor"] else "  -  "
        print(f"{n:<22}{L['shape'][0]:>5}{L['n_u0']:>5}{fl:>7}{L['random_mean']:>9.3f}{L['random_p95']:>8.3f}"
              f"{M['FFT']['counts']['10']['0.5']:>12}{M['LoRA']['counts']['10']['0.5']:>6}{M['GeoLoRA']['counts']['10']['0.5']:>5}"
              f"{M['FFT']['ratio']:>15.3f}{M['LoRA']['ratio']:>7.3f}{M['FFT']['dW_top_rank_in_W0']:>8}{M['LoRA']['dW_top_rank_in_W0']:>6}")
    print("\nflagged (layer, eps) pairs where eps < random 95th pct:", len(res["flags"]))
    if save:
        json.dump(res, open(f"{OUT}/intruders.json", "w"), indent=1)
    return res


def plot(res: dict, out: str = OUT) -> None:
    """The three intruder figures, drawn from the saved results only (no model needed)."""
    names = list(res["layers"])
    convs0 = {n: None for n in names}
    models = {m: None for m in ("FFT", "LoRA", "GeoLoRA")}
    # (a) total intruders vs eps
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
    for ax, k in zip(axes, map(str, KS)):
        for meth in models:
            ax.plot(EPS, [res["total"][meth][k][str(e)] for e in EPS], "o", color=COLOR[meth], lw=2, label=meth,
                    ls="-" if meth != "GeoLoRA" else "--")
        if k == "10":
            ax.plot(EPS, [res["random_expected_total_k10"][str(e)] for e in EPS], ":", color="grey", lw=2,
                    label="if the top-10 were random directions")
        hi = max(L["random_p95"] for L in res["layers"].values())
        ax.axvspan(0.28, hi, color="grey", alpha=0.12, lw=0)
        ax.set_title(f"top-{k} singular vectors of W1 ({20 * int(k)} checked)")
        ax.set_xlabel("eps (intruder if max |cos| < eps)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("intruders, sum over the 20 convolutions")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"Intruder dimensions vs eps. Shaded: eps below the random 95th percentile of some layer "
                 f"(up to {hi:.2f}), where detection is unreliable there")
    plt.tight_layout()
    plt.savefig(f"{out}/intruders_vs_eps.png", dpi=150)

    # (b) heatmaps |U0[:, :50]^T U1[:, :50]|
    ds = sorted([n for n in convs0 if "downsample" in n], key=lambda n: -res["layers"][n]["methods"]["LoRA"]["ratio"])[:2]
    heat_layers = ["layer1.0.conv1", "layer2.0.conv1", "layer3.0.conv1", "layer4.0.conv1"] + ds
    fig, axes = plt.subplots(2, len(heat_layers), figsize=(3.1 * len(heat_layers), 6.4))
    for col, n in enumerate(heat_layers):
        for row, meth in enumerate(["FFT", "LoRA"]):
            ax = axes[row, col]
            h = np.array(res["layers"][n]["methods"][meth]["heat"])
            im = ax.imshow(h, cmap="viridis", vmin=0, vmax=1, origin="upper")
            for j in [d["rank_in_W1"] - 1 for d in res["layers"][n]["methods"][meth]["intruders_k10_eps05"]]:
                ax.axvline(j, color="#e34948", lw=1.2, alpha=0.8)
            ax.set_title(f"{meth}: {n}", fontsize=9)
            ax.set_xlabel("j, singular vector of W1", fontsize=8)
            if col == 0:
                ax.set_ylabel("i, singular vector of W0", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=axes, shrink=0.6, label="|cos(u_i, u'_j)|")
    fig.suptitle("|U0[:, :50]^T U1[:, :50]|: a bright diagonal means W1 kept W0's directions. "
                 "Red lines: intruders (k = 10, eps = 0.5)")
    plt.savefig(f"{out}/intruders_heatmaps.png", dpi=150, bbox_inches="tight")

    # (c) sigma1(dW) / sigma1(W0) per layer
    names = list(convs0)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(14, 4.5))
    for off, meth in ((-0.2, "FFT"), (0.2, "LoRA")):
        vals = [res["layers"][n]["methods"][meth]["ratio"] for n in names]
        has = [res["layers"][n]["methods"][meth]["counts"]["10"]["0.5"] > 0 for n in names]
        ax.bar(x + off, vals, 0.38, color=COLOR[meth], label=meth,
               edgecolor=["black" if h else "none" for h in has], linewidth=[1.8 if h else 0 for h in has],
               hatch=None)
        for xi, v, h in zip(x + off, vals, has):
            if h:
                ax.text(xi, v, "*", ha="center", va="bottom", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("sigma1(dW) / sigma1(W0)")
    ax.set_title("Strength of the largest update direction relative to the layer's largest direction. "
                 "Black edge and *: layer has at least one intruder (k = 10, eps = 0.5)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{out}/intruders_strength.png", dpi=150)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true", help="redraw the figures from results/intruders.json")
    res = json.load(open(f"{OUT}/intruders.json")) if ap.parse_args().plot_only else compute()
    plot(res)
    print("Saved intruders.json, intruders_vs_eps.png, intruders_heatmaps.png, intruders_strength.png")
